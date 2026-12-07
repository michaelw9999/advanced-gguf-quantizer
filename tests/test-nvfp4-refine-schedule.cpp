// CPU tests for the NVFP4 encoder refine successive-halving schedule.
//
// The schedule trades sample size against field size. Getting it wrong is quiet
// rather than loud: too aggressive and the true best candidate is eliminated on
// a noisy small-sample score, which shows up as slightly worse quantization
// rather than a crash. These assert the invariants that keep that from
// happening, and that the plan is actually cheaper than the flat pass it
// replaced.

#include "../ggml/src/ggml-cuda/nvfp4-refine-schedule.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

static int g_checks = 0;

static void check(bool cond, const char * what) {
    ++g_checks;
    if (!cond) {
        fprintf(stderr, "FAILED: %s\n", what);
        assert(false);
    }
}

// Taken from the same function the encoder uses, so these cannot drift.
static const nvfp4_refine_params EXHAUSTIVE = nvfp4_refine_params_for_depth(NVFP4_CUDA_RSF_DEPTH_EXHAUSTIVE);
static const nvfp4_refine_params DEEPER     = nvfp4_refine_params_for_depth(NVFP4_CUDA_RSF_DEPTH_DEEPER);
static const nvfp4_refine_params DEEP       = nvfp4_refine_params_for_depth(NVFP4_CUDA_RSF_DEPTH_DEEP);
static const nvfp4_refine_params NORMAL     = nvfp4_refine_params_for_depth(NVFP4_CUDA_RSF_DEPTH_NORMAL);

static const nvfp4_refine_params ALL[] = { EXHAUSTIVE, DEEPER, DEEP, NORMAL };

// The returned pick must always be measured against the full sample, otherwise
// the encoder is committing to a candidate it only ever saw on a subsample.
static void test_last_rung_is_full_sample() {
    const int64_t coarse_nb = 8192;
    for (const nvfp4_refine_params & p : ALL) {
        for (int64_t refine_nb : { (int64_t) 8192, (int64_t) 32768, (int64_t) 65536, (int64_t) 262144 }) {
            for (int n : { 1, 2, 8, 24, 64, 128 }) {
                const auto rungs = nvfp4_refine_rung_plan(p, n, coarse_nb, refine_nb);
                check(!rungs.empty(), "plan is never empty for valid input");
                check(rungs.back().sample_nb == refine_nb, "last rung uses the full refine sample");
            }
        }
    }
}

// Deciding the winner from a single candidate on one score is exactly the
// failure this guards against.
static void test_final_field_respects_min_alive() {
    const int64_t coarse_nb = 8192;
    const int64_t refine_nb = 262144;
    for (const nvfp4_refine_params & p : ALL) {
        for (int n : { 1, 2, 8, 24, 64, 128 }) {
            const auto rungs = nvfp4_refine_rung_plan(p, n, coarse_nb, refine_nb);
            const int expected_floor = n < p.min_alive ? n : p.min_alive;
            check(rungs.back().n_alive >= expected_floor, "final rung keeps at least min_alive candidates");
            check(rungs.back().n_alive <= n, "final rung never invents candidates");
        }
    }
}

// Sample size must grow and the field must not, or the schedule is not
// successive halving.
static void test_monotonic() {
    const int64_t coarse_nb = 8192;
    const int64_t refine_nb = 262144;
    for (const nvfp4_refine_params & p : ALL) {
        const auto rungs = nvfp4_refine_rung_plan(p, 128, coarse_nb, refine_nb);
        for (size_t i = 1; i < rungs.size(); ++i) {
            check(rungs[i].sample_nb >= rungs[i - 1].sample_nb, "sample size never shrinks");
            check(rungs[i].n_alive <= rungs[i - 1].n_alive, "field never grows");
        }
    }
}

// A rung below the coarse sample would be less informative than the ranking
// that produced the field in the first place.
static void test_never_below_coarse() {
    const int64_t coarse_nb = 8192;
    for (const nvfp4_refine_params & p : ALL) {
        for (int64_t refine_nb : { (int64_t) 16384, (int64_t) 262144 }) {
            const auto rungs = nvfp4_refine_rung_plan(p, 128, coarse_nb, refine_nb);
            for (const auto & rung : rungs) {
                check(rung.sample_nb >= coarse_nb || rung.sample_nb == refine_nb,
                      "no rung is cheaper than the coarse pass");
            }
        }
    }
}

// The whole point: deep settings must cost materially less than scoring every
// candidate at full width.
static void test_cheaper_than_flat() {
    const int64_t coarse_nb = 8192;
    const int64_t refine_nb = 262144;
    const int n = 128;
    const int64_t flat = (int64_t) n * refine_nb;

    const auto exhaustive = nvfp4_refine_rung_plan(EXHAUSTIVE, n, coarse_nb, refine_nb);
    const int64_t cost = nvfp4_refine_plan_cost(exhaustive);
    check(cost * 4 < flat, "exhaustive plan costs less than a quarter of the flat pass");

    const auto normal = nvfp4_refine_rung_plan(NORMAL, n, coarse_nb, refine_nb);
    check(nvfp4_refine_plan_cost(normal) == flat, "normal depth keeps the original flat behaviour");

    printf("  exhaustive: %d rungs, cost %.2fx flat\n", (int) exhaustive.size(), (double) cost / (double) flat);
}

// Degenerate and hostile inputs must not hang or produce nonsense.
static void test_degenerate() {
    check(nvfp4_refine_rung_plan(EXHAUSTIVE, 0, 8192, 262144).empty(), "no candidates yields no rungs");
    check(nvfp4_refine_rung_plan(EXHAUSTIVE, 8, 8192, 0).empty(), "no sample yields no rungs");

    // Coarse sample larger than the refine sample: one full-width rung.
    const auto rungs = nvfp4_refine_rung_plan(EXHAUSTIVE, 128, 1 << 20, 8192);
    check(rungs.size() == 1, "coarse wider than refine collapses to a single rung");
    check(rungs.back().sample_nb == 8192, "collapsed rung still uses the refine sample");

    // Pathological params must still terminate with a valid plan.
    const nvfp4_refine_params silly = { 0, 0, 0 };
    const auto safe = nvfp4_refine_rung_plan(silly, 128, 8192, 262144);
    check(!safe.empty() && safe.back().sample_nb == 262144, "invalid params fall back safely");
}

int main() {
    test_last_rung_is_full_sample();
    test_final_field_respects_min_alive();
    test_monotonic();
    test_never_below_coarse();
    test_cheaper_than_flat();
    test_degenerate();

    printf("%s: %d checks passed\n", __func__, g_checks);
    return 0;
}
