#pragma once

// Successive-halving schedule for the NVFP4 encoder refine stage.
//
// Scoring every coarse survivor against the full refine sample is the most
// expensive step of the encoder search, and by that point most survivors are
// already out of contention. The schedule below evaluates the field on a small
// slice of the refine sample, keeps the leaders, grows the slice, and repeats,
// so only a small final field pays for the whole sample.
//
// Kept as a pure function with no CUDA dependency so the search loop and the
// CPU tests share one definition. Narrowing too fast loses the true best
// candidate to sampling noise, so the properties this must hold - the last rung
// always uses the full sample, the field never drops below min_alive, and the
// schedule always terminates - are covered by
// tests/test-nvfp4-refine-schedule.cpp.

#include "ggml-cuda.h"

#include <cstdint>
#include <vector>

struct nvfp4_refine_rung {
    int64_t sample_nb;   // blocks scored at this rung
    int     n_alive;     // candidates entering this rung
};

struct nvfp4_refine_params {
    int start_div;  // first rung is refine_nb / start_div
    int shrink;     // sample grows, and the field shrinks, by this factor
    int min_alive;  // never narrow below this many candidates
};

// Shape per search depth. Defined here rather than in the .cu so the CPU tests
// exercise the tables the encoder actually uses instead of a hand-copied mirror
// that can drift. Rungs start at refine_cap/start_div and grow by `shrink`
// until they reach the full sample, keeping at least `min_alive` candidates
// for the last rung so the pick is never decided by a single noisy score.
inline nvfp4_refine_params nvfp4_refine_params_for_depth(int depth) {
    switch (depth) {
        case NVFP4_CUDA_RSF_DEPTH_EXHAUSTIVE: return { 16, 4, 8 };
        case NVFP4_CUDA_RSF_DEPTH_DEEPER:     return {  8, 4, 6 };
        case NVFP4_CUDA_RSF_DEPTH_DEEP:       return {  4, 4, 4 };
        default:                              return {  1, 1, 1 };
    }
}

// Builds the rung plan. coarse_nb is a floor on the first rung: a rung smaller
// than what the coarse pass already measured would be strictly less informative
// than the ranking that produced this field.
inline std::vector<nvfp4_refine_rung> nvfp4_refine_rung_plan(
        const nvfp4_refine_params & params,
        int n_candidates,
        int64_t coarse_nb,
        int64_t refine_nb) {
    std::vector<nvfp4_refine_rung> rungs;
    if (n_candidates <= 0 || refine_nb <= 0) {
        return rungs;
    }

    const int start_div = params.start_div > 0 ? params.start_div : 1;
    const int shrink    = params.shrink    > 1 ? params.shrink    : 1;
    const int min_alive = params.min_alive > 0 ? params.min_alive : 1;

    int alive = n_candidates;
    int64_t nb = refine_nb / start_div;
    if (nb < coarse_nb) {
        nb = coarse_nb;
    }
    if (nb < 1) {
        nb = 1;
    }

    // No narrowing configured, or the field is already at the floor: one rung
    // at the full sample, which is the original flat behaviour.
    if (shrink == 1 || alive <= min_alive || nb >= refine_nb) {
        rungs.push_back({ refine_nb, alive });
        return rungs;
    }

    while (true) {
        rungs.push_back({ nb, alive });

        int keep = (alive + shrink - 1) / shrink;
        if (keep < min_alive) {
            keep = min_alive;
        }
        if (keep > alive) {
            keep = alive;
        }

        const int64_t next_nb = nb > refine_nb / shrink ? refine_nb : nb * shrink;

        // Once the field cannot narrow further, spend the full sample on it and
        // stop. Without this the loop could repeat a rung forever.
        if (keep == alive || next_nb >= refine_nb) {
            rungs.push_back({ refine_nb, keep });
            return rungs;
        }

        alive = keep;
        nb = next_nb;
    }
}

// Total blocks scored across the plan, in units of candidate-blocks. Used by
// tests to assert the schedule is actually cheaper than the flat pass.
inline int64_t nvfp4_refine_plan_cost(const std::vector<nvfp4_refine_rung> & rungs) {
    int64_t cost = 0;
    for (const nvfp4_refine_rung & rung : rungs) {
        cost += (int64_t) rung.n_alive * rung.sample_nb;
    }
    return cost;
}
