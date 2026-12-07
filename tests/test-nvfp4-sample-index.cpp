// CPU tests for NVFP4 selector weight-sample block selection.
//
// The selector scores candidate policies on a sample of each tensor's weight
// blocks. Which blocks land in that sample decides which policy wins, so the
// mapping has to stay stable and well-formed. These tests run on the host with
// no CUDA involved, which is exactly the point: the gather moved to the host
// and must keep producing the same sample the device gather did.

#include "../ggml/src/ggml-cuda/nvfp4-sample-index.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>

#include <set>
#include <vector>

static int g_checks = 0;

static void check(bool cond, const char * what) {
    ++g_checks;
    if (!cond) {
        fprintf(stderr, "FAILED: %s\n", what);
        assert(false);
    }
}

// Every slot must land inside the tensor, for a spread of shapes that covers
// the row-shaped branch, the even-stride fallback, and the degenerate sizes.
static void test_indices_in_range() {
    const int64_t row_blocks_set[] = { 1, 2, 7, 64, 256, 1024 };
    const int64_t nrows_set[]      = { 1, 2, 3, 17, 128, 4096 };
    const int64_t sample_set[]     = { 1, 2, 7, 8, 9, 64, 4096, 16384 };
    const int64_t phase_set[]      = { 0, 1, 3, 97, 100003 };

    for (int64_t row_blocks : row_blocks_set) {
        for (int64_t nrows : nrows_set) {
            const int64_t nb_total = row_blocks * nrows;
            for (int64_t sample_nb : sample_set) {
                if (sample_nb > nb_total) {
                    continue;
                }
                for (int64_t phase : phase_set) {
                    for (int64_t is = 0; is < sample_nb; ++is) {
                        const int64_t idx = nvfp4_selector_sample_block_index(
                            is, sample_nb, nb_total, row_blocks, phase);
                        check(idx >= 0 && idx < nb_total, "sample index inside tensor");
                    }
                }
            }
        }
    }
}

// A full-coverage request must actually reach every block. If this regresses,
// the selector silently starts judging tensors on a subset of their weights.
static void test_full_sample_covers_everything() {
    const int64_t row_blocks = 64;
    const int64_t nrows = 8;
    const int64_t nb_total = row_blocks * nrows;

    std::set<int64_t> seen;
    for (int64_t is = 0; is < nb_total; ++is) {
        seen.insert(nvfp4_selector_sample_block_index(is, nb_total, nb_total, /*row_blocks =*/ 1, /*phase =*/ 0));
    }
    check((int64_t) seen.size() == nb_total, "even stride at full width covers every block");
}

// The row-shaped branch should spread the global half across the tensor rather
// than clustering it, and should hit all four in-row offsets.
static void test_rowwise_branch_structure() {
    const int64_t row_blocks = 128;
    const int64_t nrows = 64;
    const int64_t nb_total = row_blocks * nrows;
    const int64_t sample_nb = 512;

    std::set<int64_t> global_rows;
    std::set<int64_t> rowwise_offsets;
    const int64_t global_nb = sample_nb / 2;

    for (int64_t is = 0; is < sample_nb; ++is) {
        const int64_t idx = nvfp4_selector_sample_block_index(is, sample_nb, nb_total, row_blocks, 0);
        if (is < global_nb) {
            global_rows.insert(idx / row_blocks);
        } else {
            rowwise_offsets.insert(idx % row_blocks);
        }
    }

    check(global_rows.size() > 1, "global half spans more than one row");
    check(rowwise_offsets.size() == 4, "row-local half uses all four in-row offsets");
}

// Phase exists so repeated passes look at different weights. Phase 0 and a
// non-zero phase must not produce the same sample.
static void test_phase_shifts_selection() {
    const int64_t row_blocks = 256;
    const int64_t nrows = 32;
    const int64_t nb_total = row_blocks * nrows;
    const int64_t sample_nb = 1024;

    bool differs = false;
    for (int64_t is = 0; is < sample_nb; ++is) {
        const int64_t a = nvfp4_selector_sample_block_index(is, sample_nb, nb_total, row_blocks, 0);
        const int64_t b = nvfp4_selector_sample_block_index(is, sample_nb, nb_total, row_blocks, 12345);
        if (a != b) {
            differs = true;
            break;
        }
    }
    check(differs, "non-zero phase selects a different sample");
}

// Selection must be a pure function of its arguments: the host gather calls it
// once per slot and any hidden state would desynchronise repeated runs.
static void test_deterministic() {
    for (int64_t is = 0; is < 256; ++is) {
        const int64_t a = nvfp4_selector_sample_block_index(is, 256, 8192, 64, 7);
        const int64_t b = nvfp4_selector_sample_block_index(is, 256, 8192, 64, 7);
        check(a == b, "selection is deterministic");
    }
}

// Degenerate shapes must clamp rather than read out of bounds.
static void test_degenerate_shapes() {
    check(nvfp4_selector_sample_block_index(0, 1, 1, 1, 0) == 0, "single block tensor");
    check(nvfp4_selector_sample_block_index(0, 1, 4096, 64, 0) == 0, "single sample slot");
    check(nvfp4_selector_sample_block_index(5, 8, 1, 1, 0) == 0, "single block with many slots");
}

// The linear sampler is an even stride, so a prefix of it is not a subsample:
// the first k slots cover only the leading k/sample_nb of the tensor. This is
// the property that forces the encoder refine stage to gather per rung.
static void test_linear_sampler() {
    const int64_t nb_total = 65536;
    const int64_t sample_nb = 4096;
    for (int64_t is = 0; is < sample_nb; ++is) {
        const int64_t idx = nvfp4_linear_sample_block_index(is, sample_nb, nb_total, 0);
        check(idx >= 0 && idx < nb_total, "linear index inside tensor");
        if (is > 0) {
            check(idx >= nvfp4_linear_sample_block_index(is - 1, sample_nb, nb_total, 0), "linear sample is monotone");
        }
    }
    check(nvfp4_linear_sample_block_index(0, sample_nb, nb_total, 0) == 0, "linear sample starts at block zero");
    check(nvfp4_linear_sample_block_index(sample_nb - 1, sample_nb, nb_total, 0) == nb_total - 1, "linear sample reaches the last block");

    const int64_t k = sample_nb / 16;
    int64_t max_idx = 0;
    for (int64_t is = 0; is < k; ++is) {
        const int64_t idx = nvfp4_linear_sample_block_index(is, sample_nb, nb_total, 0);
        max_idx = idx > max_idx ? idx : max_idx;
    }
    check(max_idx < nb_total / 8, "a 1/16 prefix of a linear sample covers only the tensor's leading rows");
    check(nvfp4_linear_sample_block_index(3, 8, 1, 0) == 0, "single block tensor");
}

int main() {
    test_linear_sampler();
    test_indices_in_range();
    test_full_sample_covers_everything();
    test_rowwise_branch_structure();
    test_phase_shifts_selection();
    test_deterministic();
    test_degenerate_shapes();

    printf("%s: %d checks passed\n", __func__, g_checks);
    return 0;
}
