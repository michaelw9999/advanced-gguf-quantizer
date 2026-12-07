#pragma once

// Block selection for NVFP4 selector weight samples.
//
// This is pure integer math with no CUDA dependency, kept in its own header so
// the host gather, any future device gather, and the CPU test suite all agree
// on which weight blocks a sample contains. Changing the formula changes which
// weights the selector scores and therefore which policy it picks, so it is
// covered by tests/test-nvfp4-sample-index.cpp.

#include <cstdint>

#if defined(__CUDACC__)
#define NVFP4_SAMPLE_INDEX_FN static __host__ __device__ __forceinline__
#else
#define NVFP4_SAMPLE_INDEX_FN static inline
#endif

// Deliberately not ::min/::max: under nvcc those resolve to different overload
// sets on host and device, and any drift silently changes the sample.
NVFP4_SAMPLE_INDEX_FN int64_t nvfp4_sample_i64_max(int64_t a, int64_t b) {
    return a > b ? a : b;
}

NVFP4_SAMPLE_INDEX_FN int64_t nvfp4_sample_i64_min(int64_t a, int64_t b) {
    return a < b ? a : b;
}

// Maps sample slot `is` to a block index in [0, nb_total).
//
// For a row-shaped tensor with enough slots, half the sample is spread evenly
// across the whole tensor and half is spread across rows at four fixed offsets
// within each row, so both global and row-local structure are represented.
// Everything else falls back to an even stride. `sample_phase` rotates the
// selection so repeated passes can look at different weights.
NVFP4_SAMPLE_INDEX_FN int64_t nvfp4_selector_sample_block_index(
        int64_t is,
        int64_t sample_nb,
        int64_t nb_total,
        int64_t row_blocks,
        int64_t sample_phase) {
    if (nb_total <= 1 || sample_nb <= 1) {
        return 0;
    }
    const int64_t phase_shift = sample_phase > 0 ? (sample_phase % nb_total) : 0;
    if (row_blocks > 1 && nb_total > row_blocks && sample_nb >= 8) {
        const int64_t global_nb = sample_nb / 2;
        if (is < global_nb) {
            const int64_t base = (is * (nb_total - 1)) / nvfp4_sample_i64_max(1, global_nb - 1);
            return (base + phase_shift) % nb_total;
        }
        const int64_t nrows = nb_total / row_blocks;
        const int64_t rowwise_nb = sample_nb - global_nb;
        const int64_t row_group = nvfp4_sample_i64_max(1, (rowwise_nb + 3) / 4);
        const int64_t js = is - global_nb;
        const int64_t row_slot = js / 4;
        const int64_t phase = (js + phase_shift) % 4;
        const int64_t row_base = row_group <= 1 ? 0 : (row_slot * (nrows - 1)) / (row_group - 1);
        const int64_t row = nrows > 0 ? (row_base + (phase_shift % nvfp4_sample_i64_max(1, nrows))) % nrows : 0;

        int64_t block_in_row = 0;
        switch ((int) phase) {
            case 0: block_in_row = 0; break;
            case 1: block_in_row = row_blocks / 3; break;
            case 2: block_in_row = (2 * row_blocks) / 3; break;
            default: block_in_row = row_blocks - 1; break;
        }
        return nvfp4_sample_i64_min(nb_total - 1, row * row_blocks + nvfp4_sample_i64_min(row_blocks - 1, block_in_row));
    }
    return ((is * (nb_total - 1)) / (sample_nb - 1) + phase_shift) % nb_total;
}

// Even stride over the whole tensor: slot i lands on block
// i*(nb_total-1)/(sample_nb-1). This is what the encoder autotune's coarse and
// refine samples use. Note it is monotone, so a prefix of a larger sample is
// the tensor's leading rows rather than a subsample of it; that is why the
// refine stage gathers a fresh sample for each rung instead of prefixing one.
NVFP4_SAMPLE_INDEX_FN int64_t nvfp4_linear_sample_block_index(
        int64_t is,
        int64_t sample_nb,
        int64_t nb_total,
        int64_t phase) {
    if (nb_total <= 1 || sample_nb <= 1) {
        return 0;
    }
    const int64_t ib = (is * (nb_total - 1)) / (sample_nb - 1);
    const int64_t phase_shift = phase > 0 ? (phase % nb_total) : 0;
    return (ib + phase_shift) % nb_total;
}
