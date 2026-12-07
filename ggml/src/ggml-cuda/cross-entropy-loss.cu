#include "common.cuh"
#include "cross-entropy-loss.cuh"
#include "sum.cuh"

#include <cmath>
#include <cstdint>

template <bool use_shared>
static __global__ void cross_entropy_loss_f32(
        const float * __restrict__ logits, const float * __restrict__ labels, float * __restrict__ dst, const int nclasses, const int k) {
    extern __shared__ float tmp[];

    logits += int64_t(blockIdx.x)*nclasses;
    labels += int64_t(blockIdx.x)*nclasses;

    // Find maximum for softmax:
    float max_logit = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = logits[i];
        max_logit = fmaxf(max_logit, val);

        if (use_shared) {
            tmp[i] = val;
        }
    }
    max_logit = warp_reduce_max(max_logit);

    // Calculate log(softmax(logits)) which is just logits - max:
    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float logit_i = use_shared ? tmp[i] : logits[i];
        sum += expf(logit_i - max_logit);
    }
    sum = warp_reduce_sum(sum);
    sum = logf(sum);

    // log(exp(logits - max) / sum) = (logits - max) - log(sum)
    float loss = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float logit_i = use_shared ? tmp[i] : logits[i];
        loss += (logit_i - max_logit - sum) * labels[i];
    }
    loss = -warp_reduce_sum(loss) / (float)k;

    if (threadIdx.x != 0) {
        return;
    }

    dst[blockIdx.x] = loss;
}

template <bool use_shared>
static __global__ void cross_entropy_loss_sparse_f32(
        const float * __restrict__ logits,
        const int32_t * __restrict__ targets,
        const int32_t * __restrict__ valid_count,
        float * __restrict__ dst,
        const int nclasses) {
    extern __shared__ float tmp[];

    logits += int64_t(blockIdx.x)*nclasses;
    const int32_t target = targets[blockIdx.x];
    if (target < 0 || target >= nclasses) {
        if (threadIdx.x == 0) {
            dst[blockIdx.x] = 0.0f;
        }
        return;
    }

    float max_logit = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float value = logits[i];
        max_logit = fmaxf(max_logit, value);
        if (use_shared) {
            tmp[i] = value;
        }
    }
    max_logit = warp_reduce_max(max_logit);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float value = use_shared ? tmp[i] : logits[i];
        sum += expf(value - max_logit);
    }
    sum = warp_reduce_sum(sum);

    if (threadIdx.x == 0) {
        const int count = valid_count[0] > 0 ? valid_count[0] : 1;
        const float target_logit = use_shared ? tmp[target] : logits[target];
        dst[blockIdx.x] = (logf(sum) + max_logit - target_logit)/(float) count;
    }
}

static __global__ void cross_entropy_sparse_count_valid_i32(
        const int32_t * __restrict__ targets,
        int32_t * __restrict__ valid_count,
        const int nrows,
        const int nclasses) {
    const int row = (int) blockIdx.x*blockDim.x + (int) threadIdx.x;
    if (row < nrows && targets[row] >= 0 && targets[row] < nclasses) {
        atomicAdd(valid_count, 1);
    }
}

static void cross_entropy_sparse_count_valid_cuda(
        const int32_t * targets,
        int32_t * valid_count,
        const int64_t nrows,
        const int64_t nclasses,
        cudaStream_t stream) {
    GGML_ASSERT(nrows > 0 && nrows <= INT_MAX);
    GGML_ASSERT(nclasses > 0 && nclasses <= INT_MAX);
    constexpr int threads = 256;
    const int blocks = ((int) nrows + threads - 1)/threads;
    CUDA_CHECK(cudaMemsetAsync(valid_count, 0, sizeof(*valid_count), stream));
    cross_entropy_sparse_count_valid_i32<<<blocks, threads, 0, stream>>>(
        targets, valid_count, (int) nrows, (int) nclasses);
    CUDA_CHECK(cudaGetLastError());
}

template <bool use_shared>
static __global__ void cross_entropy_loss_back_f32(
        const float * __restrict__ grad, const float * __restrict__ logits, const float * __restrict__ labels,
        float * __restrict__ dst, const int nclasses) {
    extern __shared__ float tmp[];

    logits += int64_t(blockIdx.x)*nclasses;
    labels += int64_t(blockIdx.x)*nclasses;
    dst    += int64_t(blockIdx.x)*nclasses;

    float maxval = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = logits[i];
        maxval = fmaxf(maxval, val);

        if (use_shared) {
            tmp[i] = val;
        }
    }
    maxval = warp_reduce_max(maxval);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = expf((use_shared ? tmp[i] : logits[i]) - maxval);
        sum += val;

        if (use_shared) {
            tmp[i] = val;
        } else {
            dst[i] = val;
        }
    }
    sum = warp_reduce_sum(sum);
    const float sm_scale = 1.0f/sum;

    const float d_by_nrows = *grad/gridDim.x;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float val = use_shared ? tmp[i] : dst[i];
        dst[i] = (val*sm_scale - labels[i])*d_by_nrows;
    }
}

template <bool use_shared>
static __global__ void cross_entropy_loss_sparse_back_f32(
        const float * __restrict__ grad,
        const float * __restrict__ logits,
        const int32_t * __restrict__ targets,
        const int32_t * __restrict__ valid_count,
        float * __restrict__ dst,
        const int nclasses) {
    extern __shared__ float tmp[];

    logits += int64_t(blockIdx.x)*nclasses;
    dst    += int64_t(blockIdx.x)*nclasses;
    const int32_t target = targets[blockIdx.x];

    if (target < 0 || target >= nclasses) {
        for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
            dst[i] = 0.0f;
        }
        return;
    }

    float max_logit = -INFINITY;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float value = logits[i];
        max_logit = fmaxf(max_logit, value);
        if (use_shared) {
            tmp[i] = value;
        }
    }
    max_logit = warp_reduce_max(max_logit);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float value = expf((use_shared ? tmp[i] : logits[i]) - max_logit);
        sum += value;
        if (use_shared) {
            tmp[i] = value;
        } else {
            dst[i] = value;
        }
    }
    sum = warp_reduce_sum(sum);

    const int count = valid_count[0] > 0 ? valid_count[0] : 1;
    const float scale = *grad/(float) count;
    for (int i = threadIdx.x; i < nclasses; i += WARP_SIZE) {
        const float value = use_shared ? tmp[i] : dst[i];
        dst[i] = (value/sum - (i == target ? 1.0f : 0.0f))*scale;
    }
}

void ggml_cuda_cross_entropy_loss(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();

    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num(nrows, 1, 1);
    const size_t nbytes_shared = ne00*sizeof(float);

    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    ggml_cuda_pool_alloc<float> dst_tmp(pool, blocks_num.x);

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_f32<true>), smpbo);
        cross_entropy_loss_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(src0_d, src1_d, dst_tmp.ptr, ne00, nrows);
    } else {
        cross_entropy_loss_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(src0_d, src1_d, dst_tmp.ptr, ne00, nrows);
    }
    CUDA_CHECK(cudaGetLastError());

    // Combine results from individual blocks:
    sum_f32_cuda(pool, dst_tmp.ptr, dst_d, blocks_num.x, stream);
}

void ggml_cuda_cross_entropy_loss_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * logits = dst->src[0];
    const ggml_tensor * labels = dst->src[1];

    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(logits));
    GGML_ASSERT(ggml_is_contiguous(labels));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t nclasses = logits->ne[0];
    const int64_t nrows = ggml_nrows(logits);
    GGML_ASSERT(ggml_nelements(labels) >= nrows);
    GGML_ASSERT(nclasses > 0 && nclasses <= INT_MAX);
    GGML_ASSERT(nrows > 0 && nrows <= INT_MAX);

    const float * logits_d = (const float *) logits->data;
    const int32_t * labels_d = (const int32_t *) labels->data;
    float * dst_d = (float *) dst->data;

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();
    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num((unsigned int) nrows, 1, 1);
    const size_t nbytes_shared = nclasses*sizeof(float);
    const int id = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    ggml_cuda_pool_alloc<float> row_losses(pool, blocks_num.x);
    ggml_cuda_pool_alloc<int32_t> valid_count(pool, 1);
    cross_entropy_sparse_count_valid_cuda(labels_d, valid_count.ptr, nrows, nclasses, stream);

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_sparse_f32<true>), smpbo);
        cross_entropy_loss_sparse_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(
            logits_d, labels_d, valid_count.ptr, row_losses.ptr, (int) nclasses);
    } else {
        cross_entropy_loss_sparse_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(
            logits_d, labels_d, valid_count.ptr, row_losses.ptr, (int) nclasses);
    }
    CUDA_CHECK(cudaGetLastError());
    sum_f32_cuda(pool, row_losses.ptr, dst_d, blocks_num.x, stream);
}

void ggml_cuda_cross_entropy_loss_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0];
    const ggml_tensor * src0f = dst->src[1];
    const ggml_tensor * src1f = dst->src[2];

    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(src1f->type == GGML_TYPE_F32);
    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_is_contiguous(src0f));
    GGML_ASSERT(ggml_is_contiguous(src1f));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0f, src1f));
    GGML_ASSERT(ggml_are_same_shape(src0f, dst));

    const int64_t ne00  = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    const float * src1f_d = (const float *) src1f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num(nrows, 1, 1);
    const size_t nbytes_shared = ne00*sizeof(float);

    const int    id    = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_back_f32<true>), smpbo);
        cross_entropy_loss_back_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(grad_d, src0f_d, src1f_d, dst_d, ne00);
    } else {
        cross_entropy_loss_back_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(grad_d, src0f_d, src1f_d, dst_d, ne00);
    }
}

void ggml_cuda_cross_entropy_loss_sparse_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad   = dst->src[0];
    const ggml_tensor * logits = dst->src[1];
    const ggml_tensor * labels = dst->src[2];

    GGML_ASSERT(grad->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(ggml_is_contiguous(logits));
    GGML_ASSERT(ggml_is_contiguous(labels));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(logits, dst));

    const int64_t nclasses = logits->ne[0];
    const int64_t nrows = ggml_nrows(logits);
    GGML_ASSERT(ggml_nelements(labels) >= nrows);
    GGML_ASSERT(nclasses > 0 && nclasses <= INT_MAX);
    GGML_ASSERT(nrows > 0 && nrows <= INT_MAX);

    const float * grad_d = (const float *) grad->data;
    const float * logits_d = (const float *) logits->data;
    const int32_t * labels_d = (const int32_t *) labels->data;
    float * dst_d = (float *) dst->data;

    ggml_cuda_pool & pool = ctx.pool();
    cudaStream_t stream = ctx.stream();
    const dim3 blocks_dim(WARP_SIZE, 1, 1);
    const dim3 blocks_num((unsigned int) nrows, 1, 1);
    const size_t nbytes_shared = nclasses*sizeof(float);
    const int id = ggml_cuda_get_device();
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    ggml_cuda_pool_alloc<int32_t> valid_count(pool, 1);
    cross_entropy_sparse_count_valid_cuda(labels_d, valid_count.ptr, nrows, nclasses, stream);

    if (nbytes_shared <= smpbo) {
        CUDA_SET_SHARED_MEMORY_LIMIT((cross_entropy_loss_sparse_back_f32<true>), smpbo);
        cross_entropy_loss_sparse_back_f32<true><<<blocks_num, blocks_dim, nbytes_shared, stream>>>(
            grad_d, logits_d, labels_d, valid_count.ptr, dst_d, (int) nclasses);
    } else {
        cross_entropy_loss_sparse_back_f32<false><<<blocks_num, blocks_dim, 0, stream>>>(
            grad_d, logits_d, labels_d, valid_count.ptr, dst_d, (int) nclasses);
    }
    CUDA_CHECK(cudaGetLastError());
}
