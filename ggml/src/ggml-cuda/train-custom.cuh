static __global__ void k_mul_mat_id_back_src0(
        const float   * __restrict__ grad,
        const float   * __restrict__ input,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dst,
        int64_t total,
        int64_t cols,
        int64_t rows,
        int64_t n_used,
        int64_t n_tokens,
        int64_t input_used) {
    const int64_t stride = int64_t(blockDim.x)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t col = i % cols;
        const int64_t q0 = i / cols;
        const int64_t row = q0 % rows;
        const int64_t expert = q0 / rows;
        float sum = 0.0f;
        for (int64_t token = 0; token < n_tokens; ++token) {
            for (int64_t used = 0; used < n_used; ++used) {
                if (int64_t(ids[used + token*n_used]) == expert) {
                    sum += grad[row + rows*(used + n_used*token)] *
                           input[col + cols*((used % input_used) + input_used*token)];
                }
            }
        }
        dst[i] = sum;
    }
}

static __global__ void k_mul_mat_id_back_src1(
        const float   * __restrict__ experts,
        const float   * __restrict__ grad,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dst,
        int64_t total,
        int64_t cols,
        int64_t input_used,
        int64_t n_tokens,
        int64_t rows,
        int64_t n_used,
        int64_t n_expert) {
    const int64_t stride = int64_t(blockDim.x)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t col = i % cols;
        const int64_t q0 = i / cols;
        const int64_t input_slot = q0 % input_used;
        const int64_t token = q0 / input_used;
        float sum = 0.0f;
        for (int64_t used = input_slot; used < n_used; used += input_used) {
            const int64_t expert = ids[used + token*n_used];
            if (expert < 0 || expert >= n_expert) {
                continue;
            }
            for (int64_t row = 0; row < rows; ++row) {
                sum += experts[col + cols*(row + rows*expert)] *
                       grad[row + rows*(used + n_used*token)];
            }
        }
        dst[i] = sum;
    }
}

static __device__ __forceinline__ void ggml_cuda_train_q4k_scale_min(
        int group, const uint8_t * packed, uint8_t & scale, uint8_t & minimum) {
    if (group < 4) {
        scale = packed[group] & 63;
        minimum = packed[group + 4] & 63;
    } else {
        scale = (packed[group + 4] & 15) | ((packed[group - 4] >> 6) << 4);
        minimum = (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
    }
}

static __device__ __forceinline__ float ggml_cuda_train_packed_value(
        const void * packed,
        int32_t type,
        bool nvfp4_blackwell,
        int64_t index,
        int64_t columns,
        int64_t rows) {
    if (type == GGML_TYPE_Q4_0) {
        const block_q4_0 & block = static_cast<const block_q4_0 *>(packed)[index/QK4_0];
        const int element = int(index % QK4_0);
        const uint8_t q = block.qs[element & 15];
        const int value = (element < 16 ? (q & 15) : (q >> 4)) - 8;
        return __half2float(block.d)*value;
    }
    if (type == GGML_TYPE_Q4_1) {
        const block_q4_1 & block = static_cast<const block_q4_1 *>(packed)[index/QK4_1];
        const int element = int(index % QK4_1);
        const uint8_t q = block.qs[element & 15];
        const int value = element < 16 ? (q & 15) : (q >> 4);
        const float2 dm = __half22float2(block.dm);
        return dm.x*value + dm.y;
    }
    if (type == GGML_TYPE_Q5_0) {
        const block_q5_0 & block = static_cast<const block_q5_0 *>(packed)[index/QK5_0];
        const int element = int(index % QK5_0);
        const uint8_t q = block.qs[element & 15];
        const uint32_t qh = uint32_t(block.qh[0]) |
            (uint32_t(block.qh[1]) << 8) |
            (uint32_t(block.qh[2]) << 16) |
            (uint32_t(block.qh[3]) << 24);
        const int low = element < 16 ? (q & 15) : (q >> 4);
        const int value = low + int(((qh >> element) & 1u) << 4) - 16;
        return __half2float(block.d)*value;
    }
    if (type == GGML_TYPE_Q5_1) {
        const block_q5_1 & block = static_cast<const block_q5_1 *>(packed)[index/QK5_1];
        const int element = int(index % QK5_1);
        const uint8_t q = block.qs[element & 15];
        const uint32_t qh = uint32_t(block.qh[0]) |
            (uint32_t(block.qh[1]) << 8) |
            (uint32_t(block.qh[2]) << 16) |
            (uint32_t(block.qh[3]) << 24);
        const int low = element < 16 ? (q & 15) : (q >> 4);
        const int value = low + int(((qh >> element) & 1u) << 4);
        const float2 dm = __half22float2(block.dm);
        return dm.x*value + dm.y;
    }
    if (type == GGML_TYPE_Q8_0) {
        const block_q8_0 & block =
            static_cast<const block_q8_0 *>(packed)[index/QK8_0];
        return __half2float(block.d)*block.qs[index % QK8_0];
    }
    if (type == GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(nvfp4_blackwell, columns, rows);
        const block_nvfp4 & block =
            static_cast<const block_nvfp4 *>(packed)[index/QK_NVFP4];
        const int element = int(index % QK_NVFP4);
        const int sub = element/QK_NVFP4_SUB;
        const int rem = element % QK_NVFP4_SUB;
        const uint8_t q = block.qs[sub*(QK_NVFP4_SUB/2) + (rem & 7)];
        const uint8_t code = rem < 8 ? (q & 15) : (q >> 4);
        return ggml_cuda_ue4m3_to_fp32(block.d[sub])*kvalues_mxfp4[code];
    }
    if (type == GGML_TYPE_Q2_K) {
        const block_q2_K & block =
            static_cast<const block_q2_K *>(packed)[index/QK_K];
        const int element = int(index % QK_K);
        const int group = element/16;
        const int within_half = element % 128;
        const int shift = 2*(within_half/32);
        const uint8_t q = block.qs[(element/128)*32 + (within_half & 31)];
        const uint8_t scale_min = block.scales[group];
        const float2 dm = __half22float2(block.dm);
        return dm.x*(scale_min & 15)*((q >> shift) & 3) -
            dm.y*(scale_min >> 4);
    }
    if (type == GGML_TYPE_Q3_K) {
        const block_q3_K & block =
            static_cast<const block_q3_K *>(packed)[index/QK_K];
        const int element = int(index % QK_K);
        const int group = element/16;
        int scale = group < 8
            ? (block.scales[group] & 15)
            : (block.scales[group - 8] >> 4);
        scale |= ((block.scales[8 + group % 4] >> (2*(group/4))) & 3) << 4;
        scale -= 32;
        const int within_half = element % 128;
        const int shift = 2*(within_half/32);
        const int lane = within_half & 31;
        const uint8_t q = block.qs[(element/128)*32 + lane];
        const uint8_t high_mask = uint8_t(1u << (element/32));
        const int quant = ((q >> shift) & 3) -
            ((block.hmask[lane] & high_mask) ? 0 : 4);
        return __half2float(block.d)*scale*quant;
    }
    if (type == GGML_TYPE_Q4_K) {
        const block_q4_K & block =
            static_cast<const block_q4_K *>(packed)[index/QK_K];
        const int element = int(index % QK_K);
        const int group = element/32;
        uint8_t scale;
        uint8_t minimum;
        ggml_cuda_train_q4k_scale_min(group, block.scales, scale, minimum);
        const int chunk = element/64;
        const int within = element % 64;
        const uint8_t q = block.qs[chunk*32 + (within & 31)];
        const int quant = within < 32 ? (q & 15) : (q >> 4);
        return __half2float(block.data.d)*scale*quant -
            __half2float(block.data.dmin)*minimum;
    }
    if (type == GGML_TYPE_Q5_K) {
        const block_q5_K & block =
            static_cast<const block_q5_K *>(packed)[index/QK_K];
        const int element = int(index % QK_K);
        const int group = element/32;
        uint8_t scale;
        uint8_t minimum;
        ggml_cuda_train_q4k_scale_min(group, block.scales, scale, minimum);
        const int chunk = element/64;
        const int within = element % 64;
        const int lane = within & 31;
        const uint8_t low = within < 32
            ? (block.qs[chunk*32 + lane] & 15)
            : (block.qs[chunk*32 + lane] >> 4);
        const uint8_t high_mask =
            uint8_t(1u << (2*chunk + (within >= 32 ? 1 : 0)));
        const int quant = low + ((block.qh[lane] & high_mask) ? 16 : 0);
        return __half2float(block.data.d)*scale*quant -
            __half2float(block.data.dmin)*minimum;
    }
    const block_q6_K & block =
        static_cast<const block_q6_K *>(packed)[index/QK_K];
    const int element = int(index % QK_K);
    const int half_block = element/128;
    const int within = element % 128;
    const int lane = within & 31;
    const uint8_t qh = block.qh[half_block*32 + lane];
    int quant;
    if (within < 32) {
        quant = (block.ql[half_block*64 + lane] & 15) | (((qh >> 0) & 3) << 4);
    } else if (within < 64) {
        quant = (block.ql[half_block*64 + 32 + lane] & 15) | (((qh >> 2) & 3) << 4);
    } else if (within < 96) {
        quant = (block.ql[half_block*64 + lane] >> 4) | (((qh >> 4) & 3) << 4);
    } else {
        quant = (block.ql[half_block*64 + 32 + lane] >> 4) | (((qh >> 6) & 3) << 4);
    }
    return __half2float(block.d)*block.scales[element/16]*(quant - 32);
}

static __device__ __forceinline__ float ggml_cuda_train_nvfp4_tensor_scale(
        const void * packed,
        bool nvfp4_blackwell,
        int64_t plane,
        const float * canonical_scale,
        int64_t canonical_scale_count) {
    GGML_UNUSED_VARS(packed, nvfp4_blackwell);
    float scale = 1.0f;
    if (canonical_scale != nullptr && canonical_scale_count > 0) {
        scale = canonical_scale[canonical_scale_count == 1 ? 0 : plane];
    }
    return scale > 0.0f && isfinite(scale) ? scale : 1.0f;
}

static __global__ void k_packed_mul_mat_back_src1(
        const void  * __restrict__ weights,
        const float * __restrict__ grad,
        float       * __restrict__ dst,
        int32_t type,
        bool nvfp4_blackwell,
        int64_t inner,
        int64_t output,
        int64_t tokens,
        const float * __restrict__ weight_scale,
        int64_t weight_scale_count) {
    constexpr int tile = 16;
    __shared__ float weight_tile[tile][tile + 1];
    __shared__ float grad_tile[tile][tile + 1];
    const int local_inner = int(threadIdx.x);
    const int local_token = int(threadIdx.y);
    const int64_t k = int64_t(blockIdx.x)*tile + local_inner;
    const int64_t token = int64_t(blockIdx.y)*tile + local_token;
    float sum = 0.0f;

    for (int64_t n0 = 0; n0 < output; n0 += tile) {
        const int64_t weight_row = n0 + local_token;
        weight_tile[local_token][local_inner] =
            weight_row < output && k < inner
                ? ggml_cuda_train_packed_value(
                    weights, type, nvfp4_blackwell,
                    weight_row*inner + k, inner, output)
                : 0.0f;
        const int64_t grad_column = n0 + local_inner;
        grad_tile[local_token][local_inner] =
            token < tokens && grad_column < output
                ? grad[grad_column + output*token]
                : 0.0f;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < tile; ++j) {
            sum = fmaf(grad_tile[local_token][j], weight_tile[j][local_inner], sum);
        }
        __syncthreads();
    }
    if (token < tokens && k < inner) {
        const float scale = type == GGML_TYPE_NVFP4
            ? ggml_cuda_train_nvfp4_tensor_scale(
                weights,
                nvfp4_blackwell,
                0,
                weight_scale,
                weight_scale_count)
            : 1.0f;
        dst[k + inner*token] = sum*scale;
    }
}

template<int subgroup_width>
static __global__ void k_packed_mul_mat_id_back_src1(
        const void    * __restrict__ weights,
        const float   * __restrict__ grad,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dst,
        int32_t type,
        bool nvfp4_blackwell,
        int64_t total,
        int64_t inner,
        int64_t input_used,
        int64_t output,
        int64_t n_used,
        int64_t n_expert,
        const float * __restrict__ weight_scale,
        int64_t weight_scale_count) {
    static_assert(WARP_SIZE % subgroup_width == 0, "subgroup must partition a CUDA warp");
    const int lane = threadIdx.x % subgroup_width;
    const int subgroups_per_block = blockDim.x/subgroup_width;
    const int subgroup = threadIdx.x/subgroup_width;
    const int64_t stride = int64_t(subgroups_per_block)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*subgroups_per_block + subgroup;
            i < total; i += stride) {
        const int64_t col = i % inner;
        const int64_t q0 = i/inner;
        const int64_t input_slot = q0 % input_used;
        const int64_t token = q0/input_used;
        float sum = 0.0f;
        for (int64_t used = input_slot; used < n_used; used += input_used) {
            int expert = lane == 0 ? ids[used + n_used*token] : 0;
            expert = __shfl_sync(0xffffffff, expert, 0, subgroup_width);
            if (expert < 0 || expert >= n_expert) {
                continue;
            }
            float scale = lane == 0 && type == GGML_TYPE_NVFP4
                ? ggml_cuda_train_nvfp4_tensor_scale(
                    weights,
                    nvfp4_blackwell,
                    expert,
                    weight_scale,
                    weight_scale_count)
                : 1.0f;
            scale = __shfl_sync(0xffffffff, scale, 0, subgroup_width);
            float partial = 0.0f;
            for (int64_t out = lane; out < output; out += subgroup_width) {
                const int64_t weight_index =
                    col + inner*(out + output*expert);
                const float weight = ggml_cuda_train_packed_value(
                    weights,
                    type,
                    nvfp4_blackwell,
                    weight_index,
                    inner,
                    output);
                partial = fmaf(
                    scale*weight,
                    grad[out + output*(used + n_used*token)],
                    partial);
            }
            sum += warp_reduce_sum<subgroup_width>(partial);
        }
        if (lane == 0) {
            dst[i] = sum;
        }
    }
}

static __global__ void k_get_rows_back_batched(
        const float   * __restrict__ grad,
        const int32_t * __restrict__ ids,
        float         * __restrict__ dst,
        int64_t total,
        int64_t cols,
        int64_t rows,
        int64_t batch0,
        int64_t n_selected) {
    const int64_t stride = int64_t(blockDim.x)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t col = i % cols;
        const int64_t q0 = i / cols;
        const int64_t row = q0 % rows;
        const int64_t q1 = q0 / rows;
        const int64_t b0 = q1 % batch0;
        const int64_t b1 = q1 / batch0;
        float sum = 0.0f;
        for (int64_t selected = 0; selected < n_selected; ++selected) {
            if (int64_t(ids[selected + n_selected*(b0 + batch0*b1)]) == row) {
                sum += grad[col + cols*(selected + n_selected*(b0 + batch0*b1))];
            }
        }
        dst[i] = sum;
    }
}

static __global__ void k_ssm_conv_back_src0(
        const float * __restrict__ c,
        const float * __restrict__ grad,
        float       * __restrict__ dst,
        int64_t total,
        int64_t d_conv,
        int64_t d_inner,
        int64_t n_t) {
    const int64_t n_sx = d_conv - 1 + n_t;
    const int64_t stride = int64_t(blockDim.x)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t sx_t    = i % n_sx;
        const int64_t q0      = i / n_sx;
        const int64_t channel = q0 % d_inner;
        const int64_t seq     = q0 / d_inner;
        const int64_t t_begin = max(int64_t(0), sx_t - d_conv + 1);
        const int64_t t_end   = min(n_t - 1, sx_t);
        float sum = 0.0f;
        for (int64_t t = t_begin; t <= t_end; ++t) {
            sum = fmaf(
                grad[channel + d_inner*(t + n_t*seq)],
                c[sx_t - t + d_conv*channel],
                sum);
        }
        dst[i] = sum;
    }
}

static __global__ void k_ssm_conv_back_src1(
        const float * __restrict__ sx,
        const float * __restrict__ grad,
        float       * __restrict__ dst,
        int64_t total,
        int64_t d_conv,
        int64_t d_inner,
        int64_t n_t,
        int64_t n_s) {
    const int64_t n_sx = d_conv - 1 + n_t;
    const int64_t stride = int64_t(blockDim.x)*gridDim.x;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t kernel  = i % d_conv;
        const int64_t channel = i / d_conv;
        float sum = 0.0f;
        for (int64_t seq = 0; seq < n_s; ++seq) {
            for (int64_t t = 0; t < n_t; ++t) {
                sum = fmaf(
                    grad[channel + d_inner*(t + n_t*seq)],
                    sx[t + kernel + n_sx*(channel + d_inner*seq)],
                    sum);
            }
        }
        dst[i] = sum;
    }
}

static bool ggml_cuda_train_custom_supported(const ggml_tensor * op) {
    if (op->op != GGML_OP_CUSTOM || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }
    switch (ggml_custom_op_kind(op)) {
        case GGML_CUSTOM_OP_KIND_MUL_MAT_ID_BACK_SRC0: {
            const ggml_tensor * grad = op->src[0];
            const ggml_tensor * input = op->src[1];
            const ggml_tensor * ids = op->src[2];
            if (grad == nullptr || input == nullptr || ids == nullptr ||
                    grad->type != GGML_TYPE_F32 || input->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(grad) || !ggml_is_contiguous(input) || !ggml_is_contiguous(ids)) {
                return false;
            }
            return op->ne[3] == 1 &&
                grad->ne[0] == op->ne[1] && grad->ne[1] == ids->ne[0] && grad->ne[2] == ids->ne[1] &&
                input->ne[0] == op->ne[0] && input->ne[2] == ids->ne[1] &&
                ids->ne[0] > 0 && input->ne[1] > 0 && ids->ne[0] % input->ne[1] == 0;
        }
        case GGML_CUSTOM_OP_KIND_MUL_MAT_ID_BACK_SRC1: {
            const ggml_tensor * experts = op->src[0];
            const ggml_tensor * grad = op->src[1];
            const ggml_tensor * ids = op->src[2];
            if (experts == nullptr || grad == nullptr || ids == nullptr ||
                    experts->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(experts) || !ggml_is_contiguous(grad) || !ggml_is_contiguous(ids)) {
                return false;
            }
            return op->ne[3] == 1 && experts->ne[0] == op->ne[0] && experts->ne[3] == 1 &&
                grad->ne[0] == experts->ne[1] && grad->ne[1] == ids->ne[0] &&
                grad->ne[2] == op->ne[2] && ids->ne[1] == op->ne[2] &&
                ids->ne[0] > 0 && op->ne[1] > 0 && ids->ne[0] % op->ne[1] == 0;
        }
        case GGML_CUSTOM_OP_KIND_GET_ROWS_BACK_BATCHED: {
            const ggml_tensor * grad = op->src[0];
            const ggml_tensor * ids = op->src[1];
            if (grad == nullptr || ids == nullptr || grad->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(grad) || !ggml_is_contiguous(ids)) {
                return false;
            }
            return grad->ne[0] == op->ne[0] && grad->ne[1] == ids->ne[0] &&
                grad->ne[2] == op->ne[2] && grad->ne[3] == op->ne[3] &&
                ids->ne[1] == op->ne[2] && ids->ne[2] == op->ne[3] && ids->ne[0] > 0;
        }
        case GGML_CUSTOM_OP_KIND_PACKED_MUL_MAT_BACK_SRC1: {
            const ggml_tensor * weights = op->src[0];
            const ggml_tensor * grad = op->src[1];
            if (weights == nullptr || grad == nullptr || grad->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(weights) || !ggml_is_contiguous(grad) ||
                    weights->view_src != nullptr || weights->ne[2] != 1 || weights->ne[3] != 1) {
                return false;
            }
            switch (weights->type) {
                case GGML_TYPE_NVFP4:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    break;
                default:
                    return false;
            }
            return weights->ne[0] == op->ne[0] && weights->ne[1] == grad->ne[0] &&
                grad->ne[1] == op->ne[1] && grad->ne[2] == op->ne[2] &&
                grad->ne[3] == op->ne[3] && op->ne[0] > 0;
        }
        case GGML_CUSTOM_OP_KIND_PACKED_MUL_MAT_ID_BACK_SRC1: {
            const ggml_tensor * weights = op->src[0];
            const ggml_tensor * grad = op->src[1];
            const ggml_tensor * ids = op->src[2];
            if (weights == nullptr || grad == nullptr || ids == nullptr ||
                    grad->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(weights) || !ggml_is_contiguous(grad) ||
                    !ggml_is_contiguous(ids) || weights->view_src != nullptr ||
                    weights->ne[3] != 1) {
                return false;
            }
            switch (weights->type) {
                case GGML_TYPE_NVFP4:
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    break;
                default:
                    return false;
            }
            return op->ne[3] == 1 && weights->ne[0] == op->ne[0] &&
                grad->ne[0] == weights->ne[1] && grad->ne[1] == ids->ne[0] &&
                grad->ne[2] == op->ne[2] && ids->ne[1] == op->ne[2] &&
                ids->ne[0] > 0 && op->ne[1] > 0 &&
                ids->ne[0] % op->ne[1] == 0;
        }
        case GGML_CUSTOM_OP_KIND_SSM_CONV_BACK_SRC0: {
            const ggml_tensor * c = op->src[0];
            const ggml_tensor * grad = op->src[1];
            if (c == nullptr || grad == nullptr ||
                    c->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(c) || !ggml_is_contiguous(grad)) {
                return false;
            }
            const int64_t d_conv = c->ne[0];
            const int64_t n_t = grad->ne[1];
            return c->ne[2] == 1 && c->ne[3] == 1 &&
                grad->ne[0] == c->ne[1] && grad->ne[2] == op->ne[2] && grad->ne[3] == 1 &&
                op->ne[0] == d_conv - 1 + n_t && op->ne[1] == c->ne[1] && op->ne[3] == 1;
        }
        case GGML_CUSTOM_OP_KIND_SSM_CONV_BACK_SRC1: {
            const ggml_tensor * sx = op->src[0];
            const ggml_tensor * grad = op->src[1];
            if (sx == nullptr || grad == nullptr ||
                    sx->type != GGML_TYPE_F32 || grad->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(sx) || !ggml_is_contiguous(grad)) {
                return false;
            }
            const int64_t d_conv = op->ne[0];
            const int64_t n_t = grad->ne[1];
            return op->ne[2] == 1 && op->ne[3] == 1 &&
                grad->ne[0] == op->ne[1] && grad->ne[2] == sx->ne[2] && grad->ne[3] == 1 &&
                sx->ne[0] == d_conv - 1 + n_t && sx->ne[1] == op->ne[1] && sx->ne[3] == 1;
        }
        case GGML_CUSTOM_OP_KIND_SSM_SCAN_BACK: {
            const ggml_tensor * s = op->src[0];
            const ggml_tensor * x = op->src[1];
            const ggml_tensor * dt = op->src[2];
            const ggml_tensor * A = op->src[3];
            const ggml_tensor * B = op->src[4];
            const ggml_tensor * C = op->src[5];
            const ggml_tensor * ids = op->src[6];
            const ggml_tensor * grad = op->src[7];
            const ggml_tensor * tensors[] = { s, x, dt, A, B, C, grad };
            for (const ggml_tensor * tensor : tensors) {
                if (tensor == nullptr || tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(tensor)) {
                    return false;
                }
            }
            if (ids == nullptr || ids->type != GGML_TYPE_I32 ||
                    !ggml_is_contiguous(ids)) {
                return false;
            }
            const int64_t nc = s->ne[0];
            const int64_t nr = s->ne[1];
            const int64_t nh = x->ne[1];
            const int64_t nt = x->ne[2];
            const int64_t ns = x->ne[3];
            const int64_t ng = B->ne[1];
            const bool mamba2 =
                A->ne[0] == 1 && (nc == 128 || nc == 256) && nr % 16 == 0;
            const bool mamba1 =
                A->ne[0] == nc && nc == 16 && nr == 1 &&
                nh % 128 == 0 && ng == 1;
            if ((!mamba1 && !mamba2) || s->ne[2] != nh || s->ne[3] < ns ||
                    x->ne[0] != nr || dt->ne[0] != nh ||
                    dt->ne[1] != nt || dt->ne[2] != ns || dt->ne[3] != 1 ||
                    A->ne[1] != nh || A->ne[2] != 1 || A->ne[3] != 1 ||
                    B->ne[0] != nc || B->ne[2] != nt || B->ne[3] != ns ||
                    !ggml_are_same_shape(B, C) ||
                    ids->ne[0] != ns || ggml_nelements(ids) != ns) {
                return false;
            }
            const int64_t selected_state_ne = nc*nr*nh*ns;
            const int64_t expected_grad =
                ggml_nelements(x) + selected_state_ne;
            const int64_t checkpoint_interval = 32;
            const int64_t checkpoint_count =
                (nt + checkpoint_interval - 1)/checkpoint_interval;
            const int64_t expected_bundle =
                ggml_nelements(s) + ggml_nelements(x) + ggml_nelements(dt) +
                ggml_nelements(A) + ggml_nelements(B) + ggml_nelements(C) +
                (checkpoint_count + checkpoint_interval + 1)*selected_state_ne;
            return ggml_nelements(grad) == expected_grad &&
                ggml_nelements(op) == expected_bundle;
        }
        case GGML_CUSTOM_OP_KIND_GATED_DELTA_NET_BACK: {
            const ggml_tensor * q = op->src[0];
            const ggml_tensor * k = op->src[1];
            const ggml_tensor * v = op->src[2];
            const ggml_tensor * g = op->src[3];
            const ggml_tensor * beta = op->src[4];
            const ggml_tensor * state = op->src[5];
            const ggml_tensor * out = op->src[6];
            const ggml_tensor * grad = op->src[7];
            const ggml_tensor * tensors[] = { q, k, v, g, beta, state, out, grad };
            for (const ggml_tensor * tensor : tensors) {
                if (tensor == nullptr || tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(tensor)) {
                    return false;
                }
            }
            const int64_t S = v->ne[0];
            if (S != 16 && S != 32 && S != 64 && S != 128) {
                return false;
            }
            if (!ggml_are_same_shape(q, k) || q->ne[0] != S ||
                    v->ne[1] % q->ne[1] != 0 || v->ne[3] % q->ne[3] != 0 ||
                    q->ne[2] != v->ne[2] || state->ne[0] != S*S*v->ne[1] ||
                    state->ne[1] < 1 || state->ne[2] != v->ne[3] ||
                    (g->ne[0] != 1 && g->ne[0] != S) ||
                    g->ne[1] != v->ne[1] || g->ne[2] != v->ne[2] || g->ne[3] != v->ne[3] ||
                    beta->ne[0] != 1 || beta->ne[1] != v->ne[1] ||
                    beta->ne[2] != v->ne[2] || beta->ne[3] != v->ne[3] ||
                    !ggml_are_same_shape(out, grad)) {
                return false;
            }
            const int64_t expected_out =
                S*v->ne[1]*v->ne[2]*v->ne[3] +
                S*S*v->ne[1]*state->ne[1]*v->ne[3];
            const int64_t checkpoint_interval = 32;
            const int64_t checkpoint_count =
                (v->ne[2] + checkpoint_interval - 1)/checkpoint_interval;
            const int64_t checkpoint_ne =
                checkpoint_count*S*S*v->ne[1]*v->ne[3];
            const int64_t history_ne =
                (checkpoint_interval + 1)*S*S*v->ne[1]*v->ne[3];
            const int64_t expected_bundle =
                ggml_nelements(q) + ggml_nelements(k) + ggml_nelements(v) +
                ggml_nelements(g) + ggml_nelements(beta) + ggml_nelements(state) +
                ggml_nelements(v) + checkpoint_ne + history_ne;
            return ggml_nelements(out) == expected_out &&
                ggml_nelements(op) == expected_bundle;
        }
        case GGML_CUSTOM_OP_KIND_GATED_LINEAR_ATTN_BACK: {
            const ggml_tensor * k = op->src[0];
            const ggml_tensor * v = op->src[1];
            const ggml_tensor * q = op->src[2];
            const ggml_tensor * td = op->src[3];
            const ggml_tensor * state = op->src[4];
            const ggml_tensor * out = op->src[5];
            const ggml_tensor * grad = op->src[6];
            const ggml_tensor * tensors[] = {
                k, v, q, td, state, out, grad,
            };
            for (const ggml_tensor * tensor : tensors) {
                if (tensor == nullptr ||
                        tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(tensor)) {
                    return false;
                }
            }
            const int64_t S = k->ne[0];
            const int64_t H = k->ne[1];
            const int64_t T = k->ne[2];
            const int64_t B = state->ne[1];
            if ((S != 64 && S != 128) ||
                    H < 1 || T < 1 || B < 1 ||
                    T % B != 0 ||
                    !ggml_are_same_shape(k, v) ||
                    !ggml_are_same_shape(k, q) ||
                    !ggml_are_same_shape(k, td) ||
                    ggml_nelements(state) != S*S*H*B ||
                    !ggml_are_same_shape(out, grad) ||
                    ggml_nelements(out) != S*H*T + S*S*H*B) {
                return false;
            }
            const int64_t checkpoint_interval = 32;
            const int64_t sequence_tokens = T/B;
            const int64_t checkpoint_count =
                (sequence_tokens + checkpoint_interval - 1)/
                checkpoint_interval;
            const int64_t expected_bundle =
                ggml_nelements(k) + ggml_nelements(v) +
                ggml_nelements(q) + ggml_nelements(td) +
                ggml_nelements(state) +
                checkpoint_count*ggml_nelements(state);
            return ggml_nelements(op) == expected_bundle;
        }
        case GGML_CUSTOM_OP_KIND_RWKV_WKV6_BACK: {
            const ggml_tensor * k = op->src[0];
            const ggml_tensor * v = op->src[1];
            const ggml_tensor * r = op->src[2];
            const ggml_tensor * tf = op->src[3];
            const ggml_tensor * td = op->src[4];
            const ggml_tensor * state = op->src[5];
            const ggml_tensor * out = op->src[6];
            const ggml_tensor * grad = op->src[7];
            const ggml_tensor * tensors[] = {
                k, v, r, tf, td, state, out, grad,
            };
            for (const ggml_tensor * tensor : tensors) {
                if (tensor == nullptr ||
                        tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(tensor)) {
                    return false;
                }
            }
            const int64_t S = k->ne[0];
            const int64_t H = k->ne[1];
            const int64_t T = k->ne[2];
            const int64_t B = state->ne[1];
            if ((S != CUDA_WKV_BLOCK_SIZE &&
                    S != CUDA_WKV_BLOCK_SIZE*2) ||
                    H < 1 || T < 1 || B < 1 ||
                    T % B != 0 ||
                    !ggml_are_same_shape(k, v) ||
                    !ggml_are_same_shape(k, r) ||
                    !ggml_are_same_shape(k, td) ||
                    ggml_nelements(tf) != S*H ||
                    ggml_nelements(state) != S*S*H*B ||
                    !ggml_are_same_shape(out, grad) ||
                    ggml_nelements(out) !=
                        S*H*T + S*S*H*B) {
                return false;
            }
            const int64_t checkpoint_interval = 32;
            const int64_t sequence_tokens = T/B;
            const int64_t checkpoint_count =
                (sequence_tokens + checkpoint_interval - 1)/
                checkpoint_interval;
            const int64_t expected_bundle =
                ggml_nelements(k) + ggml_nelements(v) +
                ggml_nelements(r) + ggml_nelements(tf) +
                ggml_nelements(td) + ggml_nelements(state) +
                checkpoint_count*ggml_nelements(state);
            return ggml_nelements(op) == expected_bundle;
        }
        case GGML_CUSTOM_OP_KIND_RWKV_WKV7_BACK: {
            const ggml_tensor * r = op->src[0];
            const ggml_tensor * w = op->src[1];
            const ggml_tensor * k = op->src[2];
            const ggml_tensor * v = op->src[3];
            const ggml_tensor * a = op->src[4];
            const ggml_tensor * b = op->src[5];
            const ggml_tensor * state = op->src[6];
            const ggml_tensor * out = op->src[7];
            const ggml_tensor * grad = op->src[8];
            const ggml_tensor * tensors[] = {
                r, w, k, v, a, b, state, out, grad,
            };
            for (const ggml_tensor * tensor : tensors) {
                if (tensor == nullptr ||
                        tensor->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(tensor)) {
                    return false;
                }
            }
            const int64_t S = r->ne[0];
            const int64_t H = r->ne[1];
            const int64_t T = r->ne[2];
            const int64_t B = state->ne[1];
            if ((S != CUDA_WKV_BLOCK_SIZE &&
                    S != CUDA_WKV_BLOCK_SIZE*2) ||
                    H < 1 || T < 1 || B < 1 ||
                    T % B != 0 ||
                    !ggml_are_same_shape(r, w) ||
                    !ggml_are_same_shape(r, k) ||
                    !ggml_are_same_shape(r, v) ||
                    !ggml_are_same_shape(r, a) ||
                    !ggml_are_same_shape(r, b) ||
                    ggml_nelements(state) != S*S*H*B ||
                    !ggml_are_same_shape(out, grad) ||
                    ggml_nelements(out) !=
                        S*H*T + S*S*H*B) {
                return false;
            }
            const int64_t checkpoint_interval = 32;
            const int64_t sequence_tokens = T/B;
            const int64_t checkpoint_count =
                (sequence_tokens + checkpoint_interval - 1)/
                checkpoint_interval;
            const int64_t expected_bundle =
                ggml_nelements(r) + ggml_nelements(w) +
                ggml_nelements(k) + ggml_nelements(v) +
                ggml_nelements(a) + ggml_nelements(b) +
                ggml_nelements(state) +
                checkpoint_count*ggml_nelements(state);
            return ggml_nelements(op) == expected_bundle;
        }
        case GGML_CUSTOM_OP_KIND_EXTERNAL_CUDA: {
            struct ggml_external_cuda_op_params params;
            memcpy(&params, op->op_params, sizeof(params));
            return params.compute != nullptr && ggml_nelements(op) > 0;
        }
        default:
            return false;
    }
}

static void ggml_cuda_train_custom(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_train_custom_supported(dst));
    cudaStream_t stream = ctx.stream();
    const int threads = 256;
    const int64_t total = ggml_nelements(dst);
    const int blocks = int(std::min<int64_t>((total + threads - 1)/threads, 65535));
    switch (ggml_custom_op_kind(dst)) {
        case GGML_CUSTOM_OP_KIND_MUL_MAT_ID_BACK_SRC0: {
            const ggml_tensor * grad = dst->src[0];
            const ggml_tensor * input = dst->src[1];
            const ggml_tensor * ids = dst->src[2];
            k_mul_mat_id_back_src0<<<blocks, threads, 0, stream>>>(
                (const float *) grad->data, (const float *) input->data, (const int32_t *) ids->data,
                (float *) dst->data, total, dst->ne[0], dst->ne[1], ids->ne[0], ids->ne[1], input->ne[1]);
            break;
        }
        case GGML_CUSTOM_OP_KIND_MUL_MAT_ID_BACK_SRC1: {
            const ggml_tensor * experts = dst->src[0];
            const ggml_tensor * grad = dst->src[1];
            const ggml_tensor * ids = dst->src[2];
            k_mul_mat_id_back_src1<<<blocks, threads, 0, stream>>>(
                (const float *) experts->data, (const float *) grad->data, (const int32_t *) ids->data,
                (float *) dst->data, total, dst->ne[0], dst->ne[1], dst->ne[2], experts->ne[1], ids->ne[0], experts->ne[2]);
            break;
        }
        case GGML_CUSTOM_OP_KIND_GET_ROWS_BACK_BATCHED: {
            const ggml_tensor * grad = dst->src[0];
            const ggml_tensor * ids = dst->src[1];
            k_get_rows_back_batched<<<blocks, threads, 0, stream>>>(
                (const float *) grad->data, (const int32_t *) ids->data, (float *) dst->data,
                total, dst->ne[0], dst->ne[1], dst->ne[2], ids->ne[0]);
            break;
        }
        case GGML_CUSTOM_OP_KIND_PACKED_MUL_MAT_BACK_SRC1: {
            const ggml_tensor * weights = dst->src[0];
            const ggml_tensor * grad = dst->src[1];
            bool nvfp4_blackwell = false;
            const float * weight_scale = nullptr;
            int64_t weight_scale_count = 0;
            if (weights->type == GGML_TYPE_NVFP4 && !nvfp4_blackwell &&
                    weights->src[0] != nullptr && weights->src[0]->type == GGML_TYPE_F32 &&
                    weights->src[0]->buffer != nullptr &&
                    ggml_backend_buffer_is_cuda(weights->src[0]->buffer)) {
                weight_scale = (const float *) weights->src[0]->data;
                weight_scale_count = ggml_nelements(weights->src[0]);
            }
            const dim3 packed_threads(16, 16, 1);
            const dim3 packed_blocks(
                (unsigned int) ((weights->ne[0] + 15)/16),
                (unsigned int) ((ggml_nrows(dst) + 15)/16),
                1);
            k_packed_mul_mat_back_src1<<<packed_blocks, packed_threads, 0, stream>>>(
                weights->data,
                (const float *) grad->data,
                (float *) dst->data,
                weights->type,
                nvfp4_blackwell,
                weights->ne[0],
                weights->ne[1],
                ggml_nrows(dst),
                weight_scale,
                weight_scale_count);
            break;
        }
        case GGML_CUSTOM_OP_KIND_PACKED_MUL_MAT_ID_BACK_SRC1: {
            const ggml_tensor * weights = dst->src[0];
            const ggml_tensor * grad = dst->src[1];
            const ggml_tensor * ids = dst->src[2];
            bool nvfp4_blackwell = false;
            const float * weight_scale = nullptr;
            int64_t weight_scale_count = 0;
            if (weights->type == GGML_TYPE_NVFP4 && !nvfp4_blackwell &&
                    weights->src[0] != nullptr && weights->src[0]->type == GGML_TYPE_F32 &&
                    weights->src[0]->buffer != nullptr &&
                    ggml_backend_buffer_is_cuda(weights->src[0]->buffer)) {
                weight_scale = (const float *) weights->src[0]->data;
                weight_scale_count = ggml_nelements(weights->src[0]);
            }
            const int subgroup_width =
                weights->ne[1] <= 8 ? 8 :
                weights->ne[1] <= 16 ? 16 : 32;
            const int subgroups_per_block = threads/subgroup_width;
            const int64_t required_blocks =
                (total + subgroups_per_block - 1)/subgroups_per_block;
            const int target_blocks =
                std::max(1, 4*ggml_cuda_info().devices[ctx.device].nsm);
            const int packed_blocks = static_cast<int>(
                std::min<int64_t>(required_blocks, target_blocks));
#define GGML_LAUNCH_PACKED_MOE_DGRAD(width)                                      \
            k_packed_mul_mat_id_back_src1<width><<<packed_blocks, threads, 0, stream>>>( \
                weights->data,                                                   \
                (const float *) grad->data,                                      \
                (const int32_t *) ids->data,                                     \
                (float *) dst->data,                                             \
                weights->type,                                                   \
                nvfp4_blackwell,                                                 \
                total,                                                           \
                dst->ne[0],                                                      \
                dst->ne[1],                                                      \
                weights->ne[1],                                                  \
                ids->ne[0],                                                      \
                weights->ne[2],                                                  \
                weight_scale,                                                    \
                weight_scale_count)
            if (subgroup_width == 8) {
                GGML_LAUNCH_PACKED_MOE_DGRAD(8);
            } else if (subgroup_width == 16) {
                GGML_LAUNCH_PACKED_MOE_DGRAD(16);
            } else {
                GGML_LAUNCH_PACKED_MOE_DGRAD(32);
            }
#undef GGML_LAUNCH_PACKED_MOE_DGRAD
            break;
        }
        case GGML_CUSTOM_OP_KIND_SSM_CONV_BACK_SRC0: {
            const ggml_tensor * c = dst->src[0];
            const ggml_tensor * grad = dst->src[1];
            const int train_blocks = std::max(1, std::min(
                blocks,
                4*ggml_cuda_info().devices[ctx.device].nsm));
            k_ssm_conv_back_src0<<<train_blocks, threads, 0, stream>>>(
                (const float *) c->data,
                (const float *) grad->data,
                (float *) dst->data,
                total,
                c->ne[0],
                c->ne[1],
                grad->ne[1]);
            break;
        }
        case GGML_CUSTOM_OP_KIND_SSM_CONV_BACK_SRC1: {
            const ggml_tensor * sx = dst->src[0];
            const ggml_tensor * grad = dst->src[1];
            const int train_blocks = std::max(1, std::min(
                blocks,
                4*ggml_cuda_info().devices[ctx.device].nsm));
            k_ssm_conv_back_src1<<<train_blocks, threads, 0, stream>>>(
                (const float *) sx->data,
                (const float *) grad->data,
                (float *) dst->data,
                total,
                dst->ne[0],
                dst->ne[1],
                grad->ne[1],
                grad->ne[2]);
            break;
        }
        case GGML_CUSTOM_OP_KIND_GATED_DELTA_NET_BACK:
            ggml_cuda_op_gated_delta_net_back(ctx, dst);
            break;
        case GGML_CUSTOM_OP_KIND_GATED_LINEAR_ATTN_BACK:
            ggml_cuda_op_gated_linear_attn_back(ctx, dst);
            break;
        case GGML_CUSTOM_OP_KIND_RWKV_WKV6_BACK:
            ggml_cuda_op_rwkv_wkv6_back(ctx, dst);
            break;
        case GGML_CUSTOM_OP_KIND_RWKV_WKV7_BACK:
            ggml_cuda_op_rwkv_wkv7_back(ctx, dst);
            break;
        case GGML_CUSTOM_OP_KIND_SSM_SCAN_BACK:
            ggml_cuda_op_ssm_scan_back(ctx, dst);
            break;
        case GGML_CUSTOM_OP_KIND_EXTERNAL_CUDA: {
            struct ggml_external_cuda_op_params params;
            memcpy(&params, dst->op_params, sizeof(params));
            params.compute(dst, static_cast<void *>(stream), params.custom.userdata);
        } break;
        default:
            GGML_ABORT("unsupported trainer custom op kind");
    }
}
