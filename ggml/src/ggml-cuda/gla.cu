#include "common.cuh"
#include "gla.cuh"

template<int HEAD_SIZE>
static __global__ void gated_linear_attn_f32(const int B, const int T, const int C, const int H, const float scale,
     const float * k, const float * v, const float * r, const float * td, const float * s, float * dst) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    const int head_size = HEAD_SIZE;
    const int batch_i = bid / H;
    const int head_i = bid % H;
    const int state_size = C * head_size;
    const int n_seq_tokens = T / B;

    float state[head_size];
    __shared__ float _k[head_size], _r[head_size], _td[head_size];

    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        state[i] = s[batch_i * state_size + head_i * head_size * head_size + i * head_size + tid];
    }

    for (int t = batch_i * n_seq_tokens * C + head_i * head_size + tid; t < (batch_i + 1) * n_seq_tokens * C + head_i * head_size + tid; t += C) {
        __syncthreads();
        _k[tid] = k[t];
        _r[tid] = r[t];
        _td[tid] = td[t];
        __syncthreads();

        const float _v = v[t];
        float y = 0;
        for (int j = 0; j < head_size; j += 4) {
            const float4 & k = (float4 &)(_k[j]);
            const float4 & r = (float4 &)(_r[j]);
            const float4 & td = (float4 &)(_td[j]);
            float4 & s = (float4 &)(state[j]);
            float4 kv;

            kv.x = k.x * _v;
            kv.y = k.y * _v;
            kv.z = k.z * _v;
            kv.w = k.w * _v;

            s.x = s.x * td.x + kv.x;
            s.y = s.y * td.y + kv.y;
            s.z = s.z * td.z + kv.z;
            s.w = s.w * td.w + kv.w;

            y += r.x * s.x;
            y += r.y * s.y;
            y += r.z * s.z;
            y += r.w * s.w;
        }
        dst[t] = y * scale;
    }

    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        dst[T * C + batch_i * state_size + head_i * head_size * head_size + i * head_size + tid] = state[i];
    }
}

void ggml_cuda_op_gated_linear_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const float * k_d  = (const float *)dst->src[0]->data;
    const float * v_d  = (const float *)dst->src[1]->data;
    const float * r_d  = (const float *)dst->src[2]->data;
    const float * td_d = (const float *)dst->src[3]->data;
    const float * s_d  = (const float *)dst->src[4]->data;

    const int64_t B = dst->src[4]->ne[1];
    const int64_t T = dst->src[0]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t H = dst->src[0]->ne[1];

    float scale;
    memcpy(&scale, (float*)dst->op_params, sizeof(float));

    float * dst_d = (float *)dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(dst->src[4]->type == GGML_TYPE_F32);
    GGML_ASSERT(C % H == 0);
    GGML_ASSERT(C / H == 64 || C / H == 128);


    if (C / H == 64) {
        gated_linear_attn_f32<64><<<B * H, C / H, 0, stream>>>(B, T, C, H, scale, k_d, v_d, r_d, td_d, s_d, dst_d);
    } else {
        gated_linear_attn_f32<128><<<B * H, C / H, 0, stream>>>(B, T, C, H, scale, k_d, v_d, r_d, td_d, s_d, dst_d);
    }
}

static constexpr int gated_linear_attn_back_checkpoint_interval = 32;

template<int HEAD_SIZE>
static __global__ void gated_linear_attn_back_tape_f32(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ td,
        const float * __restrict__ state,
        float       * __restrict__ checkpoints,
        int64_t B,
        int64_t T,
        int64_t H) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.z*blockDim.y + threadIdx.y;
    if (col >= HEAD_SIZE) {
        return;
    }

    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < HEAD_SIZE ?
        ggml_cuda_get_physical_warp_size() : HEAD_SIZE;
    constexpr int rows_per_lane =
        (HEAD_SIZE + warp_size - 1)/warp_size;
    const int64_t C = HEAD_SIZE*H;
    const int64_t sequence_tokens = T/B;
    const int64_t matrix_n = HEAD_SIZE*HEAD_SIZE;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_head =
        (seq*H + head)*matrix_n + col;

    float state_value[rows_per_lane];
#pragma unroll
    for (int row_index = 0;
            row_index < rows_per_lane;
            ++row_index) {
        const int row = row_index*warp_size + lane;
        state_value[row_index] =
            state[state_head + row*HEAD_SIZE];
    }

    for (int64_t local_t = 0;
            local_t < sequence_tokens;
            ++local_t) {
        if (local_t % gated_linear_attn_back_checkpoint_interval == 0) {
            const int64_t checkpoint =
                local_t/gated_linear_attn_back_checkpoint_interval;
            float * checkpoint_state =
                checkpoints +
                checkpoint*state_tensor_n*B +
                state_head;
#pragma unroll
            for (int row_index = 0;
                    row_index < rows_per_lane;
                    ++row_index) {
                const int row = row_index*warp_size + lane;
                checkpoint_state[row*HEAD_SIZE] =
                    state_value[row_index];
            }
        }
        const int64_t token = seq*sequence_tokens + local_t;
        const int64_t base = token*C + head*HEAD_SIZE;
        const float v_value = v[base + col];
#pragma unroll
        for (int row_index = 0;
                row_index < rows_per_lane;
                ++row_index) {
            const int row = row_index*warp_size + lane;
            state_value[row_index] =
                state_value[row_index]*td[base + row] +
                k[base + row]*v_value;
        }
    }
}

template<int HEAD_SIZE>
static __global__ void gated_linear_attn_back_f32(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ q,
        const float * __restrict__ td,
        const float * __restrict__ out,
        const float * __restrict__ grad,
        float       * __restrict__ bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_v,
        int64_t off_q,
        int64_t off_td,
        int64_t off_state,
        int64_t off_checkpoints,
        float scale) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.z*blockDim.y + threadIdx.y;
    if (col >= HEAD_SIZE) {
        return;
    }

    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < HEAD_SIZE ?
        ggml_cuda_get_physical_warp_size() : HEAD_SIZE;
    constexpr int rows_per_lane =
        (HEAD_SIZE + warp_size - 1)/warp_size;
    const int64_t C = HEAD_SIZE*H;
    const int64_t sequence_tokens = T/B;
    const int64_t matrix_n = HEAD_SIZE*HEAD_SIZE;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_head =
        (seq*H + head)*matrix_n + col;
    const int64_t state_output_base = C*T;

    float state_value[rows_per_lane];
    float state_grad[rows_per_lane];
#pragma unroll
    for (int row_index = 0;
            row_index < rows_per_lane;
            ++row_index) {
        const int row = row_index*warp_size + lane;
        const int64_t state_index =
            state_head + row*HEAD_SIZE;
        state_value[row_index] =
            out[state_output_base + state_index];
        state_grad[row_index] =
            grad[state_output_base + state_index];
    }

    for (int64_t local_t = sequence_tokens - 1;
            local_t >= 0;
            --local_t) {
        const int64_t token = seq*sequence_tokens + local_t;
        const int64_t base = token*C + head*HEAD_SIZE;
        const float output_grad = grad[base + col];
        const float v_value = v[base + col];
#pragma unroll
        for (int row_index = 0;
                row_index < rows_per_lane;
                ++row_index) {
            const int row = row_index*warp_size + lane;
            atomicAdd(
                bundle + off_q + base + row,
                output_grad*scale*state_value[row_index]);
            state_grad[row_index] +=
                output_grad*scale*q[base + row];
        }

        float dv_partial = 0.0f;
#pragma unroll
        for (int row_index = 0;
                row_index < rows_per_lane;
                ++row_index) {
            const int row = row_index*warp_size + lane;
            const float k_value = k[base + row];
            const float td_value = td[base + row];
            const float previous =
                (state_value[row_index] - k_value*v_value)/
                td_value;
            atomicAdd(
                bundle + base + row,
                state_grad[row_index]*v_value);
            dv_partial += state_grad[row_index]*k_value;
            atomicAdd(
                bundle + off_td + base + row,
                state_grad[row_index]*previous);
            state_grad[row_index] *= td_value;
            state_value[row_index] = previous;
        }
        const float dv_value =
            warp_reduce_sum<warp_size>(dv_partial);
        if (lane == 0) {
            bundle[off_v + base + col] = dv_value;
        }

        if (local_t % gated_linear_attn_back_checkpoint_interval == 0) {
            const int64_t checkpoint =
                local_t/gated_linear_attn_back_checkpoint_interval;
            const float * checkpoint_state =
                bundle + off_checkpoints +
                checkpoint*state_tensor_n*B +
                state_head;
#pragma unroll
            for (int row_index = 0;
                    row_index < rows_per_lane;
                    ++row_index) {
                const int row = row_index*warp_size + lane;
                state_value[row_index] =
                    checkpoint_state[row*HEAD_SIZE];
            }
        }
    }

#pragma unroll
    for (int row_index = 0;
            row_index < rows_per_lane;
            ++row_index) {
        const int row = row_index*warp_size + lane;
        bundle[
            off_state +
            state_head +
            row*HEAD_SIZE] = state_grad[row_index];
    }
}

template<int HEAD_SIZE>
static void launch_gated_linear_attn_back(
        const float * k,
        const float * v,
        const float * q,
        const float * td,
        const float * state,
        const float * out,
        const float * grad,
        float * bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_v,
        int64_t off_q,
        int64_t off_td,
        int64_t off_state,
        int64_t off_checkpoints,
        float scale,
        cudaStream_t stream) {
    const int warp_size =
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int subgroups = 4;
    const dim3 grid(
        H, B, (HEAD_SIZE + subgroups - 1)/subgroups);
    const dim3 block(
        warp_size < HEAD_SIZE ? warp_size : HEAD_SIZE,
        subgroups,
        1);
    gated_linear_attn_back_tape_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            k, v, td, state, bundle + off_checkpoints,
            B, T, H);
    gated_linear_attn_back_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            k, v, q, td, out, grad, bundle,
            B, T, H, off_v, off_q, off_td,
            off_state, off_checkpoints, scale);
}

void ggml_cuda_op_gated_linear_attn_back(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const ggml_tensor * q = dst->src[2];
    const ggml_tensor * td = dst->src[3];
    const ggml_tensor * state = dst->src[4];
    const ggml_tensor * out = dst->src[5];
    const ggml_tensor * grad = dst->src[6];
    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t T = k->ne[2];
    const int64_t B = state->ne[1];
    const int64_t off_v = ggml_nelements(k);
    const int64_t off_q = off_v + ggml_nelements(v);
    const int64_t off_td = off_q + ggml_nelements(q);
    const int64_t off_state = off_td + ggml_nelements(td);
    const int64_t off_checkpoints =
        off_state + ggml_nelements(state);
    float scale = 0.0f;
    memcpy(&scale, out->op_params, sizeof(scale));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(
        ggml_is_contiguous(k) &&
        ggml_is_contiguous(v) &&
        ggml_is_contiguous(q) &&
        ggml_is_contiguous(td) &&
        ggml_is_contiguous(state) &&
        ggml_is_contiguous(out) &&
        ggml_is_contiguous(grad) &&
        ggml_is_contiguous(dst));
    GGML_ASSERT(T % B == 0);
    CUDA_CHECK(
        cudaMemsetAsync(
            dst->data, 0, ggml_nbytes(dst), stream));
    if (S == 64) {
        launch_gated_linear_attn_back<64>(
            (const float *) k->data,
            (const float *) v->data,
            (const float *) q->data,
            (const float *) td->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_v, off_q, off_td,
            off_state, off_checkpoints, scale, stream);
    } else if (S == 128) {
        launch_gated_linear_attn_back<128>(
            (const float *) k->data,
            (const float *) v->data,
            (const float *) q->data,
            (const float *) td->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_v, off_q, off_td,
            off_state, off_checkpoints, scale, stream);
    } else {
        GGML_ABORT(
            "unsupported gated linear attention head width: %lld",
            (long long) S);
    }
}
