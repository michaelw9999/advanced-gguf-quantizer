#include "common.cuh"
#include "wkv.cuh"

template <int block_size>
static __global__ void rwkv_wkv_f32(const int B, const int T, const int C, const int H, const float * k, const float * v, const float * r, const float * tf, const float * td, const float * s, float * dst) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    const int head_size = block_size;
    const int batch_i = bid / H;
    const int head_i = bid % H;
    const int state_size = C * head_size;
    const int n_seq_tokens = T / B;

    float state[head_size];
    __shared__ float _k[head_size], _r[head_size], _tf[head_size], _td[head_size];

    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        state[i] = s[batch_i * state_size + head_i * head_size * head_size + i * head_size + tid];
    }

    __syncthreads();
    _tf[tid] = tf[head_i * head_size + tid];
    __syncthreads();

    for (int t = batch_i * n_seq_tokens * C + head_i * head_size + tid; t < (batch_i + 1) * n_seq_tokens * C + head_i * head_size + tid; t += C) {
        __syncthreads();
        _k[tid] = k[t];
        _r[tid] = r[t];
        _td[tid] = td[t];
        __syncthreads();

        const float _v = v[t];
        float y = 0;
        for (int j = 0; j < head_size; j += 4) {
            const float4& k = (float4&)(_k[j]);
            const float4& r = (float4&)(_r[j]);
            const float4& tf = (float4&)(_tf[j]);
            const float4& td = (float4&)(_td[j]);
            float4& s = (float4&)(state[j]);
            float4 kv;

            kv.x = k.x * _v;
            kv.y = k.y * _v;
            kv.z = k.z * _v;
            kv.w = k.w * _v;

            y += r.x * (tf.x * kv.x + s.x);
            y += r.y * (tf.y * kv.y + s.y);
            y += r.z * (tf.z * kv.z + s.z);
            y += r.w * (tf.w * kv.w + s.w);

            s.x = s.x * td.x + kv.x;
            s.y = s.y * td.y + kv.y;
            s.z = s.z * td.z + kv.z;
            s.w = s.w * td.w + kv.w;
        }
        dst[t] = y;
    }

    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        dst[T * C + batch_i * state_size + head_i * head_size * head_size + i * head_size + tid] = state[i];
    }
}

template <int block_size>
static __global__ void rwkv_wkv7_f32(const int B, const int T, const int C, const int H, const float * r, const float * w, const float * k, const float * v, const float * a, const float * b, const float * s, float * dst) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    const int head_size = block_size;
    const int batch_i = bid / H;
    const int head_i = bid % H;
    const int state_size = C * head_size;
    const int n_seq_tokens = T / B;

    float state[head_size];
    __shared__ float _r[head_size], _w[head_size], _k[head_size], _a[head_size], _b[head_size];

#ifndef GGML_USE_MUSA
    #pragma unroll
#endif
    for (int i = 0; i < head_size; i++) {
        state[i] = s[batch_i * state_size + head_i * head_size * head_size + tid * head_size + i];
    }

    for (int t = batch_i * n_seq_tokens * C + head_i * head_size + tid; t < (batch_i + 1) * n_seq_tokens * C + head_i * head_size + tid; t += C) {
        __syncthreads();
        _r[tid] = r[t];
        _w[tid] = w[t];
        _k[tid] = k[t];
        _a[tid] = a[t];
        _b[tid] = b[t];
        __syncthreads();

        float sa = 0;
        #pragma unroll
        for (int j = 0; j < head_size; j += 4)
        {
            const float4& a = (float4&)(_a[j]);
            const float4& s = (float4&)(state[j]);
            sa += a.x * s.x;
            sa += a.y * s.y;
            sa += a.z * s.z;
            sa += a.w * s.w;
        }

        const float _v = v[t];
        float y = 0;
        for (int j = 0; j < head_size; j += 4) {
            const float4& r = (float4&)(_r[j]);
            const float4& w = (float4&)(_w[j]);
            const float4& k = (float4&)(_k[j]);
            const float4& b = (float4&)(_b[j]);
            float4& s = (float4&)(state[j]);
            float4 kv;

            kv.x = k.x * _v;
            kv.y = k.y * _v;
            kv.z = k.z * _v;
            kv.w = k.w * _v;

            s.x = s.x * w.x + kv.x + sa * b.x;
            s.y = s.y * w.y + kv.y + sa * b.y;
            s.z = s.z * w.z + kv.z + sa * b.z;
            s.w = s.w * w.w + kv.w + sa * b.w;

            y += s.x * r.x;
            y += s.y * r.y;
            y += s.z * r.z;
            y += s.w * r.w;
        }
        dst[t] = y;
    }

    #pragma unroll
    for (int i = 0; i < head_size; i++) {
        dst[T * C + batch_i * state_size + head_i * head_size * head_size + tid * head_size + i] = state[i];
    }
}

static constexpr int rwkv_wkv_back_checkpoint_interval = 32;

template<int HEAD_SIZE>
static __global__ void rwkv_wkv6_back_tape_f32(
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
        if (local_t % rwkv_wkv_back_checkpoint_interval == 0) {
            const int64_t checkpoint =
                local_t/rwkv_wkv_back_checkpoint_interval;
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
        const int64_t token =
            seq*sequence_tokens + local_t;
        const int64_t base =
            token*C + head*HEAD_SIZE;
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
static __global__ void rwkv_wkv6_back_f32(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ r,
        const float * __restrict__ tf,
        const float * __restrict__ td,
        const float * __restrict__,
        const float * __restrict__ grad,
        float       * __restrict__ bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_v,
        int64_t off_r,
        int64_t off_tf,
        int64_t off_td,
        int64_t off_state,
        int64_t off_checkpoints) {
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
    float state_grad[rows_per_lane];
#pragma unroll
    for (int row_index = 0;
            row_index < rows_per_lane;
            ++row_index) {
        const int row = row_index*warp_size + lane;
        const int64_t state_index =
            state_head + row*HEAD_SIZE;
        state_grad[row_index] =
            grad[state_output_base + state_index];
    }

    float history[
        (rwkv_wkv_back_checkpoint_interval + 1)*
        rows_per_lane];
    for (int64_t chunk_end = sequence_tokens;
            chunk_end > 0;) {
        const int64_t chunk_start =
            ((chunk_end - 1)/
                rwkv_wkv_back_checkpoint_interval)*
            rwkv_wkv_back_checkpoint_interval;
        const int64_t chunk_size =
            chunk_end - chunk_start;
        const int64_t checkpoint =
            chunk_start/rwkv_wkv_back_checkpoint_interval;
        const float * checkpoint_state =
            bundle + off_checkpoints +
            checkpoint*state_tensor_n*B +
            state_head;
#pragma unroll
        for (int row_index = 0;
                row_index < rows_per_lane;
                ++row_index) {
            const int row = row_index*warp_size + lane;
            history[row_index] =
                checkpoint_state[row*HEAD_SIZE];
        }
        for (int64_t step = 0;
                step < chunk_size;
                ++step) {
            const int64_t local_t = chunk_start + step;
            const int64_t token =
                seq*sequence_tokens + local_t;
            const int64_t base =
                token*C + head*HEAD_SIZE;
            const float v_value = v[base + col];
#pragma unroll
            for (int row_index = 0;
                    row_index < rows_per_lane;
                    ++row_index) {
                const int row = row_index*warp_size + lane;
                history[
                    (step + 1)*rows_per_lane +
                    row_index] =
                    history[
                        step*rows_per_lane +
                        row_index]*
                        td[base + row] +
                    k[base + row]*v_value;
            }
        }
        for (int64_t step = chunk_size - 1;
                step >= 0;
                --step) {
            const int64_t local_t = chunk_start + step;
            const int64_t token =
                seq*sequence_tokens + local_t;
            const int64_t base =
                token*C + head*HEAD_SIZE;
            const int64_t head_base = head*HEAD_SIZE;
            const float output_grad = grad[base + col];
            const float v_value = v[base + col];
            float dv_partial = 0.0f;
#pragma unroll
            for (int row_index = 0;
                    row_index < rows_per_lane;
                    ++row_index) {
                const int row = row_index*warp_size + lane;
                const float previous =
                    history[
                        step*rows_per_lane +
                        row_index];
                const float k_value = k[base + row];
                const float td_value = td[base + row];
                const float r_value = r[base + row];
                const float tf_value = tf[head_base + row];
                atomicAdd(
                    bundle + off_r + base + row,
                    output_grad*
                        (tf_value*k_value*v_value + previous));
                atomicAdd(
                    bundle + off_tf + head_base + row,
                    output_grad*r_value*k_value*v_value);
                atomicAdd(
                    bundle + base + row,
                    state_grad[row_index]*v_value +
                    output_grad*r_value*tf_value*v_value);
                dv_partial +=
                    state_grad[row_index]*k_value +
                    output_grad*r_value*tf_value*k_value;
                atomicAdd(
                    bundle + off_td + base + row,
                    state_grad[row_index]*previous);
                state_grad[row_index] =
                    state_grad[row_index]*td_value +
                    output_grad*r_value;
            }
            const float dv_value =
                warp_reduce_sum<warp_size>(dv_partial);
            if (lane == 0) {
                bundle[off_v + base + col] = dv_value;
            }
        }
        chunk_end = chunk_start;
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
static void launch_rwkv_wkv6_back(
        const float * k,
        const float * v,
        const float * r,
        const float * tf,
        const float * td,
        const float * state,
        const float * out,
        const float * grad,
        float * bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_v,
        int64_t off_r,
        int64_t off_tf,
        int64_t off_td,
        int64_t off_state,
        int64_t off_checkpoints,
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
    rwkv_wkv6_back_tape_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            k, v, td, state, bundle + off_checkpoints,
            B, T, H);
    rwkv_wkv6_back_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            k, v, r, tf, td, out, grad, bundle,
            B, T, H, off_v, off_r, off_tf, off_td,
            off_state, off_checkpoints);
}

void ggml_cuda_op_rwkv_wkv6_back(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[0];
    const ggml_tensor * v = dst->src[1];
    const ggml_tensor * r = dst->src[2];
    const ggml_tensor * tf = dst->src[3];
    const ggml_tensor * td = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * out = dst->src[6];
    const ggml_tensor * grad = dst->src[7];
    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t T = k->ne[2];
    const int64_t B = state->ne[1];
    const int64_t off_v = ggml_nelements(k);
    const int64_t off_r = off_v + ggml_nelements(v);
    const int64_t off_tf = off_r + ggml_nelements(r);
    const int64_t off_td = off_tf + ggml_nelements(tf);
    const int64_t off_state = off_td + ggml_nelements(td);
    const int64_t off_checkpoints =
        off_state + ggml_nelements(state);
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(
        cudaMemsetAsync(
            dst->data, 0, ggml_nbytes(dst), stream));
    if (S == CUDA_WKV_BLOCK_SIZE) {
        launch_rwkv_wkv6_back<CUDA_WKV_BLOCK_SIZE>(
            (const float *) k->data,
            (const float *) v->data,
            (const float *) r->data,
            (const float *) tf->data,
            (const float *) td->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_v, off_r, off_tf, off_td,
            off_state, off_checkpoints, stream);
    } else if (S == CUDA_WKV_BLOCK_SIZE*2) {
        launch_rwkv_wkv6_back<CUDA_WKV_BLOCK_SIZE*2>(
            (const float *) k->data,
            (const float *) v->data,
            (const float *) r->data,
            (const float *) tf->data,
            (const float *) td->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_v, off_r, off_tf, off_td,
            off_state, off_checkpoints, stream);
    } else {
        GGML_ABORT(
            "unsupported RWKV6 head width: %lld",
            (long long) S);
    }
}

template<int HEAD_SIZE>
static __global__ void rwkv_wkv7_back_tape_f32(
        const float * __restrict__ w,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ state,
        float       * __restrict__ checkpoints,
        int64_t B,
        int64_t T,
        int64_t H) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = blockIdx.z*blockDim.y + threadIdx.y;
    if (row >= HEAD_SIZE) {
        return;
    }
    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < HEAD_SIZE ?
        ggml_cuda_get_physical_warp_size() : HEAD_SIZE;
    constexpr int cols_per_lane =
        (HEAD_SIZE + warp_size - 1)/warp_size;
    const int64_t C = HEAD_SIZE*H;
    const int64_t sequence_tokens = T/B;
    const int64_t matrix_n = HEAD_SIZE*HEAD_SIZE;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_row =
        (seq*H + head)*matrix_n + row*HEAD_SIZE;

    float state_value[cols_per_lane];
#pragma unroll
    for (int col_index = 0;
            col_index < cols_per_lane;
            ++col_index) {
        const int col = col_index*warp_size + lane;
        state_value[col_index] =
            state[state_row + col];
    }
    for (int64_t local_t = 0;
            local_t < sequence_tokens;
            ++local_t) {
        if (local_t % rwkv_wkv_back_checkpoint_interval == 0) {
            const int64_t checkpoint =
                local_t/rwkv_wkv_back_checkpoint_interval;
            float * checkpoint_state =
                checkpoints +
                checkpoint*state_tensor_n*B +
                state_row;
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                checkpoint_state[col] =
                    state_value[col_index];
            }
        }
        const int64_t token =
            seq*sequence_tokens + local_t;
        const int64_t base =
            token*C + head*HEAD_SIZE;
        float state_dot_a_partial = 0.0f;
#pragma unroll
        for (int col_index = 0;
                col_index < cols_per_lane;
                ++col_index) {
            const int col = col_index*warp_size + lane;
            state_dot_a_partial +=
                a[base + col]*state_value[col_index];
        }
        const float state_dot_a =
            warp_reduce_sum<warp_size>(
                state_dot_a_partial);
        const float v_value = v[base + row];
#pragma unroll
        for (int col_index = 0;
                col_index < cols_per_lane;
                ++col_index) {
            const int col = col_index*warp_size + lane;
            state_value[col_index] =
                state_value[col_index]*w[base + col] +
                k[base + col]*v_value +
                state_dot_a*b[base + col];
        }
    }
}

template<int HEAD_SIZE>
static __global__ void rwkv_wkv7_back_f32(
        const float * __restrict__ r,
        const float * __restrict__ w,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__,
        const float * __restrict__ grad,
        float       * __restrict__ bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_w,
        int64_t off_k,
        int64_t off_v,
        int64_t off_a,
        int64_t off_b,
        int64_t off_state,
        int64_t off_checkpoints) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int row = blockIdx.z*blockDim.y + threadIdx.y;
    if (row >= HEAD_SIZE) {
        return;
    }
    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < HEAD_SIZE ?
        ggml_cuda_get_physical_warp_size() : HEAD_SIZE;
    constexpr int cols_per_lane =
        (HEAD_SIZE + warp_size - 1)/warp_size;
    const int64_t C = HEAD_SIZE*H;
    const int64_t sequence_tokens = T/B;
    const int64_t matrix_n = HEAD_SIZE*HEAD_SIZE;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_row =
        (seq*H + head)*matrix_n + row*HEAD_SIZE;
    const int64_t state_output_base = C*T;

    float state_grad[cols_per_lane];
#pragma unroll
    for (int col_index = 0;
            col_index < cols_per_lane;
            ++col_index) {
        const int col = col_index*warp_size + lane;
        state_grad[col_index] =
            grad[state_output_base + state_row + col];
    }

    float history[
        (rwkv_wkv_back_checkpoint_interval + 1)*
        cols_per_lane];
    for (int64_t chunk_end = sequence_tokens;
            chunk_end > 0;) {
        const int64_t chunk_start =
            ((chunk_end - 1)/
                rwkv_wkv_back_checkpoint_interval)*
            rwkv_wkv_back_checkpoint_interval;
        const int64_t chunk_size =
            chunk_end - chunk_start;
        const int64_t checkpoint =
            chunk_start/rwkv_wkv_back_checkpoint_interval;
        const float * checkpoint_state =
            bundle + off_checkpoints +
            checkpoint*state_tensor_n*B +
            state_row;
#pragma unroll
        for (int col_index = 0;
                col_index < cols_per_lane;
                ++col_index) {
            const int col = col_index*warp_size + lane;
            history[col_index] =
                checkpoint_state[col];
        }
        for (int64_t step = 0;
                step < chunk_size;
                ++step) {
            const int64_t token =
                seq*sequence_tokens +
                chunk_start + step;
            const int64_t base =
                token*C + head*HEAD_SIZE;
            float state_dot_a_partial = 0.0f;
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                state_dot_a_partial +=
                    a[base + col]*
                    history[
                        step*cols_per_lane +
                        col_index];
            }
            const float state_dot_a =
                warp_reduce_sum<warp_size>(
                    state_dot_a_partial);
            const float v_value = v[base + row];
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                history[
                    (step + 1)*cols_per_lane +
                    col_index] =
                    history[
                        step*cols_per_lane +
                        col_index]*
                        w[base + col] +
                    k[base + col]*v_value +
                    state_dot_a*b[base + col];
            }
        }
        for (int64_t step = chunk_size - 1;
                step >= 0;
                --step) {
            const int64_t token =
                seq*sequence_tokens +
                chunk_start + step;
            const int64_t base =
                token*C + head*HEAD_SIZE;
            const float output_grad =
                grad[base + row];
            float state_dot_a_partial = 0.0f;
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                const float previous =
                    history[
                        step*cols_per_lane +
                        col_index];
                const float current =
                    history[
                        (step + 1)*cols_per_lane +
                        col_index];
                atomicAdd(
                    bundle + base + col,
                    output_grad*current);
                state_grad[col_index] +=
                    output_grad*r[base + col];
                state_dot_a_partial +=
                    a[base + col]*previous;
            }
            const float state_dot_a =
                warp_reduce_sum<warp_size>(
                    state_dot_a_partial);
            float state_grad_dot_b_partial = 0.0f;
            float dv_partial = 0.0f;
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                state_grad_dot_b_partial +=
                    state_grad[col_index]*b[base + col];
                dv_partial +=
                    state_grad[col_index]*k[base + col];
            }
            const float state_grad_dot_b =
                warp_reduce_sum<warp_size>(
                    state_grad_dot_b_partial);
            const float dv_value =
                warp_reduce_sum<warp_size>(dv_partial);
            if (lane == 0) {
                bundle[off_v + base + row] = dv_value;
            }
#pragma unroll
            for (int col_index = 0;
                    col_index < cols_per_lane;
                    ++col_index) {
                const int col = col_index*warp_size + lane;
                const float previous =
                    history[
                        step*cols_per_lane +
                        col_index];
                atomicAdd(
                    bundle + off_w + base + col,
                    state_grad[col_index]*previous);
                atomicAdd(
                    bundle + off_k + base + col,
                    state_grad[col_index]*v[base + row]);
                atomicAdd(
                    bundle + off_b + base + col,
                    state_grad[col_index]*state_dot_a);
                atomicAdd(
                    bundle + off_a + base + col,
                    state_grad_dot_b*previous);
                state_grad[col_index] =
                    state_grad[col_index]*w[base + col] +
                    state_grad_dot_b*a[base + col];
            }
        }
        chunk_end = chunk_start;
    }
#pragma unroll
    for (int col_index = 0;
            col_index < cols_per_lane;
            ++col_index) {
        const int col = col_index*warp_size + lane;
        bundle[
            off_state +
            state_row +
            col] = state_grad[col_index];
    }
}

template<int HEAD_SIZE>
static void launch_rwkv_wkv7_back(
        const float * r,
        const float * w,
        const float * k,
        const float * v,
        const float * a,
        const float * b,
        const float * state,
        const float * out,
        const float * grad,
        float * bundle,
        int64_t B,
        int64_t T,
        int64_t H,
        int64_t off_w,
        int64_t off_k,
        int64_t off_v,
        int64_t off_a,
        int64_t off_b,
        int64_t off_state,
        int64_t off_checkpoints,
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
    rwkv_wkv7_back_tape_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            w, k, v, a, b, state,
            bundle + off_checkpoints, B, T, H);
    rwkv_wkv7_back_f32<HEAD_SIZE>
        <<<grid, block, 0, stream>>>(
            r, w, k, v, a, b, out, grad, bundle,
            B, T, H, off_w, off_k, off_v, off_a,
            off_b, off_state, off_checkpoints);
}

void ggml_cuda_op_rwkv_wkv7_back(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * r = dst->src[0];
    const ggml_tensor * w = dst->src[1];
    const ggml_tensor * k = dst->src[2];
    const ggml_tensor * v = dst->src[3];
    const ggml_tensor * a = dst->src[4];
    const ggml_tensor * b = dst->src[5];
    const ggml_tensor * state = dst->src[6];
    const ggml_tensor * out = dst->src[7];
    const ggml_tensor * grad = dst->src[8];
    const int64_t S = r->ne[0];
    const int64_t H = r->ne[1];
    const int64_t T = r->ne[2];
    const int64_t B = state->ne[1];
    const int64_t off_w = ggml_nelements(r);
    const int64_t off_k = off_w + ggml_nelements(w);
    const int64_t off_v = off_k + ggml_nelements(k);
    const int64_t off_a = off_v + ggml_nelements(v);
    const int64_t off_b = off_a + ggml_nelements(a);
    const int64_t off_state = off_b + ggml_nelements(b);
    const int64_t off_checkpoints =
        off_state + ggml_nelements(state);
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(
        cudaMemsetAsync(
            dst->data, 0, ggml_nbytes(dst), stream));
    if (S == CUDA_WKV_BLOCK_SIZE) {
        launch_rwkv_wkv7_back<CUDA_WKV_BLOCK_SIZE>(
            (const float *) r->data,
            (const float *) w->data,
            (const float *) k->data,
            (const float *) v->data,
            (const float *) a->data,
            (const float *) b->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_w, off_k, off_v, off_a,
            off_b, off_state, off_checkpoints, stream);
    } else if (S == CUDA_WKV_BLOCK_SIZE*2) {
        launch_rwkv_wkv7_back<CUDA_WKV_BLOCK_SIZE*2>(
            (const float *) r->data,
            (const float *) w->data,
            (const float *) k->data,
            (const float *) v->data,
            (const float *) a->data,
            (const float *) b->data,
            (const float *) state->data,
            (const float *) out->data,
            (const float *) grad->data,
            (float *) dst->data,
            B, T, H, off_w, off_k, off_v, off_a,
            off_b, off_state, off_checkpoints, stream);
    } else {
        GGML_ABORT(
            "unsupported RWKV7 head width: %lld",
            (long long) S);
    }
}

void ggml_cuda_op_rwkv_wkv6(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const float * k_d  = (const float *)dst->src[0]->data;
    const float * v_d  = (const float *)dst->src[1]->data;
    const float * r_d  = (const float *)dst->src[2]->data;
    const float * tf_d = (const float *)dst->src[3]->data;
    const float * td_d = (const float *)dst->src[4]->data;
    const float * s_d  = (const float *)dst->src[5]->data;

    const int64_t B = dst->src[5]->ne[1];
    const int64_t T = dst->src[0]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t H = dst->src[0]->ne[1];

    float * dst_d = (float *)dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(dst->src[5]->type == GGML_TYPE_F32);
    GGML_ASSERT(C % H == 0);
    GGML_ASSERT(C / H == CUDA_WKV_BLOCK_SIZE || C / H == CUDA_WKV_BLOCK_SIZE * 2);

    if (C / H == CUDA_WKV_BLOCK_SIZE) {
        rwkv_wkv_f32<CUDA_WKV_BLOCK_SIZE><<<B * H, C / H, 0, stream>>>(B, T, C, H, k_d, v_d, r_d, tf_d, td_d, s_d, dst_d);
    } else {
        rwkv_wkv_f32<CUDA_WKV_BLOCK_SIZE * 2><<<B * H, C / H, 0, stream>>>(B, T, C, H, k_d, v_d, r_d, tf_d, td_d, s_d, dst_d);
    }
}

void ggml_cuda_op_rwkv_wkv7(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const float * r_d = (const float *)dst->src[0]->data;
    const float * w_d = (const float *)dst->src[1]->data;
    const float * k_d = (const float *)dst->src[2]->data;
    const float * v_d = (const float *)dst->src[3]->data;
    const float * a_d = (const float *)dst->src[4]->data;
    const float * b_d = (const float *)dst->src[5]->data;
    const float * s_d = (const float *)dst->src[6]->data;

    const int64_t B = dst->src[6]->ne[1];
    const int64_t T = dst->src[0]->ne[2];
    const int64_t C = dst->ne[0];
    const int64_t H = dst->src[0]->ne[1];

    float * dst_d = (float *)dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(dst->src[6]->type == GGML_TYPE_F32);
    GGML_ASSERT(C % H == 0);
    GGML_ASSERT(C / H == CUDA_WKV_BLOCK_SIZE || C / H == CUDA_WKV_BLOCK_SIZE * 2);

    if (C / H == CUDA_WKV_BLOCK_SIZE) {
        rwkv_wkv7_f32<CUDA_WKV_BLOCK_SIZE><<<B * H, C / H, 0, stream>>>(B, T, C, H, r_d, w_d, k_d, v_d, a_d, b_d, s_d, dst_d);
    } else {
        rwkv_wkv7_f32<CUDA_WKV_BLOCK_SIZE * 2><<<B * H, C / H, 0, stream>>>(B, T, C, H, r_d, w_d, k_d, v_d, a_d, b_d, s_d, dst_d);
    }
}
