#include "ssm-scan-back.cuh"

#include "ggml-cuda/common.cuh"

namespace {

constexpr int64_t checkpoint_interval = 32;

__device__ __forceinline__ float train_softplus(float value) {
    return value > 20.0f ? value : log1pf(expf(value));
}

__device__ __forceinline__ float train_sigmoid(float value) {
    if (value >= 0.0f) {
        return 1.0f/(1.0f + expf(-value));
    }
    const float e = expf(value);
    return e/(1.0f + e);
}

template <int NC>
__global__ void ssm_scan_back_cuda(
        const float   * __restrict__ s,
        const float   * __restrict__ x,
        const float   * __restrict__ dt,
        const float   * __restrict__ A,
        const float   * __restrict__ B,
        const float   * __restrict__ C,
        const int32_t * __restrict__ ids,
        const float   * __restrict__ grad,
        float         * __restrict__ bundle,
        int64_t nr,
        int64_t nh,
        int64_t ng,
        int64_t nt,
        int64_t ns,
        int64_t state_pool_sequences,
        int64_t A_width,
        int64_t off_x,
        int64_t off_dt,
        int64_t off_A,
        int64_t off_B,
        int64_t off_C,
        int64_t off_checkpoints,
        int64_t off_segment) {
    __shared__ float reduce_x[NC];
    __shared__ float reduce_u[NC];

    const int state = threadIdx.x;
    const int64_t path = blockIdx.x;
    const int64_t dim = path % nr;
    const int64_t q0 = path/nr;
    const int64_t head = q0 % nh;
    const int64_t seq = q0/nh;
    if (seq >= ns) {
        return;
    }
    const int64_t state_seq = ids[seq];
    if (state_seq < 0 || state_seq >= state_pool_sequences) {
        return;
    }
    const int64_t group = head/(nh/ng);
    const int64_t selected_state_ne = int64_t(NC)*nr*nh*ns;
    const int64_t y_count = nr*nh*nt*ns;
    const int64_t source_path = dim + nr*(head + nh*state_seq);
    const int64_t source_state_index = state + int64_t(NC)*source_path;

    float state_value = s[source_state_index];
    for (int64_t t = 0; t < nt; ++t) {
        if (t % checkpoint_interval == 0) {
            const int64_t checkpoint = t/checkpoint_interval;
            bundle[off_checkpoints + checkpoint*selected_state_ne +
                path*NC + state] = state_value;
        }
        const int64_t x_index = dim + nr*(head + nh*(t + nt*seq));
        const int64_t dt_index = head + nh*(t + nt*seq);
        const int64_t a_index = (A_width == 1 ? 0 : state) + A_width*head;
        const int64_t bc_index = state + int64_t(NC)*(group + ng*(t + nt*seq));
        const float u = train_softplus(dt[dt_index]);
        const float decay = expf(u*A[a_index]);
        state_value = state_value*decay + B[bc_index]*x[x_index]*u;
    }

    float adjoint = grad[y_count + path*NC + state];
    const int64_t checkpoint_count =
        (nt + checkpoint_interval - 1)/checkpoint_interval;
    for (int64_t checkpoint = checkpoint_count - 1; checkpoint >= 0; --checkpoint) {
        const int64_t begin = checkpoint*checkpoint_interval;
        const int64_t end = min(nt, begin + checkpoint_interval);
        const int64_t segment_base = off_segment + path*NC;
        state_value = bundle[off_checkpoints +
            checkpoint*selected_state_ne + path*NC + state];
        bundle[segment_base + state] = state_value;
        for (int64_t t = begin; t < end; ++t) {
            const int64_t x_index = dim + nr*(head + nh*(t + nt*seq));
            const int64_t dt_index = head + nh*(t + nt*seq);
            const int64_t a_index = (A_width == 1 ? 0 : state) + A_width*head;
            const int64_t bc_index =
                state + int64_t(NC)*(group + ng*(t + nt*seq));
            const float u = train_softplus(dt[dt_index]);
            const float decay = expf(u*A[a_index]);
            state_value = state_value*decay + B[bc_index]*x[x_index]*u;
            bundle[segment_base + (t - begin + 1)*selected_state_ne + state] =
                state_value;
        }
        __syncthreads();

        for (int64_t t = end - 1; t >= begin; --t) {
            const int64_t x_index = dim + nr*(head + nh*(t + nt*seq));
            const int64_t dt_index = head + nh*(t + nt*seq);
            const int64_t a_index = (A_width == 1 ? 0 : state) + A_width*head;
            const int64_t bc_index =
                state + int64_t(NC)*(group + ng*(t + nt*seq));
            const float dt_value = dt[dt_index];
            const float u = train_softplus(dt_value);
            const float x_value = x[x_index];
            const float decay = expf(u*A[a_index]);
            const float prev = bundle[segment_base +
                (t - begin)*selected_state_ne + state];
            const float current = bundle[segment_base +
                (t - begin + 1)*selected_state_ne + state];
            const float output_grad = grad[x_index];
            const float state_grad = adjoint + output_grad*C[bc_index];

            atomicAdd(bundle + off_C + bc_index, output_grad*current);
            atomicAdd(bundle + off_B + bc_index, state_grad*x_value*u);
            atomicAdd(bundle + off_A + a_index, state_grad*prev*decay*u);
            reduce_x[state] = state_grad*B[bc_index]*u;
            reduce_u[state] =
                state_grad*(B[bc_index]*x_value + prev*decay*A[a_index]);
            adjoint = state_grad*decay;
            __syncthreads();
            for (int stride = NC/2; stride > 0; stride >>= 1) {
                if (state < stride) {
                    reduce_x[state] += reduce_x[state + stride];
                    reduce_u[state] += reduce_u[state + stride];
                }
                __syncthreads();
            }
            if (state == 0) {
                bundle[off_x + x_index] = reduce_x[0];
                atomicAdd(bundle + off_dt + dt_index,
                    reduce_u[0]*train_sigmoid(dt_value));
            }
            __syncthreads();
        }
    }
    atomicAdd(bundle + source_state_index, adjoint);
}

template <int NC>
void launch_ssm_scan_back(
        const ggml_tensor * s,
        const ggml_tensor * x,
        const ggml_tensor * dt,
        const ggml_tensor * A,
        const ggml_tensor * B,
        const ggml_tensor * C,
        const ggml_tensor * ids,
        const ggml_tensor * grad,
        ggml_tensor * dst,
        int64_t off_x,
        int64_t off_dt,
        int64_t off_A,
        int64_t off_B,
        int64_t off_C,
        int64_t off_checkpoints,
        int64_t off_segment,
        cudaStream_t stream) {
    const int64_t paths = x->ne[0]*x->ne[1]*x->ne[3];
    const ggml_cuda_kernel_launch_params launch_params(
        dim3(paths, 1, 1), dim3(NC, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(ssm_scan_back_cuda<NC>, launch_params,
        (const float *) s->data,
        (const float *) x->data,
        (const float *) dt->data,
        (const float *) A->data,
        (const float *) B->data,
        (const float *) C->data,
        (const int32_t *) ids->data,
        (const float *) grad->data,
        (float *) dst->data,
        x->ne[0], x->ne[1], B->ne[1], x->ne[2], x->ne[3],
        s->ne[3], A->ne[0],
        off_x, off_dt, off_A, off_B, off_C, off_checkpoints, off_segment);
}

} // namespace

void ggml_cuda_op_ssm_scan_back(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    const ggml_tensor * s = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * dt = dst->src[2];
    const ggml_tensor * A = dst->src[3];
    const ggml_tensor * B = dst->src[4];
    const ggml_tensor * C = dst->src[5];
    const ggml_tensor * ids = dst->src[6];
    const ggml_tensor * grad = dst->src[7];
    cudaStream_t stream = ctx.stream();

    const int64_t off_x = ggml_nelements(s);
    const int64_t off_dt = off_x + ggml_nelements(x);
    const int64_t off_A = off_dt + ggml_nelements(dt);
    const int64_t off_B = off_A + ggml_nelements(A);
    const int64_t off_C = off_B + ggml_nelements(B);
    const int64_t off_checkpoints = off_C + ggml_nelements(C);
    const int64_t selected_state_ne =
        s->ne[0]*s->ne[1]*s->ne[2]*x->ne[3];
    const int64_t checkpoint_count =
        (x->ne[2] + checkpoint_interval - 1)/checkpoint_interval;
    const int64_t off_segment =
        off_checkpoints + checkpoint_count*selected_state_ne;
    CUDA_CHECK(cudaMemsetAsync(
        dst->data, 0, ggml_nbytes(dst), stream));

    switch (s->ne[0]) {
        case 16:
            launch_ssm_scan_back<16>(
                s, x, dt, A, B, C, ids, grad, dst,
                off_x, off_dt, off_A, off_B, off_C,
                off_checkpoints, off_segment, stream);
            break;
        case 128:
            launch_ssm_scan_back<128>(
                s, x, dt, A, B, C, ids, grad, dst,
                off_x, off_dt, off_A, off_B, off_C,
                off_checkpoints, off_segment, stream);
            break;
        case 256:
            launch_ssm_scan_back<256>(
                s, x, dt, A, B, C, ids, grad, dst,
                off_x, off_dt, off_A, off_B, off_C,
                off_checkpoints, off_segment, stream);
            break;
        default:
            GGML_ABORT("unsupported SSM scan state width: %lld",
                (long long) s->ne[0]);
    }
}
