#include "gated_delta_net.cuh"
#include "gated-delta-net-mma.cuh"
#include "ggml-cuda/common.cuh"

#include <cstdint>

constexpr int gdn_cols_per_warp = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional: store the k, v, g, beta inputs of the new tokens (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats
};

template <int S_v, bool KDA, bool keep_rs_t, bool replay = false, int cols_per_warp = gdn_cols_per_warp>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
gated_delta_net_cuda(const float * q,
                                     const float * k,
                                     const float * v,
                                     const float * g,
                                     const float * beta,
                                     const float * curr_state,
                                     float *       dst,
                                     float *       state,
                                     int64_t       H,
                                     int64_t       n_tokens,
                                     int64_t       n_seqs,
                                     int64_t       sq1,
                                     int64_t       sq2,
                                     int64_t       sq3,
                                     int64_t       sv1,
                                     int64_t       sv2,
                                     int64_t       sv3,
                                     int64_t       sb1,
                                     int64_t       sb2,
                                     int64_t       sb3,
                                     const uint3   neqk1_magic,
                                     const uint3   rq3_magic,
                                     float         scale,
                                     int64_t       state_slot_stride,
                                     int           K,
                                     const gdn_replay_args rep) {
    const uint32_t h_idx    = blockIdx.x;
    const uint32_t sequence = blockIdx.y;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    // the warp is split into cols_per_warp segments of lanes_per_col lanes; each segment owns
    // one state column and reduces within itself
    constexpr int lanes_per_col = warp_size / cols_per_warp;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    static_assert(S_v % lanes_per_col == 0, "S_v must be a multiple of lanes_per_col");

    const int lane        = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;              // column slot within the warp
    const int lane_in_col = lane - col_in_warp * lanes_per_col;  // lane within the column's reduction segment
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only: [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset + col * S_v;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    float         s_shard[rows_per_lane];
    // state is stored transposed: M[col][i] = S[i][col], row col is contiguous

    ggml_cuda_pdl_sync();
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r]  = curr_state[i];
    }

    if constexpr (replay) {
        const int     n_r = rep.n_rep[sequence];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const float * k_t      = pk + t * rep.sk2;
            const float   v_col    = pv[t * rep.sv2 + col];
            const float * g_t      = pgb + t * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + t) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = k_t[r * lanes_per_col + lane_in_col];
            }

            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(KDA ? g_t[r * lanes_per_col + lane_in_col] : g_t[0]);
            }

            // same update as below, without the attention output
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += (KDA ? g_reg[r] : 1.0f) * s_shard[r] * k_reg[r];
            }
            const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
            const float delta_col = (v_col - (KDA ? 1.0f : g_reg[0]) * kv_col) * beta_val;

#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r] = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
            }
        }

        if (rep.keep) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
            }
        }
    }

    for (int t = 0; t < n_tokens; t++) {
        const float * q_t = q + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * k_t = k + iq3 * sq3 + t * sq2 + iq1 * sq1;
        const float * v_t = v + sequence * sv3 + t * sv2 + h_idx * sv1;

        const int64_t gb_offset = sequence * sb3 + t * sb2 + h_idx * sb1;
        const float * beta_t = beta + gb_offset;
        const float * g_t    = g    + gb_offset * (KDA ? S_v : 1);

        const float beta_val = *beta_t;

        // Cache k and q in registers
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i = r * lanes_per_col + lane_in_col;
            k_reg[r] = k_t[i];
            q_reg[r] = q_t[i];
        }

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one CTA per k head writes k, each column its v
                const bool first = blockIdx.z == 0 && threadIdx.y == 0 && col_in_warp == 0;
                if (first && h_idx < neqk1_magic.z) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * lanes_per_col + lane_in_col] = k_reg[r];
                    }
                }
                if (lane_in_col == 0) {
                    rep.st[1][sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col] = v_t[col];
                }
                if (first && lane_in_col == 0) {
                    rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                    rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                }
            }
        }

        if constexpr (!KDA) {
            const float g_val = expf(*g_t);

            // kv[col] = (S^T @ k)[col] = sum_i S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += s_shard[r] * k_reg[r];
            }
            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - g * kv[col]) * beta
            float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

            // fused: S[i][col] = g * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_val * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        } else {
            // same arithmetic as the replay loop, so that a replayed state matches bit for bit
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = expf(g_t[r * lanes_per_col + lane_in_col]);
            }

            // kv[col] = sum_i g[i] * S[i][col] * k[i]
            float kv_shard = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                kv_shard += g_reg[r] * s_shard[r] * k_reg[r];
            }

            float kv_col = warp_reduce_sum<lanes_per_col>(kv_shard);

            // delta[col] = (v[col] - kv[col]) * beta
            float delta_col = (v_t[col] - kv_col) * beta_val;

            // fused: S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
            // attn[col] = (S^T @ q)[col] = sum_i S[i][col] * q[i]
            float attn_partial = 0.0f;
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                s_shard[r]  = g_reg[r] * s_shard[r] + k_reg[r] * delta_col;
                attn_partial += s_shard[r] * q_reg[r];
            }

            float attn_col = warp_reduce_sum<lanes_per_col, true>(attn_partial);

            if (lane_in_col == 0) {
                attn_data[col] = attn_col * scale;
            }
        }

        attn_data += S_v * H;

        if constexpr (keep_rs_t) {
            // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
            // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * curr_state = state + target_slot * state_slot_stride;
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const int i = r * lanes_per_col + lane_in_col;
                    curr_state[col * S_v + i] = s_shard[r];
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i          = r * lanes_per_col + lane_in_col;
            state[col * S_v + i] = s_shard[r];
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay = false>
static void launch_gated_delta_net(
        const float * q_d, const float * k_d, const float * v_d,
        const float * g_d, const float * b_d, const float * s_d,
        float * dst_d, float * state_d,
        int64_t S_v,   int64_t H, int64_t n_tokens, int64_t n_seqs,
        int64_t sq1,   int64_t sq2, int64_t sq3,
        int64_t sv1,   int64_t sv2, int64_t sv3,
        int64_t sb1,   int64_t sb2, int64_t sb3,
        int64_t neqk1, int64_t rq3,
        float scale, int64_t state_slot_stride, int K, const gdn_replay_args & rep, cudaStream_t stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    // four columns per warp (see the kernel); shrink the CTA when the wider CTA would leave
    // SMs without a CTA, so small head counts keep the device filled
    const int nsm = ggml_cuda_info().devices[ggml_cuda_get_device()].nsm;
    const int cols_per_warp = gdn_cols_per_warp;
    int num_warps = 4;
    while (num_warps > 1 && H*n_seqs*(S_v / (cols_per_warp * num_warps)) < nsm) {
        num_warps /= 2;
    }
    // one CTA covers cols_per_warp*num_warps columns (see the kernel)
    dim3      grid_dims(H, n_seqs, (S_v + cols_per_warp * num_warps - 1) / (cols_per_warp * num_warps));
    dim3      block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);

    const uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const uint3 rq3_magic   = init_fastdiv_values(rq3);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, stream);
    switch (S_v) {
        case 16:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<16, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 32:
            ggml_cuda_kernel_launch(gated_delta_net_cuda<32, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        case 64: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<64, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        case 128: {
            ggml_cuda_kernel_launch(gated_delta_net_cuda<128, KDA, keep_rs_t, replay>, launch_params,
                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H,
                n_tokens, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3,
                sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
            break;
        }
        default:
            GGML_ABORT("fatal error");
    }
}

static ggml_cuda_gdn_mma_args ggml_cuda_gdn_mma_args_from_tensor(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    return {
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        (const float *) g->data,
        (const float *) beta->data,
        (const float *) state->data,
        (float *) dst->data,
        nullptr,
        H,
        q->ne[1],
        v->ne[2],
        v->ne[3],
        v->ne[3] / q->ne[3],
        (int64_t) (q->nb[1] / sizeof(float)),
        (int64_t) (q->nb[2] / sizeof(float)),
        (int64_t) (q->nb[3] / sizeof(float)),
        (int64_t) (v->nb[1] / sizeof(float)),
        (int64_t) (v->nb[2] / sizeof(float)),
        (int64_t) (v->nb[3] / sizeof(float)),
        (int64_t) (beta->nb[1] / sizeof(float)),
        (int64_t) (beta->nb[2] / sizeof(float)),
        (int64_t) (beta->nb[3] / sizeof(float)),
        1.0f / sqrtf((float) S_v),
        g->ne[0] == 1 && ggml_get_op_params_i32(dst, 0) < v->ne[2] && S_v == 128 && q->ne[0] == 128,
    };
}

static void ggml_cuda_op_gated_delta_net_impl(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache * cache) {
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    GGML_ASSERT(neq3 > 0 && nev3 >= neq3 && nev3 % neq3 == 0);
    GGML_ASSERT(nek3 == neq3);
    const int64_t rq3 = nev3 / neq3;

    const float * q_d = (const float *) src_q->data;
    const float * k_d = (const float *) src_k->data;
    const float * v_d = (const float *) src_v->data;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(ggml_are_same_stride(src_q, src_k));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in floats (beta strides used for both g and beta offset computation)
    const int64_t sq1 = nbq1 / sizeof(float);
    const int64_t sq2 = nbq2 / sizeof(float);
    const int64_t sq3 = nbq3 / sizeof(float);
    const int64_t sv1 = nbv1 / sizeof(float);
    const int64_t sv2 = nbv2 / sizeof(float);
    const int64_t sv3 = nbv3 / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_v);

    cudaStream_t stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_v, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> gdn_out tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_tokens * n_seqs;
    int64_t state_slot_stride = S_v * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pend  = dst->src[6];

    gdn_replay_args rep = {};
    if (src_pend) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];

        GGML_ASSERT(K == 1);
        rep.pk     = (const float *) src_pend->data;
        rep.pv     = (const float *) src_pv->data;
        rep.pgb    = (const float *) src_pgb->data;
        rep.n_rep  = (const int32_t *) dst->src[9]->data;
        rep.sk1    = src_pend->nb[1] / sizeof(float);
        rep.sk2    = src_pend->nb[2] / sizeof(float);
        rep.sk3    = src_pend->nb[3] / sizeof(float);
        rep.sv1    = src_pv->nb[1] / sizeof(float);
        rep.sv2    = src_pv->nb[2] / sizeof(float);
        rep.sv3    = src_pv->nb[3] / sizeof(float);
        rep.sg1    = src_pgb->nb[1] / sizeof(float);
        rep.sg2    = src_pgb->nb[2] / sizeof(float);
        rep.sg3    = src_pgb->nb[3] / sizeof(float);
        rep.n_pend = ggml_get_op_params_i32(dst, 1);
        rep.keep   = ggml_get_op_params_i32(dst, 2) != 0;
        if (cache != nullptr) {
            for (int i = 0; i < 4; ++i) {
                rep.st[i]  = cache->in_dst[i];
                rep.st2[i] = cache->in_nb2[i];
                rep.st3[i] = cache->in_nb3[i];
            }
        }
    }

#define GDN_LAUNCH_N(KDA, KEEP, REPLAY, N_TOKENS, REP) \
    launch_gated_delta_net<KDA, KEEP, REPLAY>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, \
        S_v, H, N_TOKENS, n_seqs, sq1, sq2, sq3, sv1, sv2, sv3, \
        sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, REP, stream)
#define GDN_LAUNCH(KDA, KEEP, REPLAY) GDN_LAUNCH_N(KDA, KEEP, REPLAY, n_tokens, rep)

    if (!src_pend) {
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_launch(ctx.device, args, stream)) {
            return;
        }
    } else if (!rep.keep && rep.st[0] == nullptr) {
        // the chunked kernels (not KDA) do not replay: replay the pending tokens into the state output, then
        // run the new tokens from there in place (each thread reads and writes the same state elements)
        ggml_cuda_gdn_mma_args args = ggml_cuda_gdn_mma_args_from_tensor(dst);
        args.state     = state_d;
        args.state_out = state_d;
        if (ggml_cuda_gdn_mma_supported(ctx.device, args)) {
            gdn_replay_args rep_only = rep;
            rep_only.keep = true;
            GDN_LAUNCH_N(false, false, true, 0, rep_only);
            ggml_cuda_gdn_mma_launch(ctx.device, args, stream);
            return;
        }
    }

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pend) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
#undef GDN_LAUNCH_N
}

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_cuda_op_gated_delta_net_fused_cache(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_cuda_gated_delta_net_fused_cache cache) {
    ggml_cuda_op_gated_delta_net_impl(ctx, dst, &cache);
}

static constexpr int gated_delta_net_back_checkpoint_interval = 32;

template <int S_v, bool KDA>
__global__ void gated_delta_net_back_tape_cuda(
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ state,
        float       * __restrict__ residual,
        float       * __restrict__ checkpoints,
        int64_t H,
        int64_t Hq,
        int64_t n_tokens,
        int64_t n_seqs,
        int64_t n_q_seqs,
        int64_t K) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.z*blockDim.y + threadIdx.y;
    if (col >= S_v) {
        return;
    }

    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int rows_per_lane = (S_v + warp_size - 1)/warp_size;
    const int64_t qhead = head % Hq;
    const int64_t qseq = seq/(n_seqs/n_q_seqs);
    const int64_t matrix_n = S_v*S_v;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_head = (seq*H + head)*matrix_n + col*S_v;
    const int64_t input_state_head = seq*K*state_tensor_n + head*matrix_n + col*S_v;

    float state_value[rows_per_lane];
#pragma unroll
    for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
        const int row = r_i*warp_size + lane;
        state_value[r_i] = state[input_state_head + row];
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        if (t % gated_delta_net_back_checkpoint_interval == 0) {
            const int64_t checkpoint = t/gated_delta_net_back_checkpoint_interval;
            float * checkpoint_state =
                checkpoints + checkpoint*state_tensor_n*n_seqs + state_head;
#pragma unroll
            for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                const int row = r_i*warp_size + lane;
                checkpoint_state[row] = state_value[r_i];
            }
        }

        const int64_t q_row = qhead + Hq*(t + n_tokens*qseq);
        const int64_t v_row = head + H*(t + n_tokens*seq);
        const float * k_t = k + S_v*q_row;
        const float * v_t = v + S_v*v_row;
        const float * g_t = g + (KDA ? S_v*v_row : v_row);
        const float beta_t = beta[v_row];
        float kv_partial = 0.0f;
        float decayed[rows_per_lane];
#pragma unroll
        for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
            const int row = r_i*warp_size + lane;
            const float decay = expf(g_t[KDA ? row : 0]);
            decayed[r_i] = state_value[r_i]*decay;
            kv_partial += decayed[r_i]*k_t[row];
        }
        const float kv = warp_reduce_sum<warp_size>(kv_partial);
        const float residual_value = v_t[col] - kv;
        if (lane == 0) {
            residual[col + S_v*v_row] = residual_value;
        }
#pragma unroll
        for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
            const int row = r_i*warp_size + lane;
            state_value[r_i] = decayed[r_i] + k_t[row]*(beta_t*residual_value);
        }
    }
}

template <int S_v, bool KDA>
__global__ void gated_delta_net_back_cuda(
        const float * __restrict__ q,
        const float * __restrict__ k,
        const float * __restrict__ v,
        const float * __restrict__ g,
        const float * __restrict__ beta,
        const float * __restrict__ out,
        const float * __restrict__ grad,
        float       * __restrict__ bundle,
        int64_t H,
        int64_t Hq,
        int64_t n_tokens,
        int64_t n_seqs,
        int64_t n_q_seqs,
        int64_t K,
        int64_t off_k,
        int64_t off_v,
        int64_t off_g,
        int64_t off_beta,
        int64_t off_state,
        int64_t off_residual,
        int64_t off_checkpoints,
        int64_t off_history,
        float scale) {
    const int64_t head = blockIdx.x;
    const int64_t seq = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.z*blockDim.y + threadIdx.y;
    if (col >= S_v) {
        return;
    }

    constexpr int warp_size =
        ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
    constexpr int rows_per_lane = (S_v + warp_size - 1)/warp_size;
    const int64_t qhead = head % Hq;
    const int64_t qseq = seq/(n_seqs/n_q_seqs);
    const int64_t matrix_n = S_v*S_v;
    const int64_t state_tensor_n = matrix_n*H;
    const int64_t state_snap_n = state_tensor_n*n_seqs;
    const int64_t attn_n = S_v*H*n_tokens*n_seqs;
    const int64_t state_head = (seq*H + head)*matrix_n + col*S_v;

    float state_grad[rows_per_lane] = {};
    const int64_t last_chunk =
        ((n_tokens - 1)/gated_delta_net_back_checkpoint_interval)*
        gated_delta_net_back_checkpoint_interval;
    for (int64_t chunk_start = last_chunk;
            chunk_start >= 0;
            chunk_start -= gated_delta_net_back_checkpoint_interval) {
        const int64_t chunk_end = min(
            chunk_start + gated_delta_net_back_checkpoint_interval,
            n_tokens);
        const int64_t checkpoint =
            chunk_start/gated_delta_net_back_checkpoint_interval;
        const float * checkpoint_state =
            bundle + off_checkpoints +
            checkpoint*state_snap_n + state_head;
        float * history = bundle + off_history + state_head;
        float state_value[rows_per_lane];
#pragma unroll
        for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
            const int row = r_i*warp_size + lane;
            state_value[r_i] = checkpoint_state[row];
            history[row] = state_value[r_i];
        }

        for (int64_t t = chunk_start; t < chunk_end; ++t) {
            const int64_t q_row = qhead + Hq*(t + n_tokens*qseq);
            const int64_t v_row = head + H*(t + n_tokens*seq);
            const float * k_t = k + S_v*q_row;
            const float * g_t = g + (KDA ? S_v*v_row : v_row);
            const float delta =
                beta[v_row]*
                bundle[off_residual + col + S_v*v_row];
            float * next_history =
                history + (t - chunk_start + 1)*state_snap_n;
#pragma unroll
            for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                const int row = r_i*warp_size + lane;
                const float decay = expf(g_t[KDA ? row : 0]);
                state_value[r_i] =
                    state_value[r_i]*decay + k_t[row]*delta;
                next_history[row] = state_value[r_i];
            }
        }

        for (int64_t t = chunk_end - 1; t >= chunk_start; --t) {
            const int64_t q_row = qhead + Hq*(t + n_tokens*qseq);
            const int64_t v_row = head + H*(t + n_tokens*seq);
            const float * q_t = q + S_v*q_row;
            const float * k_t = k + S_v*q_row;
            const float * g_t = g + (KDA ? S_v*v_row : v_row);
            const float beta_t = beta[v_row];
            const float residual_value =
                bundle[off_residual + col + S_v*v_row];
            const int64_t target_slot = t - (n_tokens - K);
            const float * previous =
                history + (t - chunk_start)*state_snap_n;
            const float * next =
                previous + state_snap_n;

            if (target_slot >= 0 && target_slot < K) {
                const float * snapshot_grad =
                    grad + attn_n +
                    target_slot*state_snap_n + state_head;
#pragma unroll
                for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                    const int row = r_i*warp_size + lane;
                    state_grad[r_i] += snapshot_grad[row];
                }
            }

            const float output_grad = grad[col + S_v*v_row];
#pragma unroll
            for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                const int row = r_i*warp_size + lane;
                atomicAdd(
                    bundle + row + S_v*q_row,
                    output_grad*scale*next[row]);
                state_grad[r_i] += output_grad*scale*q_t[row];
            }
            const float delta = beta_t*residual_value;

            float decayed[rows_per_lane];
            float ddelta_partial = 0.0f;
#pragma unroll
            for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                const int row = r_i*warp_size + lane;
                const float decay = expf(g_t[KDA ? row : 0]);
                decayed[r_i] = previous[row]*decay;
                ddelta_partial += state_grad[r_i]*k_t[row];
            }
            const float ddelta =
                warp_reduce_sum<warp_size>(ddelta_partial);
            const float da = -ddelta*beta_t;

            if (lane == 0) {
                bundle[off_v + col + S_v*v_row] = ddelta*beta_t;
                atomicAdd(
                    bundle + off_beta + v_row,
                    ddelta*residual_value);
            }

            float dg_partial = 0.0f;
#pragma unroll
            for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
                const int row = r_i*warp_size + lane;
                atomicAdd(
                    bundle + off_k + row + S_v*q_row,
                    state_grad[r_i]*delta + da*decayed[r_i]);
                const float ddecayed =
                    state_grad[r_i] + da*k_t[row];
                const float dg_value = ddecayed*decayed[r_i];
                if constexpr (KDA) {
                    atomicAdd(
                        bundle + off_g + row + S_v*v_row,
                        dg_value);
                } else {
                    dg_partial += dg_value;
                }
                const float decay = expf(g_t[KDA ? row : 0]);
                state_grad[r_i] = ddecayed*decay;
            }
            if constexpr (!KDA) {
                const float dg_value =
                    warp_reduce_sum<warp_size>(dg_partial);
                if (lane == 0) {
                    atomicAdd(bundle + off_g + v_row, dg_value);
                }
            }
        }
    }

    float * initial_state_grad =
        bundle + off_state + seq*K*state_tensor_n + head*matrix_n + col*S_v;
#pragma unroll
    for (int r_i = 0; r_i < rows_per_lane; ++r_i) {
        const int row = r_i*warp_size + lane;
        initial_state_grad[row] = state_grad[r_i];
    }
}

template <bool KDA>
static void launch_gated_delta_net_back(
        const float * q,
        const float * k,
        const float * v,
        const float * g,
        const float * beta,
        const float * state,
        const float * out,
        const float * grad,
        float * bundle,
        int64_t S_v,
        int64_t H,
        int64_t Hq,
        int64_t n_tokens,
        int64_t n_seqs,
        int64_t n_q_seqs,
        int64_t K,
        int64_t off_k,
        int64_t off_v,
        int64_t off_g,
        int64_t off_beta,
        int64_t off_state,
        int64_t off_residual,
        int64_t off_checkpoints,
        int64_t off_history,
        float scale,
        cudaStream_t stream) {
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int num_warps = 4;
    const dim3 grid_dims(H, n_seqs, (S_v + num_warps - 1)/num_warps);
    const dim3 block_dims(warp_size <= S_v ? warp_size : S_v, num_warps, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, stream);
#define GGML_LAUNCH_GDN_BACK(size)                                                \
    ggml_cuda_kernel_launch(gated_delta_net_back_tape_cuda<size, KDA>, launch_params, \
        k, v, g, beta, state, bundle + off_residual, bundle + off_checkpoints,   \
        H, Hq, n_tokens, n_seqs, n_q_seqs, K);                                  \
    ggml_cuda_kernel_launch(gated_delta_net_back_cuda<size, KDA>, launch_params, \
        q, k, v, g, beta, out, grad, bundle, H, Hq, n_tokens, n_seqs, n_q_seqs,  \
        K, off_k, off_v, off_g, off_beta, off_state, off_residual,               \
        off_checkpoints, off_history, scale)
    switch (S_v) {
        case 16:  GGML_LAUNCH_GDN_BACK(16);  break;
        case 32:  GGML_LAUNCH_GDN_BACK(32);  break;
        case 64:  GGML_LAUNCH_GDN_BACK(64);  break;
        case 128: GGML_LAUNCH_GDN_BACK(128); break;
        default: GGML_ABORT("unsupported gated delta net state width: %lld", (long long) S_v);
    }
#undef GGML_LAUNCH_GDN_BACK
}

void ggml_cuda_op_gated_delta_net_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * g = dst->src[3];
    const ggml_tensor * beta = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    const ggml_tensor * out = dst->src[6];
    const ggml_tensor * grad = dst->src[7];

    const int64_t S_v = v->ne[0];
    const int64_t H = v->ne[1];
    const int64_t Hq = q->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs = v->ne[3];
    const int64_t n_q_seqs = q->ne[3];
    const int64_t K = state->ne[1];
    const int64_t off_k = ggml_nelements(q);
    const int64_t off_v = off_k + ggml_nelements(k);
    const int64_t off_g = off_v + ggml_nelements(v);
    const int64_t off_beta = off_g + ggml_nelements(g);
    const int64_t off_state = off_beta + ggml_nelements(beta);
    const int64_t off_residual = off_state + ggml_nelements(state);
    const int64_t off_checkpoints = off_residual + ggml_nelements(v);
    const int64_t checkpoint_count =
        (v->ne[2] + gated_delta_net_back_checkpoint_interval - 1)/
        gated_delta_net_back_checkpoint_interval;
    const int64_t state_snap_n = v->ne[0]*v->ne[0]*v->ne[1]*v->ne[3];
    const int64_t off_history =
        off_checkpoints + checkpoint_count*state_snap_n;
    const float scale = 1.0f/sqrtf((float) S_v);
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(g) && ggml_is_contiguous(beta) && ggml_is_contiguous(state));
    GGML_ASSERT(ggml_is_contiguous(out) && ggml_is_contiguous(grad) && ggml_is_contiguous(dst));
    GGML_ASSERT(H % Hq == 0 && n_seqs % n_q_seqs == 0);
    GGML_ASSERT(K > 0);

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, ggml_nbytes(dst), stream));
    if (g->ne[0] == S_v) {
        launch_gated_delta_net_back<true>(
            (const float *) q->data, (const float *) k->data, (const float *) v->data,
            (const float *) g->data, (const float *) beta->data,
            (const float *) state->data,
            (const float *) out->data, (const float *) grad->data, (float *) dst->data,
            S_v, H, Hq, n_tokens, n_seqs, n_q_seqs, K,
            off_k, off_v, off_g, off_beta, off_state, off_residual, off_checkpoints,
            off_history, scale, stream);
    } else {
        launch_gated_delta_net_back<false>(
            (const float *) q->data, (const float *) k->data, (const float *) v->data,
            (const float *) g->data, (const float *) beta->data,
            (const float *) state->data,
            (const float *) out->data, (const float *) grad->data, (float *) dst->data,
            S_v, H, Hq, n_tokens, n_seqs, n_q_seqs, K,
            off_k, off_v, off_g, off_beta, off_state, off_residual, off_checkpoints,
            off_history, scale, stream);
    }
}
