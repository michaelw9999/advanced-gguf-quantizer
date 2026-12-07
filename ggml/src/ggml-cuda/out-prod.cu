#include "out-prod.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>

void ggml_cuda_out_prod(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_ASSERT(ne01 == ne11);
    GGML_ASSERT(ne0 == ne00);
    GGML_ASSERT(ne1 == ne10);

    GGML_ASSERT(ne2 % src0->ne[2] == 0);
    GGML_ASSERT(ne3 % src0->ne[3] == 0);

    GGML_ASSERT(ne2 == src1->ne[2]);
    GGML_ASSERT(ne3 == src1->ne[3]);

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    cudaStream_t   stream = ctx.stream();
    cublasHandle_t handle = ctx.cublas_handle();

    const float alpha = 1.0f;
    const float beta = 0.0f;

    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const int64_t lda = nb01 / sizeof(float);
    const int64_t ldc = nb1  / sizeof(float);

    const bool src1_T = ggml_is_transposed(src1);
    const cublasOperation_t src1_cublas_op =  src1_T ? CUBLAS_OP_N : CUBLAS_OP_T;
    int64_t                 ldb            = (src1_T ?        nb10 :        nb11) /  sizeof(float);
    GGML_ASSERT(                             (src1_T ?        nb11 :        nb10) == sizeof(float));
    const int64_t min_lda = std::max<int64_t>(1, ne0);
    const int64_t min_ldb = std::max<int64_t>(1, src1_T ? ne01 : ne1);
    const int64_t min_ldc = std::max<int64_t>(1, ne0);
    // A transpose through a singleton dimension can have equal byte strides
    // in dimensions 0 and 1. ggml_is_transposed() cannot distinguish that
    // degenerate view, and nb[1] is allowed to remain one element because no
    // second logical row is addressable. cuBLAS still requires the declared
    // leading dimension of the stored [n, 1] matrix to be at least n.
    if (!src1_T && ne11 == 1 && ldb < min_ldb &&
            nb10 == sizeof(float)) {
        ldb = min_ldb;
    }
    if (lda < min_lda || ldb < min_ldb || ldc < min_ldc ||
            lda > std::numeric_limits<int>::max() ||
            ldb > std::numeric_limits<int>::max() ||
            ldc > std::numeric_limits<int>::max()) {
        GGML_ABORT(
            "invalid CUDA OUT_PROD leading dimensions for %s: "
            "src0=%s [%lld,%lld,%lld,%lld] "
            "src1=%s [%lld,%lld,%lld,%lld] transposed=%d "
            "dst=[%lld,%lld,%lld,%lld] "
            "lda=%lld (min %lld), ldb=%lld (min %lld), "
            "ldc=%lld (min %lld), "
            "src1 strides=[%zu,%zu,%zu,%zu]",
            dst->name,
            src0->name,
            (long long) ne00,
            (long long) ne01,
            (long long) ne02,
            (long long) ne03,
            src1->name,
            (long long) ne10,
            (long long) ne11,
            (long long) ne12,
            (long long) ne13,
            src1_T ? 1 : 0,
            (long long) ne0,
            (long long) ne1,
            (long long) ne2,
            (long long) ne3,
            (long long) lda,
            (long long) min_lda,
            (long long) ldb,
            (long long) min_ldb,
            (long long) ldc,
            (long long) min_ldc,
            nb10,
            nb11,
            nb12,
            nb13);
    }

    // data strides in dimensions 2/3
    const size_t s02 = nb02 / sizeof(float);
    const size_t s03 = nb03 / sizeof(float);
    const size_t s12 = nb12 / sizeof(float);
    const size_t s13 = nb13 / sizeof(float);
    const size_t s2  = nb2  / sizeof(float);
    const size_t s3  = nb3  / sizeof(float);

    // dps == dst per src0, used for group query attention
    const int64_t dps2 = ne2 / ne02;
    const int64_t dps3 = ne3 / ne03;

    if (dps2 == 1 && ne2 > 1) {
        // src0 has uniform stride s02 along dim 2; batch the inner loop with a strided GEMM
        GGML_ASSERT(ne2 <= std::numeric_limits<int>::max());
        const int batch_count = (int) ne2;
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            CUBLAS_CHECK(
                cublasSgemmStridedBatched(handle, CUBLAS_OP_N, src1_cublas_op,
                        ne0, ne1, ne01,
                        &alpha, src0_d + (i3/dps3)*s03, lda, s02,
                                src1_d +  i3     *s13, ldb, s12,
                        &beta,  dst_d  +  i3     *s3,  ldc, s2,
                        batch_count));
        }
    } else {
        // Fallback: ne2 == 1 (no batching benefit) or dps2 > 1 (src0 broadcast along dim 2
        // with non-uniform stride; would need cublasSgemmBatched with pointer arrays).
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                CUBLAS_CHECK(
                    cublasSgemm(handle, CUBLAS_OP_N, src1_cublas_op,
                            ne0, ne1, ne01,
                            &alpha, src0_d + (i3/dps3)*s03 + (i2/dps2)*s02, lda,
                                    src1_d +  i3      *s13 +  i2      *s12, ldb,
                            &beta,  dst_d  +  i3      *s3  +  i2      *s2,  ldc));
            }
        }
    }
}
