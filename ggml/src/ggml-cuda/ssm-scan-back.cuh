#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_ssm_scan_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
