# CUDA Acceleration Guide

NVFP4 and MXFP6_E2M3 quantization are CUDA-first in this repository. CPU threads
coordinate file IO, GGUF writing, policy search, and metric reduction, while
CUDA performs the heavy tensor encoding and runtime model evaluation.

## Accelerated Paths

- NVFP4 tensor encoding uses CUDA kernels in `ggml/src/ggml-cuda/nvfp4-adv.cu`.
- MXFP6_E2M3 tensor encoding uses the same CUDA helper area.
- Full-tensor NVFP4 runtime tensor writes copy canonical `block_nvfp4` GGUF
  bytes directly to device memory (upstream Blackwell MMQ/MMVQ kernels consume
  canonical `block_nvfp4` directly without a separate repack layout).
- Advanced GGUF Trainer can update resident Blackwell MXFP6 tiles directly with
  scale-only hysteresis, without a second NVFP4 cache or F32 weight master.
- Packed NVFP4 and MXFP6 trainer updates validate CUDA allocation identity and
  operand byte ranges before launch, so allocator address reuse and stale
  geometry fail closed.
- Measured candidate evaluation loads a runtime model once, patches candidate
  tensors, and runs `llama-perplexity` style decode on CUDA.
- `llama-imatrix` can run model execution on CUDA and then collect activation
  statistics on the host.

## Where CPU Threads Still Matter

CPU workers still handle:

- source tensor sampling and conversion;
- imatrix lookup and activation-aware scale setup;
- policy preparation and candidate bookkeeping;
- GGUF writer output;
- JSONL reports and manifests;
- PPL/KLD reductions after logits are available;
- project recovery and checkpoint management.

Use a conservative run profile on large models and shared machines. Leave CPU,
GPU memory, CUDA runtime, and file-cache headroom. Public docs should describe
resource intent instead of stream counts, row chunk sizes, selector workers, or
logits workspace caps as stable knobs.

## CUDA Encoding

CUDA tensor encoding is automatic. The recipe names the model goal and evidence
budget; the implementation chooses bounded chunks and workers for the run.

Expert slices of 3-D NVFP4/MXFP6 tensors are independent and are spread over
every visible GPU (select them with the usual `CUDA_VISIBLE_DEVICES`). The next
tensor is read and validated while the current one encodes, and the output is
written one tensor behind. Row-wise CPU types (Q4_0, Q8_0, ...) are streamed in
bounded chunks, so a tensor larger than RAM (such as the 102 GB qwen4exp n-gram
table) quantizes with a few hundred MB of buffers.

## Measured Candidate Evaluation

Quality mode uses runtime patch evaluation:

1. Quantize candidate tensor bytes with the selected policy.
2. Patch the resident runtime tensor.
3. Run CUDA decode on the evaluation window.
4. Reduce PPL/KLD metrics.
5. Restore or patch the next candidate.

This keeps measured evidence close to the final runtime path and avoids judging
quality only from proxy tensor error.

Stage-B policy materialization is patch-only by default: it updates the resident
runtime tensors and then ranks the policy from saved-logit runtime metrics
rather than recomputing tensor reconstruction stats during the patch itself.
This avoids an extra reconstruction kernel and device-to-host reduction per
patched tensor. Diagnostic runs can restore the patch-time tensor RMSE/abs/max
aggregation with `--selector-stageb-patch-eval`.

## Memory-Bounded Mode

For large models:

- choose a conservative run profile;
- use a run directory with checkpoints;
- prefer fewer measured candidates per pass;
- use `plan` to inspect the recipe before starting the expensive run.

Layer-by-layer streaming means the run should stage and patch the tensor groups
it needs instead of keeping every candidate resident at once.

## Validation

After CUDA or runtime changes, build and run cheap checks first:

```bash
cmake --build build --target llama-quantize advanced-gguf-quantizer llama-imatrix llama-perplexity -j 20
./build/bin/llama-quantize inspect models/source-bf16.gguf
./build/bin/advanced-gguf-quantizer plan recipes/model.toml
```

For quality claims, follow with a real run, `llama-completion` smoke test, and
matched PPL/KLD evaluation.
