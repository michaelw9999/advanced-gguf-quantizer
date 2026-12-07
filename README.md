# advanced-gguf-quantizer

A CUDA-accelerated, `llama.cpp`-derived GGUF quantization toolkit built for NVIDIA Blackwell **`NVFP4`**, standard **OCP `MXFP8`**, **`NVFP4_MXFP8`** mixed allocation, Refined Scale Fit (RSF) K-quants, and experimental **`MXFP6_E2M3`**.

Published GGUF releases: <https://huggingface.co/michaelw9999>

> [!NOTE]
> Quantizes local GGUF files only. Convert Hugging Face checkpoints to BF16/F16 GGUF first using upstream `llama.cpp`.

---

## Key Features (Beyond Upstream `llama.cpp`)

### GPU-Accelerated Quantization
- **Quantize on CUDA, not CPU loops:** Warp-parallel `NVFP4` and `MXFP6_E2M3` CUDA encoders with persistent eval workers and a VRAM-resident weight-sample bank.
- **Multi-GPU & overlapped I/O:** Spreads 3D MoE expert slices across all visible GPUs (`CUDA_VISIBLE_DEVICES`) while overlapping disk reads, encoding, and GGUF writes.
- **Bounded-RAM streaming:** Streams massive row-wise CPU tables (such as Qwen4 per-layer embeddings) in bounded buffers.

### Real Logit-Level KLD Optimization
- **In-VRAM runtime patch search:** Loads the model on GPU once, patches candidate tensors directly in VRAM, and evaluates true saved-logit KLD (`mean`, `p99`, `p99.9`, `max KLD`, `RMS Δp`, `same-top %`).
- **Fast candidate pruning:** Uses successive halving in `NVFP4` refine and Stage-B pre-screening before spending the full KLD budget.
- **Budgeted sensitivity promotion:** Promotes only the highest-error tensors to `MXFP8`, `Q6_K`, `Q8_0`, or `BF16` within an explicit MB or BPW target.

### Higher-Accuracy Scale Fitting
- **Refined Scale Fit (RSF):** Imatrix-guided scale refitting for `NVFP4` and classic K-quants (`Q2_K`–`Q6_K`).
- **Four-Over-Six + activation scales:** Adaptive `NVFP4` encoding, calibrated `imatrix-rms` input scales, and tied QKV/gate/up scale groups.

### Resumable Runs & Fast Surgical Patching
- **Resumable saved-logit KLD (`llama-perplexity`):** Supports `--save-all-logits` resume with header and token-table validation, alongside atomic checkpointed `llama-imatrix`.
- **Checkpointed search (`checkpoint-key.json`):** Resume long selector runs safely without recomputing completed passes.
- **Bit-identical `--patch-base` swaps:** Upgrade specific layers or host-RAM tables in seconds by copying unchanged tensors and `.scale`/`.input_scale` metadata verbatim.
- **Reproducible run provenance:** Emits locked recipes (`recipe.lock.toml`), `assignment.jsonl`, `run-manifest.json`, `quantization-report.md`, and smoke scripts, plus an interactive TUI / `wizard`.

### Modern Formats & Model Safety
- **OCP `MXFP8` + pure-Blackwell profiles:** Standard OCP E4M3 (`MXFP8`, CPU + Blackwell CUDA), `nvfp4_mxfp8`, `mxfp8_nvfp4`, and `nvfp4_pure` (zero K-quant leakage), plus native CUDA `GET_ROWS` for `NVFP4`.
- **Sparse-MoE & MTP safety:** Automatically preserves BF16 backbone weights (`hc_*`, shared experts, attention, output) in sparse-MoE `MXFP8`, picks `Q8_0` for oversized host-RAM lookups (`ne[0] % 256 != 0`), and preserves MTP/NextN tensors by default.

---

## Latest Improvements

- **Dense & MoE pipeline speedups:** Stratified tensor-level autotuning shared across 3D MoE experts, per-slice MoE selector block capping, persistent CUDA autotune workers, and multi-GPU overlapped I/O.
- **OCP `MXFP8` & Blackwell kernels:** Canonical `NVFP4` + Proposal A-Smem `MXFP8` Blackwell CUDA kernels and built-in sparse-MoE `MXFP8` / `nvfp4_pure` profile defaults.
- **Qwen4 (`qwen4exp`) support:** Hybrid indexer cache, MTP preservation, automatic FP8 per-layer `.scale` loading, and `Q8_0` host-RAM lookup defaults.
- **`MXFP6_E2M3` type-50 alignment & build fixes:** Migrated off type `42` (now upstream `Q2_0`) to maintainer-owned ID `50`, plus NCCL header typedefs for out-of-the-box `-DGGML_CUDA=ON` builds.

---

## Build

```bash
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 20
```

Add optional benchmark and memory-sizing helpers:

```bash
cmake -S . -B build \
  -DGGML_CUDA=ON \
  -DADVANCED_GGUF_QUANTIZER_BUILD_BENCH=ON \
  -DADVANCED_GGUF_QUANTIZER_BUILD_FIT_PARAMS=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 20
```

---

## Quick Start

### 1. Fast One-Pass Quantization
```bash
./build/bin/llama-quantize --imatrix runs/imatrix.gguf \
  models/model-bf16.gguf runs/model-mxfp8.gguf MXFP8

# Or via a recipe (mxfp8, nvfp4, nvfp4_pure, nvfp4_mxfp8, mxfp8_nvfp4, mxfp6, nvfp4_mxfp6, mxfp6-primary, q8_0)
./build/bin/advanced-gguf-quantizer recipe init --profile mxfp8 --output recipe.toml
./build/bin/advanced-gguf-quantizer run recipe.toml --project runs/mxfp8 --yes
```

### 2. Full Quality Pipeline (Imatrix + Saved-Logit KLD)
```bash
./build/bin/advanced-gguf-quantizer recipe init --profile nvfp4_mxfp8 --output recipe.toml
# Edit [io], [calibration], and [evaluation] paths in recipe.toml, then print exact commands:
./build/bin/advanced-gguf-quantizer imatrix-command recipe.toml
./build/bin/advanced-gguf-quantizer kld-command recipe.toml

./build/bin/advanced-gguf-quantizer recipe validate recipe.toml
./build/bin/advanced-gguf-quantizer plan recipe.toml
./build/bin/advanced-gguf-quantizer run recipe.toml --project runs/nvfp4_mxfp8 --yes
```

### 3. Inspect, Surgically Patch, or Smoke Test
```bash
./build/bin/advanced-gguf-quantizer inspect runs/model.gguf --tensors

./build/bin/llama-quantize --patch-base runs/model.gguf \
  --tensor-type 'per_layer_token_embd\.weight=q8_0' \
  models/model-bf16.gguf runs/model-patched.gguf MXFP8

./build/bin/llama-completion -m runs/model.gguf -ngl 99 -p "Capital of France:" -n 64 --temp 0
```

### 4. Interactive Text UI & Wizard
```bash
./build/bin/advanced-gguf-quantizer
./build/bin/advanced-gguf-quantizer wizard --output recipe.toml
```

---

## Choosing a Format

| Profile | Best For | Key Behavior |
| --- | --- | --- |
| **`nvfp4_mxfp8`** *(Recommended 4-bit)* | Best Blackwell speed-quality Pareto frontier on 24–32 GB GPUs | `MXFP8` for sensitive projections/experts + CUDA-tuned `NVFP4` bulk, zero K-quants |
| **`nvfp4`** / **`nvfp4_pure`** | Maximum compression and decode throughput | Four-Over-Six + RSF + `imatrix-rms` input scales (`nvfp4_pure` uses NVFP4 only) |
| **`mxfp8`** | Nearest-to-BF16 precision (`8.25` bpw) | Standard OCP E4M3 (CPU + CUDA) with automatic sparse-MoE BF16 backbone protection |
| **`mxfp6`** / **`nvfp4_mxfp6`** | Experimental 6-bit / mixed runs (`MXFP6_E2M3`) | Opt-in only; higher precision than `NVFP4` where experimental GGUFs are acceptable |
| **RSF K-Quants (`Q2_K`–`Q6_K`)** | Broad non-Blackwell GPU and CPU compatibility | Imatrix RSF scale refitting + saved-logit KLD selection |

Selector modes (`--mode`): `fast` (quick check), `normal` (default), `deep` (full Stage-A/B search with `p99`/`p999` KLD gates).

---

## Experimental Notice (`MXFP6_E2M3`)

`MXFP6_E2M3` is experimental and unsupported by NVIDIA and upstream `llama.cpp`; future official formats may require regenerating GGUFs. It uses maintainer-assigned GGUF tensor/file type ID **`50`** (older type-`42` artifacts conflict with upstream `Q2_0` and must be regenerated). Standard OCP **`MXFP8`** is unaffected and has both CPU and Blackwell CUDA support.

MXFP6 feedback & runtime branches: <https://github.com/michaelw9999/llama.cpp/tree/mxfp6-cuda> and <https://github.com/ggml-org/llama.cpp/pull/22671>.

---

## Tools & Documentation

**Binaries:** `llama-quantize`, `advanced-gguf-quantizer`, `llama-imatrix`, `llama-perplexity`, `llama-completion`, plus optional `llama-bench` and `llama-fit-params`.

- [Documentation index](docs/README.md) · [Notices and attribution](NOTICE.md) · [AI agent guide](SKILLS.md)
- [Flag & workflow guide](docs/advanced-gguf-quantizer-flags.md) · [Layer policy](docs/advanced-gguf-quantizer-layer-policy.md) · [CUDA acceleration](docs/advanced-gguf-quantizer-cuda-acceleration.md)
- [Imatrix & KLD](docs/advanced-gguf-quantizer-imatrix-kld.md) · [NVFP4 contract](docs/advanced-gguf-quantizer-nvfp4-contract.md) · [MXFP8 contract](docs/advanced-gguf-quantizer-mxfp8-contract.md)
