# MXFP8 GGUF Contract

MXFP8 uses the OCP microscaling E4M3 data format with one E8M0 scale for every
32 values. This repository stores eight 32-value sub-blocks in each 256-value
GGML block.

## Binary Layout

The public GGML type is `GGML_TYPE_MXFP8` (type ID 44). A block contains:

- 8 E8M0 scale bytes;
- 8 groups of 32 E4M3 value bytes;
- 256 logical values and 264 stored bytes;
- 8.25 bits per weight.

The mostly-type selectors are `GGML_FTYPE_MOSTLY_MXFP8` and
`LLAMA_FTYPE_MOSTLY_MXFP8`. Writers must emit the canonical 264-byte layout;
runtime-only CUDA activation tiles are not a GGUF storage format.

## Source Conversion

This repository consumes GGUF files; it does not include the Hugging Face
converter. Convert source checkpoints with an updated llama.cpp checkout before
using this quantizer. The MXFP8 converter keeps E4M3 values paired with their
E8M0 block scales through architecture transforms, then repacks at write time.
This requires no MXFP8-specific architecture hooks and does not change the GGUF
layout above. Explicit floating-point output types use the converter's corrected
32-value block-scale dequantization fallback.

MXFP8 stores its scales in-band and does not require a separate `.input_scale`
tensor. Mixed models can still contain separate scale tensors for other formats,
such as NVFP4.

## Quantization

For each 32-value sub-block, the encoder chooses a power-of-two E8M0 scale that
keeps the largest finite magnitude representable by E4M3, then rounds each
scaled value to E4M3. Zero sub-blocks use the neutral E8M0 scale code.

The direct recipe is:

```bash
./build/bin/advanced-gguf-quantizer recipe init \
  --profile mxfp8 \
  --output recipes/mxfp8.toml
```

It defaults the base, token embedding, output, and MTP matrix types to `MXFP8`
with a target of 8.25 bpw. It is a direct format recipe, so calibration and KLD
evidence are optional rather than launch requirements.

## Mixed NVFP4 / MXFP8 Workflows

Two first-class mixed-precision targets combine Blackwell-native NVFP4 and MXFP8:

- `NVFP4_MXFP8` (recipe profile `nvfp4_mxfp8`): predominantly NVFP4 with MXFP8
  embeddings/output and selective promotion of high-error tensors to MXFP8
  (`--mixed-format-policy nv4_promote_mx8`, default `--mixed-mx8-penalty 9.5`),
  or BF16-to-MXFP8 replacement (`--mixed-format-policy bf16_mx8` /
  `bf16_mx8_sse` with `--mixed-bf16-mx8-threshold`).
- `MXFP8_NVFP4` (recipe profile `mxfp8_nvfp4` / `mxfp8-primary`): predominantly
  MXFP8 with selective demotion of low-error tensors to NVFP4 for speed and size
  (`--mixed-format-policy mx8_demote_nv4`, default `--mixed-mx8-penalty 7.6`).

## Runtime Support

CPU support includes reference quantization/dequantization, generic dot
products, AVX2 dot products on x86, and NEON dot products on Arm.

CUDA support includes dequantization, conversion, `GET_ROWS`, matrix-vector
execution (`ncols_dst = 1, 2` W8A32 Proposal A-Smem with fused gate/up/GLU/bias),
and matrix-matrix execution. Blackwell builds use native block-scaled E4M3 MMA
for MXFP8 MMQ (`ncols_dst >= 3`); other supported CUDA architectures use the
generic quantized path.

## Validation

After writing an artifact:

```bash
./build/bin/llama-quantize inspect model-mxfp8.gguf --tensors
./build/bin/llama-completion -m model-mxfp8.gguf -p "The model is"
```

Inspection should report MXFP8 tensor counts, preserve MTP/NextN metadata and
non-matrix tensors, and show an output policy consistent with the locked
recipe.
