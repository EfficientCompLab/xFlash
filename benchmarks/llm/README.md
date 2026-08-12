# QFlash for LLMs (journal extension)

Integer-only FlashAttention applied to LLM attention. Prefill is implemented
(`qflash/kernel_llm.py`); decode is a design analysis (below).

## Why prefill first

Prefill is compute-bound: int8 IMMA throughput and the integer softmax show up
directly in kernel time, and the integer-softmax premium shrinks as 1/(2·D) —
LLM head_dim 128 is the regime where QFlash wins. Decode is bandwidth-bound:
the win there comes almost entirely from an int8 KV cache (half the bytes),
not from integer arithmetic, so it is a different paper section.

## Prefill kernel (`qflash/kernel_llm.py`)

- **GQA, native**: `GROUP = H // H_KV` is a `tl.constexpr`; each query head
  reads its shared KV head directly (`off_hkv = off_h // GROUP`). No
  `repeat_interleave` copy, no float divide in SASS (constexpr divisor).
  Verified bitwise against the expanded-KV run.
- **Causal, aligned bands**: two-stage off-band/on-band split with band edges
  rounded to BLOCK_N, so no key block is split, skipped, or read out of
  bounds for any (BLOCK_M, BLOCK_N) — including BLOCK_N > BLOCK_M.
- **Long context, renorm-free**: the short path's `scale_release` uses 6
  guard bits (`acc<<6`), which caps `127·127·N·64 < 2^31`, i.e. N ≤ 2048.
  For N > 2048 the kernel switches (constexpr) to a 1-guard-bit release
  (`scale_release_g1`) and a matching final division, extending the range to
  N ≤ 32768 with no renormalization anywhere in the loop. Same instruction
  count as the short path; measured SQNR at 4k/8k is unchanged versus the
  renormalizing version (16.7/16.5 dB).
- **K smoothing** (default on): `softmax(q·(k − mean_k)) == softmax(q·k)`
  exactly, because `q·mean_k` is constant along the key axis. Subtracting the
  per-(batch, head, channel) mean removes the shared K component that
  inflates `k_amax`, which otherwise collapses the integer-softmax mantissa
  resolution (`sm_rscale`).
- **Calibrated scales** (`scales=(q_s, k_s, v_s)`): static scales make
  outputs batch-invariant bit-for-bit, avoid the `.item()` sync, and keep the
  forward CUDA-graph capturable. Calibration must use smoothed K.
- **Scale granularity ladder** (`granularity='tensor'|'head'|'block'`): the
  five softmax constants live in a per-(z, h) int32 table the CTA loads, so
  per-head Q/K/V scales cost nothing extra ('tensor' fills the table with one
  value and stays bitwise-identical to the scalar-constant kernel). 'block'
  additionally quantizes K per 128-token block and folds each block back onto
  the per-head grid inside the kernel with one integer rescale —
  `mulhi(qk<<1, R)`, `R = round(s_b/s_ref·2^31)` — so column-blockwise K
  scales coexist with the single-grid integer softmax. All three modes are
  integer-only at the SASS level (13 compiled variants, 0 float).

## What LLM operands exposed (fixes now in the kernels)

ViT operands are tame (amax ~4, sm_rscale ~4800); real LLM operands stress
the fixed-point design and exposed three latent issues:

1. **Integer-softmax mantissa collapse.** sm_rscale = round(1/sm_scale) is
   the number of mantissa levels of `exp2_i32`. Qwen3 L0 has k_amax 446 (a
   QK-norm gamma channel outlier), giving sm_rscale ≈ 9 — a 4-level softmax.
   K smoothing restores it (9 → 24, −5.7 → +14.7 dB).
2. **requantize int8 wrap.** The top probability maps to
   `(sm_rscale·req_M) >> 16`; the invariant `sm_rscale·req_M ≈ 127·2^16`
   holds to 0.01% at ViT scales but the integer rounding of sm_rscale ~100
   errs by up to 0.5%, crossing 127.5 → rounds to 128 → int8 wraps to −128
   (the softmax denominator goes negative; ~2.5× amplitude errors on 68% of
   rows). Fixed with a saturating `min(·, 127)`, bitwise-neutral at ViT
   scales (regression suite passes unchanged).
3. **NEG_INF vs D=128.** The masked-logit constant −2^20 is not below the
   minimum possible int logit −D·128·127 once D ≥ 128. Widened to −2^24 (and
   `exp2_i32` shift clamped to [0, 31] for defined behavior under overflow).
4. **Renormalization does not belong in the hot loop.** The first
   long-context design renormalized acc/l per iteration; even reduced to
   every 8th block it cost +30–50% at N=2048 — Triton predicates the branch
   body, so the shift + max-reduce execute every iteration, and hoisting it
   into a nested segment loop instead breaks software pipelining (worse
   still). Trading 5 guard bits of release precision for accumulator
   headroom removed the renorm entirely at no measured accuracy cost.

The causal two-stage split in the tutorial-style baselines also assumed
BLOCK_M ≥ BLOCK_N; with BLOCK_N > BLOCK_M it read K out of bounds and
double-counted the diagonal band. Fixed with the same BLOCK_N-aligned band
edges QFlash uses.

## Scripts

- `bench_llm.py` — paired speed duels at LLM geometries (qwen3 16/8/128,
  llama8b 32/8/128, llama1b 32/8/64 control), causal, B=1. Baselines get
  pre-expanded KV outside the timed region; QFlash runs native GQA.
- `acts_llm.py` — accuracy on real operands captured by intercepting
  `F.scaled_dot_product_attention` (post-RoPE, post-QK-norm) from
  Qwen3-0.6B and Llama-3.2-1B-Instruct; calibration text differs from eval
  text; SQNR + cosine vs fp32 SDPA.
- `diag_quant.py` — stage-wise error decomposition (input grid → +int8
  output grid → full integer kernel → per-head variant) plus per-head amax
  spread, against the fp16-attention ceiling.

## Results (RTX 5090)

Speed (paired duels vs the fastest tuned baseline per cell, causal, B=1;
negative = QFlash faster; wins out of 21 paired reps):

| geometry | Hq/Hkv/D | N=512 | N=1024 | N=2048 | N=4096 |
|---|---|---|---|---|---|
| qwen3   | 16/8/128 | **−10.3%** 21/21 | **−9.8%** 21/21 | **−10.3%** 21/21 | **−8.7%** 21/21 |
| llama8b | 32/8/128 | **−7.0%** 21/21 | **−10.3%** 21/21 | **−9.0%** 21/21 | **−6.6%** 21/21 |
| llama1b | 32/8/64  | +0.9% | +23.5% | +17.7% | +7.3% |
| qwen3 B=4 | 16/8/128 | **−8.6%** 21/21 | **−8.5%** 21/21 | **−8.5%** 21/21 | **−7.9%** 21/21 |

The D=64 control loses exactly as the 1/(2·head_dim) law predicts: the
integer-softmax premium per element doubles at D=64 while the fp-softmax
baseline's cost stays flat, so modern LLM geometry (D=128) is the winning
regime and small-head models are not. Native GQA and expanded-KV kernel
times are equal within noise (KV sits in L2 at these sizes); the native
path's value is skipping the repeat_interleave copy and its memory.

Accuracy on real operands (SQNR dB vs fp32 SDPA, dynamic scales; fa2 = the
fp16 attainable ceiling on those operands):

| model | layer | qflash | intfa_half | intfa_full | fa2 (fp16) |
|---|---|---|---|---|---|
| Qwen3-0.6B s2048 | L0 (sink) | **12.6** | 12.2 | 12.2 | 44.3 |
| Qwen3-0.6B s2048 | L14 | 6.8 | 12.1 | 9.8 | 12.1 |
| Qwen3-0.6B s2048 | L27 | 3.2 | 3.7 | 3.2 | 3.7 |
| Llama-3.2-1B s2048 | L0 | 15.0 | 34.7 | 16.0 | 73.4 |
| Llama-3.2-1B s2048 | L8 | 14.6 | 37.0 | 14.2 | 73.4 |
| Llama-3.2-1B s2048 | L15 | 13.7 | 35.4 | 16.0 | 73.5 |

Reading: with K smoothing, per-tensor QFlash matches per-token intfa_full
on Llama (within ~1–2 dB) and beats both int baselines at Qwen3's
outlier-heavy first layer; at Qwen3's last layer every kernel including
fp16 sits at ~3.5 dB — the operands themselves are ill-conditioned there,
so the fp16 row is the honest yardstick. Calibrated static scales track
dynamic scales within ~0.4 dB everywhere (batch-invariant deployment at no
accuracy cost). Remaining gap to intfa on mid layers is scale granularity
(per-tensor vs per-token), the identified extension.

End-to-end quality (`ppl_llm.py`): WikiText-2 test perplexity with all
prefill self-attention routed through each kernel (fa2 matching sdpa to
4 decimal places validates the routing harness):

| backend | Qwen3-0.6B | Llama-3.2-1B-Instruct |
|---|---|---|
| sdpa fp16 | 21.02 | 13.01 |
| fa2 (harness control) | 21.02 | 13.01 |
| intfa_full (per-token, fp softmax) | 20.71 | 13.13 |
| intfa_half | 21.46 | 13.02 |
| qflash tensor (dynamic) | 22.56 (+7.3%) | 13.43 (+3.2%) |
| qflash tensor (calibrated static) | 22.77 (+8.3%) | 13.48 (+3.6%) |
| qflash head | 21.10 (+0.4%) | 13.35 (+2.6%) |
| **qflash block** | **20.90 (−0.6%)** | 13.36 (+2.6%) |

The granularity ladder closes the end-to-end gap: on Qwen3, 'block' lands
*below* the fp16 baseline (quantization acting as mild regularization, as
intfa_full also shows), from +7.3% at per-tensor. Per-layer SQNR at s2048
moves 12.6→15.9 (L0), 6.8→8.7 (L14) on Qwen3 and matches or beats
per-token intfa_full on every Llama layer. Llama's residual +2.6% is not a
granularity effect (head ≈ block there) — the remaining term is the int8-P
tail truncation, the identified follow-up. Kernel cost of 'block' is
+3.1–5.2%, which keeps the tuned paired duel a clean win: −3.3% (N=2048)
and −1.7% (N=4096) vs intfa_full, 21/21. 'tensor' remains the default for
bitwise continuity with the ViT kernels; use 'block' for LLM deployment.

## Decode: design analysis

Decode attends one query token (M=1) against the KV cache.

**Thesis.** Arithmetic intensity is O(1): every generated token reads the
whole cache once. An int8 KV cache halves the bytes against fp16, so the
attainable speedup approaches 2× at large N regardless of how the arithmetic
is done. IMMA tile utilization at M=1 (15/16 of the tile idle) is irrelevant
in a bandwidth-bound kernel — integer decode is viable, but for a different
reason than prefill.

**Structure.** With M=1 there are only Z·H CTAs; occupancy requires
FlashDecoding-style split-K: partition the cache into S chunks, each chunk
produces a partial `(acc_s, l_s, m_s)`, then a combine step merges them. The
combine is a cross-CTA renormalization:

    m* = max_s m_s;   o = Σ_s α_s·acc_s / Σ_s α_s·l_s,   α_s = exp(m_s − m*)

Every piece already exists in integer form in `qflash/_math.py`: `m_s` are
integer logits in 1/sm_rscale units, `α_s` is the existing `exp2_i32` alpha
path, the weighted sums are `scale_release` (mulhi with guard bits), and the
final division is `recip_q31`. A two-kernel integer FlashDecoding is
implementable with the existing primitives; partials are int32
(4·D bytes/chunk, negligible next to the cache read).

**GQA packing.** The GROUP query heads that share a KV head can be packed
into the M dimension of the MMA tile (M=GROUP instead of 1): the cache is
read once per group instead of once per head, and tile utilization improves
by GROUP×. This falls out of the same `GROUP` constexpr used in prefill.

**Scale granularity — resolved for prefill, reusable for decode.** A
production int8 KV cache quantizes per token at append time, but per-token
K scales make the logit scale column-dependent while the single-`sm_rscale`
integer softmax assumes one uniform grid. The prefill kernel now resolves
this with per-128-token-block K scales folded back onto the per-head grid
by an in-kernel integer rescale (`granularity='block'`, see above) — the
same mechanism transfers to decode directly: quantize cache blocks at
append time and store one `R` per block. What remains open for decode is
only the block size / accuracy trade-off at cache-append granularity, plus
the int8-P tail truncation that the perplexity results identify as the last
quality term.
