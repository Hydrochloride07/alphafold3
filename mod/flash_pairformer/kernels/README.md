# Vendored FlashPairformer Pallas kernels

Source: Anthropic `uplifting-biomolecular-modeling` @ `f4f62fa`, `common/opt_core/opt_core/kernels/`:
`fpf_pallas/triattn_pallas.py`, `fpf_pallas/trimul_pallas.py`, `fpf_pallas_serve.py` and `fpf_pallas/NOTICE`.
Nothing here imports the kit (`opt_core`, `tokamax`, `safe_settings`); only JAX/Pallas at call time.

## Import contract

```python
from .kernels import triattn_pallas as A, trimul_pallas as K, fpf_pallas_serve as S
```

`S` exposes the symbols `patch.py` uses: `TILE_TABLES`, `TILE_TABLES_SOURCE`, `FALLBACK_CC`, `Refusal`,
`tables_for`, `tiles_label`, `trimul_cfg`, `attn_cfg`, `required_multiple`, `kernel_n`, `head_dim`, `served_reason`
(plus `compute_capability`, `generation`, `safe_row`). A capability without its own table but inside a named generation
gets the generation-safe rows; other capabilities are the `no_tiles` refusal unless
`OPT_CORE_PALLAS_ALLOW_FALLBACK_CC=1` opts in to the `9.0` table.

## Public triangle attention

```python
A.flash_attention_bshd(q, k, v, bias, mask, *, scale=None, bq=128, bk=64, num_warps=4, num_stages=2,
                       out_dtype=None, interpret=False, pv_precision=None, real_key_len=None)
```

- `q/k/v` `[B,S,H,D]`; `bias` `[1,H,S,S]` or `[H,S,S]`; `mask` bool broadcastable to `[B,S]`.
- `scale=None` -> `1/sqrt(D)`; a caller-supplied `scale` is honored (`scale * QK^T + bias`).
- Output dtype is `out_dtype` or `q.dtype`.
- Any `S` is served: pad to `lcm(bq,bk)`, mask added keys, crop. Module-level `grid_self_attention_fused` pads a tail `N`
  to `lcm(t1,t2)`.
- Fully-masked rows return `mean(V)` over the real key axis, computed in f32; padding added by this function (or by the
  module above a smaller model `N`, via `real_key_len`) is excluded. `real_key_len` must be in `1..S`; 0 is rejected.
- `interpret=True` runs every Pallas program on the JAX interpreter (CPU validation). `interpret=False` is explicit and
  lowers to Pallas-Triton on GPU.
- `pv_precision`: `None` -> `bf16_split` (serving default); `bf16` = carried upstream P rounding (p cast to bf16, V bf16);
  `fp16` = P and V in fp16; `bf16_split` = hi+lo bf16 P, V stays bf16 (keeps the BF16 V range, no fp16 overflow).

## Triangle multiplication

`K.triangle_multiplication_fused(act, mask, p, *, equation, cfg=None, interpret=False)`; tail `N` is padded to the tile
multiple and cropped. `cfg["f32_tri"]` keeps the carried f32 contraction hand-off.

## Limitations

- Only the bf16 routes are vendored; float32 kernels, the +bias kernel variants and `pallas_glut` are not.
- CPU execution is interpreter-only; GPU execution requires JAX Pallas-Triton and a supported compute capability.
- The generation-safe rows are served directly (the upstream `safe_settings` reporting line is not reproduced).
