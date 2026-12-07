# A100 Grid attention autotune integration

This integration carries the measured default-bucket BF16 Grid attention table
from `grid-triangle-attention-a100` at `24978b4` and its 9Y18 validation record
from `3ac16c3`. The runtime table is
`mod/grid_triattn_a100_autotune.json`. Its recorded `prefix` and `grouped`
kernel hashes match this tree.

Use `scripts/run_af3_grid_triattn_a100.py`. Its own flags come before `--`, and
the baseline AlphaFold 3 flags come after it.

```sh
.venv/bin/python -B scripts/run_af3_grid_triattn_a100.py \
  --mode autotuned --dispatch-report autotune.json -- \
  --json_path=prepared.json --model_dir=weights --output_dir=predictions \
  --run_data_pipeline=false
```

`--mode flash` runs the same FlashPairformer adapter with stock Flash tile
selection. `--mode off` leaves AF3's original Grid attention implementation.
Table entries apply only to SM80 BF16 calls with a host-validated contiguous
token prefix. Missing entries, non-SM80 devices, non-BF16 activations, and
non-prefix masks fall back to Flash.

The following files from the experimental branch are test, benchmark, profile,
replay, scoring, or cluster-campaign assets and are intentionally absent from
this integration:

- Every `scripts/*` file except the runtime wrapper above. This includes the
  autotune search, table builder, benchmark, verification, PDB campaign,
  profile, capture, job, launcher, scoring, replay, and quantized-pipeline
  scripts.
- `mod/flash_pairformer/replay.py`, `mod/flash_pairformer/cluster_job.py`, the
  FlashPairformer README, and the quantization-only `mod/quant_pairformer`
  tree.
- `mod/grid_triattn_int4/**`, `mod/grid_triattn_a100.py`,
  `mod/grid_triattn_a100_policy.py`, `mod/grid_triattn_cudnn.py`, and
  `mod/grid_triattn_pallas8.py`, which are experiment alternatives or superseded
  kernels.
- The checked-in validation report remains at
  `mod/grid_triattn_a100_results.md` as provenance evidence.

`grid_triattn_prefix.py` and `grid_triattn_grouped.py` remain byte-identical to
the measured revisions. The runtime aliases their historical `opt_core` import
to the vendored `flash_pairformer.kernels` module.
