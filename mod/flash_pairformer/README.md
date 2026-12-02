# FlashPairformer for AlphaFold 3

This add-on ports the Pallas-Triton triangle multiplication and triangle
attention kernels from Anthropic's `af3_jax` add-on at
`f4f62fa6592ae4938d49b1757bea0cfeff9f468e`. The kernel directory carries the
upstream notice. The wrapper installs the requested overrides before AF3
traces the model. It uses standard AF3 checkpoint names and tensor layouts.

Install AF3 from this worktree. In particular, a virtualenv with an editable
AF3 install from a different worktree can resolve imports to that other
worktree even when this one precedes it on `PYTHONPATH`.

Use `--mode off`, `--mode trimul`, `--mode triattn`, or `--mode both`. Pass
standard AF3 flags after `--`.

```bash
.venv/bin/python scripts/run_af3_flash_pairformer.py --mode both -- \
  --json_path=prepared.json --model_dir=models --output_dir=predictions \
  --run_data_pipeline=false --jax_backend=gpu
```

## Frozen attention replay

Use the experiment checkout containing `tests/triattn/ACCURACY_GATE.md`, its
checker, and the original frozen fixtures. Keep the checker on its own AF3
environment. Set `FLASH_WORKTREE` to this worktree's absolute path and run from
the experiment checkout.

```bash
PYTHONPATH="$FLASH_WORKTREE:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B \
  tests/triattn/verify.py --all \
  --triangle_attention_kernel=mod.flash_pairformer.replay:attention \
  --output-dir=/tmp/flash-pairformer-a100
```

For CPU diagnostics, set `JAX_PLATFORMS=cpu` and use
`mod.flash_pairformer.replay:attention_interpret`. That mode executes the
Pallas program using the interpreter, so its timing is only diagnostic.

The port's default PV path splits the FP32 softmax numerator into two BF16
parts and accumulates both products in FP32. This retains BF16 V and passed the
original gate in CPU Pallas interpretation across 30 frozen events, 1,300 row
indices and 10,400 comparisons. The unchanged upstream BF16-P path exceeded
the absolute-error limit at two theta ending rows. The port's worst per-head
relative L2 was 0.2281% across the frozen cases. Both fused modules also ran
against native AF3-initialized parameter scopes in CPU interpretation.
