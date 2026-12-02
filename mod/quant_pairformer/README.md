# Pairformer INT8 ablations

The wrapper quantizes Q/K projection weights and activations in the trunk, MSA,
and template stacks. The confidence stack uses Flash BF16. Install the target
AF3 worktree before running the wrapper.

| Option | Effect |
| --- | --- |
| `--mode independent --group-size 16` | Weight scale per head/group and output scale per token/head/group |
| `--mode independent --group-size 0` | Independent scales with one group per head |
| `--mode shared --calibration shared.json` | Per physical layer and head, each projection uses the same scale for its weights and output |
| `--stage base` | JAX reference |
| `--stage fused` | SM80 Pallas-Triton projection, online attention and Flash epilogue |

Both implementations use one signed INT8 representation and INT32 dots.
The projection epilogue multiplies its integer accumulator by the ratio of
steps and rounds to INT8. No floating Q/K projection is stored. The attention
uses the product of the Q and K steps in logits. V, softmax, PV and gates use
the floating-point path.

```bash
.venv/bin/python -B scripts/run_af3_quant_pairformer.py \
  --mode independent --group-size 16 --stage fused \
  --dispatch-report=dispatch.json --runtime-records -- \
  --json_path=prepared.json --model_dir=models --output_dir=predictions \
  --run_data_pipeline=false --jax_backend=gpu
```

## Frozen QK gate

The [Flash instructions](../flash_pairformer/README.md) describe the old
fixture and harness checkout. Run its full `--all` verification with one of
the following plugins and keep the output directory even if the old BF16
gate exits nonzero.

- `mod.quant_pairformer.replay:attention` for whole-head INT8 QK.
- `mod.quant_pairformer.replay:attention_group16` for grouped INT8 QK.
- `mod.quant_pairformer.replay:attention_group16_fused` for A100 grouped INT8 QK.
- `mod.quant_pairformer.replay:attention_group16_interpret` for CPU Pallas interpretation.

Then run the INT8 gate on the verifier's output.

```bash
python3 -B scripts/verify_quant_pairformer.py --replay-dir=/tmp/quant-frozen
```

The INT8 gate checks 30 events, 1,300 indices and 10,400 CPU FP64 error
records. The hard limit on effective-key rows is 4% relative L2 per i/head.
Those rows report maximum absolute error. All-masked rows retain the original
relative and absolute limits. The fixtures start after Q/K projection, so this
gate isolates the QK stage.

## PDB captures and end-to-end gate

`scripts/cohort_manifest.json` pins 12 protein-only biological assemblies and
their raw mmCIF hashes. `scripts/prepare_quant_pairformer_cohort.py` generates
the AF3 sequence inputs and verifies 2 calibration and 2 holdout cases in each
token stratum. Run AF3's data pipeline on these JSON inputs to generate the
features used by capture and inference.

Use `scripts/capture_quant_pairformer.py --mode calibration|holdout --case ID
--output-dir CAPTURE -- [AF3 flags]` for each case. Use the six calibration
capture paths with `--calibrate --captures CAPTURE ... --output shared.json`.
The six holdout captures are the input to `scripts/verify_quant_pairformer_joint.py`
with `--mode`, `--stage`, `--captures` and `--output`. It replays projections and
attention against FP64 and compares gated module outputs with the native tap.

Use 10 recycles and 5 diffusion samples for each of seeds 1–3, with matched input,
checkpoint and bucket between native, Flash, shared and independent modes. Run
additional native seeds 4–6 for the control envelope.
`scripts/verify_quant_pairformer_e2e.py --runs-root RUNS --require-dispatch
--out REPORT` checks ranking score, mean atom pLDDT and C-alpha RMSD against
that envelope. Store the runtime report for each quantized seed under the
case/variant directory at `dispatch/seed-N.json`.

## Benchmark

Run `scripts/bench_quant_pairformer.py` once per token count, direction and
variant, with `--tokens`, `--direction`, `--variant` and `--output-json`. It
reports compilation, warm synchronized latency, offline packing and memory.
The workload is one full synthetic AF3 attention module. Use `ncu` and `nsys`
on separate runs to keep instrumentation outside the latency sample.

## Validation to date

The independent-scale QK ablations passed the 4% frozen gate on CPU in all
30 events. The maximum per-i/head relative L2 was 3.23% for whole-head scales
and 3.66% for 16-channel groups. The grouped Pallas interpretation gave 3.66%
as well. Both scale modes exercised all six selected stack/direction sites and
left the confidence stack on Flash in a synthetic Haiku layer-stack test.

Offline SM80 Triton compilation and `ptxas` assembly succeeded for 24 kernel
artifacts across the N=128/512/2560 configurations. Both integer stages emitted
signed INT8 MMA. The deployed project's A100 was occupied during the initial
submission, so GPU latency and the real-checkpoint joint and end-to-end gates
remain pending.
