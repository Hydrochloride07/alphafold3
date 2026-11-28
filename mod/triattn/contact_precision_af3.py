"""Bind contact precision routing to AF3's original attention subbatching."""

from contextlib import contextmanager
from pathlib import Path
import sys
import time

import jax.numpy as jnp
import numpy as np

from mod.triattn import contact_mask, contact_precision


def feature_layout(example):
    valid = np.asarray(example["seq_mask"])
    count = int(valid.sum())
    if not np.array_equal(valid, np.arange(len(valid)) < count):
        raise ValueError("Expected AF3 to use trailing token padding")
    output = example["empty_output_struc"].item()
    chains = np.asarray(output.chains)
    asym_ids = example["asym_id"][:count]
    if np.any(asym_ids < 1) or np.any(asym_ids > len(chains)):
        raise ValueError("AF3 token asym IDs are outside the output chain table")
    residues = example["residue_index"][:count]
    return len(valid), [[str(c), int(i)] for c, i in zip(chains[asym_ids - 1], residues)]


@contextmanager
def inference_hooks(af3, *, mode, document, report, qk_bits=8):
    from alphafold3.model.components import mapping
    from alphafold3.model.network import modules

    original_inference = af3.ModelRunner.run_inference
    original_subbatch = mapping.inference_subbatch
    active_bits = None
    use_triton = True
    dispatched = False

    def run_inference(self, example, rng_key):
        nonlocal active_bits, use_triton
        bucket, layout = feature_layout(example)
        if document is not None and (
            (bucket, layout) != (document["bucket"], document["token_residues"])
        ):
            raise ValueError("Candidate AF3 bucket or token order differs from the baseline")
        if report["inference_seconds"] and (bucket, layout) != (
            report["bucket"], report["token_residues"],
        ):
            raise ValueError("AF3 used different token layouts across seeds")
        report.update(bucket=bucket, token_residues=layout)
        use_triton = contact_precision.triton_supported(self._device)
        if mode != "baseline":
            report["kernel_backend"] = (
                "triton" if use_triton and self._device.platform == "gpu" else "xla"
            )
        active_bits = document["q_tokens"] if document is not None else [False] * bucket
        started = time.monotonic()
        try:
            return original_inference(self, example, rng_key)
        finally:
            report["inference_seconds"].append(time.monotonic() - started)
            active_bits = None

    def subbatch(module, subbatch_size, batched_args, nonbatched_args,
                 input_subbatch_dim=0, output_subbatch_dim=None):
        nonlocal dispatched
        grid = getattr(module, "__self__", None)
        if (
            not isinstance(grid, modules.GridSelfAttention)
            or grid.global_config.triangle_attention_kernel != contact_precision.KERNEL
        ):
            return original_subbatch(
                module, subbatch_size, batched_args, nonbatched_args,
                input_subbatch_dim, output_subbatch_dim,
            )
        if active_bits is None or input_subbatch_dim != 0 or len(batched_args) != 2:
            raise RuntimeError("Unexpected AF3 grid attention subbatch layout")
        act, pair_mask = batched_args
        if act.shape[:2] != (len(active_bits), len(active_bits)):
            raise ValueError("AF3 grid size differs from the routing bucket")
        bits = jnp.asarray(active_bits, dtype=jnp.bool_)
        fixed = bits if mode in ("contact-fp16", "contact-mixed") else jnp.zeros_like(bits)
        residual = bits if mode in ("contact-residual", "contact-mixed") else jnp.zeros_like(bits)

        def attend(act_chunk, mask_chunk, fixed_chunk, bias):
            nonlocal dispatched
            dispatched = True
            with contact_precision.route(fixed_chunk, residual, use_triton=use_triton, qk_bits=qk_bits):
                return module(act_chunk, mask_chunk, bias)

        # GridSelfAttention has already transposed ending activations. Its batch
        # axis is the fixed node in both directions, with the global token order.
        return original_subbatch(
            attend, subbatch_size, (act, pair_mask, fixed), nonbatched_args,
            input_subbatch_dim, output_subbatch_dim,
        )

    af3.ModelRunner.run_inference = run_inference
    mapping.inference_subbatch = subbatch
    try:
        yield
        if mode != "baseline" and not dispatched:
            raise RuntimeError("The contact precision kernel was never dispatched")
    finally:
        mapping.inference_subbatch = original_subbatch
        af3.ModelRunner.run_inference = original_inference


def run_worker(job):
    from absl import app
    import run_alphafold as af3

    mode = job["mode"]
    document = contact_mask.read_mask(job["mask"]) if job["mask"] else None
    if document is not None and document["input_sha256"] != contact_mask.sha256(job["input"]):
        raise ValueError("The contact mask was generated for a different input")
    config = job["config"]
    argv = [
        af3.__file__, f"--json_path={job['input']}", f"--model_dir={job['model_dir']}",
        f"--output_dir={job['prediction_root']}", "--run_data_pipeline=false",
        "--run_inference=true", f"--num_recycles={config['num_recycles']}",
        f"--num_diffusion_samples={config['num_diffusion_samples']}",
        f"--jax_backend={config['jax_backend']}",
        f"--flash_attention_implementation={config['flash_attention_implementation']}",
    ]
    if config["buckets"]:
        argv.append(f"--buckets={config['buckets']}")
    if mode != "baseline":
        argv.append(f"--triangle_attention_kernel={contact_precision.KERNEL}")

    def run(parsed):
        report = {"inference_seconds": []}
        with inference_hooks(af3, mode=mode, document=document, report=report,
                             qk_bits=config.get("qk_bits", 8)):
            af3.main(parsed)
        if not report["inference_seconds"]:
            raise RuntimeError("AF3 did not run any inference")
        contact_mask.write_json(Path(job["report"]), report)

    app.run(run, argv=argv)
