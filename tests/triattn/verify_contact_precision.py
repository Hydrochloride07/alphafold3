"""Use frozen AF3 events to verify the contact-routed attention kernel."""

import argparse
from pathlib import Path
import sys
from functools import partial
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import verify
from alphafold3.model.components import triangle_attention
from mod.triattn import contact_mask, contact_precision


def event_masks(event, document, raw_keep, mode):
    """Translate an intact frozen event's global fixed-node positions."""
    n, bucket = document["token_count"], document["bucket"]
    meta = event.record["metadata"]
    if (
        bucket != event.token_count
        or document["input_name"] != meta["input_name"]
        or document["baseline"]["seed"] != meta["seed"]
    ):
        raise ValueError("Frozen event and contact mask input, seed, or bucket disagree")
    indices = np.asarray(event.indices)
    expected = (indices[:, None] < n) & (np.arange(bucket)[None, :] < n)
    if not np.array_equal(raw_keep[:, 0, 0], expected):
        raise ValueError("Frozen event and contact mask token padding disagree")
    tokens = np.asarray(document["q_tokens"], dtype=bool)
    fixed = tokens[indices] if mode in ("contact-fp16", "contact-mixed") else np.zeros(indices.size, bool)
    correction = tokens if mode in ("contact-residual", "contact-mixed") else np.zeros_like(tokens)
    return fixed, correction


def make_replayer(implementation, kernel_spec):
    use_triton = contact_precision.triton_supported(jax.devices()[0])

    @partial(jax.jit, static_argnames=("scale",))
    def run(query, key, value, bias, mask, fixed, tokens, *, scale):
        q, k, v, b = (
            jax.lax.bitcast_convert_type(bits, jnp.bfloat16)
            for bits in (query, key, value, bias)
        )
        with contact_precision.route(fixed, tokens, use_triton=use_triton):
            return triangle_attention.attention(
                q, k, v, bias=b, mask=mask, scale=scale,
                implementation=implementation, kernel_spec=kernel_spec,
            )

    return run


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Remaining arguments are passed to verify.py, including --all.",
    )
    parser.add_argument("--mask", type=Path, action="append", required=True)
    parser.add_argument("--mode", choices=contact_precision.MODES[1:], default="contact-mixed")
    parser.add_argument("--output-dir", type=Path, required=True)
    args, forwarded = parser.parse_known_args(argv)
    if any(
        arg.partition("=")[0] in ("--triangle_attention_kernel", "--prepare-accuracy-baseline")
        for arg in forwarded
    ):
        parser.error("This wrapper fixes the candidate kernel and requires candidate replay")

    masks, sources = {}, {}
    for path in args.mask:
        before = contact_mask.sha256(path)
        document = contact_mask.read_mask(path)
        name = document["input_name"]
        if name in masks or name not in verify.RUNS:
            parser.error(f"Repeated or unsupported mask input {name!r}")
        masks[name] = document
        sources[name] = dict(
            path=str(path), sha256=before, input_sha256=document["input_sha256"],
            baseline=document["baseline"], structure_sha256=document["structure_sha256"],
            delta=document["delta"], q_token_count=document["q_token_count"],
            baseline_input_verified=document.get("baseline_input_verified", True),
        )
    if len({doc["delta"] for doc in masks.values()}) != 1:
        parser.error("Use the same delta for all inputs")
    if "--all" in forwarded and set(masks) != set(verify.RUNS):
        parser.error("--all requires masks for theta, beta, and demo")

    original_replay = verify.replay

    def replay(event, run):
        name = event.record["metadata"]["input_name"]
        document = masks[name]

        def routed(**inputs):
            fixed, tokens = event_masks(event, document, inputs["mask"], args.mode)
            return run(**inputs, fixed=fixed, tokens=tokens)

        return original_replay(event, routed)

    with mock.patch.object(verify, "make_replayer", make_replayer), mock.patch.object(
        verify, "replay", replay,
    ):
        status = verify.main([
            *forwarded, f"--output-dir={args.output_dir}",
            f"--triangle_attention_kernel={contact_precision.KERNEL}",
        ])
    inputs_unchanged = all(
        contact_mask.sha256(info["path"]) == info["sha256"] for info in sources.values()
    )
    contact_mask.write_json(args.output_dir / "routing.json", dict(
        mode=args.mode, masks=sources, mask_files_unchanged=inputs_unchanged,
    ))
    return int(status or not inputs_unchanged)


if __name__ == "__main__":
    raise SystemExit(main())
