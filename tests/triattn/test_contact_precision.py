"""Contact geometry, frozen indices, and mixed attention numerics."""

from types import SimpleNamespace

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alphafold3.model.network import modules
from mod.triattn import contact_mask, contact_precision, contact_precision_af3
from verify_contact_precision import event_masks


def test_residue_contacts_and_chain_local_expansion():
    coords = [(0, 0, 0), (1, 0, 0), (0, 4, 0), (0, 4.5, 0), (5, 0, 0),
              (0, 4, 1), (0, 4, 0.5), (50, 0, 0), (50, 4, 0)]
    atoms = [
        ("A", 1), ("A", 2), ("B", 1), ("B", 1), ("C", 1), ("B", 2), ("B", 3),
        ("C", 2), ("C", 4),
    ]
    # Isolate exact-5 Å and directly adjacent cases as well as use them below.
    assert not contact_mask.residue_contacts([coords[0], coords[4]], [atoms[0], atoms[4]])
    assert not contact_mask.residue_contacts(coords[:2], atoms[:2])
    assert not contact_mask.residue_contacts(coords[2:4], atoms[2:4])
    p = contact_mask.residue_contacts(coords, atoms)
    assert p == set(atoms)
    layout = [("A", 1), ("A", 1), ("A", 2), ("A", 3), ("B", 1), ("B", 2),
              ("B", 3), ("B", 4), ("C", 1), ("C", 2), ("C", 4), ("L", 1)]
    polymer = {residue for residue in layout if residue[0] != "L"}
    p, q, total, p_count, q_count = contact_mask.token_masks(
        layout, polymer, {("A", 1), ("B", 3)}, delta=1, bucket=14,
    )
    assert [i for i, bit in enumerate(p) if bit] == [0, 1, 6]
    assert [i for i, bit in enumerate(q) if bit] == [0, 1, 2, 5, 6, 7]
    assert (total, p_count, q_count) == (10, 2, 5)
    empty = contact_mask.token_masks(layout, polymer, set(), delta=0, bucket=len(layout))
    assert not any(empty[1])


def _quantized(x, limit):
    peak = np.max(np.abs(x), axis=-1, keepdims=True) / limit
    scale = np.where(peak > 0, peak, 1)
    return np.rint(np.clip(x / scale, -limit, limit)) * scale


def _reference(q, k, value, bias, valid, fixed, tokens, scale, limit):
    """Explicitly form the logits, independently from the online scan."""
    length = len(q)
    if not valid.any():
        return np.broadcast_to(value.mean(axis=0), value.shape)
    if fixed:
        logits = q.astype(np.float16).astype(np.float32) @ k.astype(np.float16).astype(np.float32).T
    else:
        key = k - k[valid].mean(axis=0)
        key_main = _quantized(key, limit)
        key_residual = _quantized(key - key_main, limit)
        logits = np.empty((length, length), np.float32)
        for start in range(0, length, min(length, 128)):
            tile = min(length, 128)
            stop = min(length, start + tile)
            query = q[start:stop]
            mean = query.sum(axis=0) / tile
            centered = query - mean
            main = _quantized(centered, limit)
            residual = _quantized(centered - main, limit)
            logits[start:stop] = (
                main @ key_main.T
                + (residual @ key_main.T) * tokens[start:stop, None]
                + (main @ key_residual.T) * tokens[None, :]
                + mean @ key.T
            )
    logits = np.where(valid, logits * scale + bias, -np.inf)
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    # Online rescaling precedes FP16 rounding tile by tile. A final dense
    # normalization is sufficient for a closely matching independent reference.
    return (
        weights.astype(np.float16).astype(np.float32)
        @ value.astype(np.float16).astype(np.float32)
    ) / weights.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize(
    ("length", "interpret", "use_triton"),
    [(16, False, True), (16, True, True), (137, False, True), (137, False, False)],
)
@pytest.mark.parametrize("selection", ["none", "sparse", "all"])
@pytest.mark.parametrize("qk_bits", [4, 8])
def test_tiled_routes_match_explicit_reference(length, interpret, use_triton, selection, qk_bits):
    rng = np.random.default_rng(44)
    q, k, v = (rng.normal(size=(3, length, 1, 32)).astype(np.float32) for _ in range(3))
    bias = rng.normal(size=(1, 1, length, length)).astype(np.float32)
    valid = np.arange(length)[None, :] < np.array([[length], [length - 3], [0]])
    fixed = np.array([True, False, False])
    tokens = {
        "none": np.zeros(length, bool),
        "sparse": np.arange(length) % 5 == 0,
        "all": np.ones(length, bool),
    }[selection]
    scale = 32**-0.5
    fn = jax.jit(
        contact_precision.mixed_attention, static_argnames=("interpret", "scale", "use_triton", "qk_bits"),
    )
    actual = fn(
        query=q, key=k, value=v, bias=bias, mask=valid[:, None, None, :],
        scale=scale, fixed_fp16=fixed, residual_tokens=tokens, interpret=interpret,
        use_triton=use_triton, qk_bits=qk_bits,
    )
    expected = np.stack([
        _reference(q[i, :, 0], k[i, :, 0], v[i, :, 0], bias[0, 0], valid[i],
                   fixed[i], tokens, scale, {4: 7, 8: 127}[qk_bits])
        for i in range(3)
    ])
    tolerance = 3e-5 if length == 16 else 8e-4
    np.testing.assert_allclose(actual[:, :, 0], expected, atol=tolerance, rtol=tolerance)
    assert actual.shape == q.shape and actual.dtype == np.float32


def test_frozen_demo_routes_sampled_global_i():
    event = SimpleNamespace(
        token_count=8, indices=(5,),
        record={"metadata": {"input_name": "demo", "seed": 1, "chunk_start": 4}},
    )
    document = dict(
        input_name="demo", baseline={"seed": 1}, bucket=8, token_count=7,
        q_tokens=[False, False, False, False, False, True, False, False],
    )
    keep = (np.arange(8) < 7)[None, None, None]
    fixed, residual = event_masks(event, document, keep, "contact-mixed")
    np.testing.assert_array_equal(fixed, [True])
    np.testing.assert_array_equal(residual, document["q_tokens"])
    with pytest.raises(ValueError, match="padding"):
        event_masks(event, document, np.ones_like(keep), "contact-mixed")


def test_triton_lowering_with_dynamic_routing():
    def run(query, bias, mask, fixed, tokens):
        return contact_precision.mixed_attention(
            query=query, key=query, value=query, bias=bias, mask=mask,
            scale=32**-0.5, fixed_fp16=fixed, residual_tokens=tokens,
        )

    spec = jax.ShapeDtypeStruct
    lowered = jax.jit(run).trace(
        spec((1, 2560, 4, 32), jnp.bfloat16), spec((1, 4, 2560, 2560), jnp.bfloat16),
        spec((1, 1, 1, 2560), bool), spec((1,), bool), spec((2560,), bool),
    ).lower(lowering_platforms=("cuda",))
    assert "@__gpu$xla.gpu.triton" in lowered.as_text()


def test_haiku_shards_fixed_nodes_in_both_directions(monkeypatch):
    class Runner:
        _device = SimpleNamespace(platform="gpu", compute_capability="7.5")

        def run_inference(self, example, rng_key):
            return apply(weights, None, example["act"])

    head_dim, length = 16, 5
    token_map = [["A", i] for i in range(1, length + 1)]
    q_mask = [False, True, False, False, True]
    globals_ = SimpleNamespace(
        flash_attention_implementation="xla",
        triangle_attention_kernel=contact_precision.KERNEL,
        pair_attention_chunk_size=((None, 2),),
        final_init="linear",
    )

    def attention(*, query, key, value, bias, mask, scale, fixed_fp16, residual_tokens, use_triton, qk_bits):
        del key, value, bias, mask, scale, use_triton, qk_bits
        # Trace-time-independent assertion of each chunk's global routing.
        jax.debug.callback(np.testing.assert_array_equal, residual_tokens, np.array(q_mask))
        tags = jnp.where(fixed_fp16, 1.0, -1.0)[:, None, None, None]
        return jnp.broadcast_to(tags, query.shape)

    monkeypatch.setattr(contact_precision, "mixed_attention", attention)

    def run(act):
        mask = jnp.ones((length, length), bool)
        return tuple(
            modules.GridSelfAttention(
                modules.GridSelfAttention.Config(num_head=1), globals_,
                transpose=direction, name="pair_attention",
            )(act, mask)
            for direction in (False, True)
        )

    transformed = hk.transform(run)
    act = jnp.zeros((length, length, head_dim), jnp.float32)
    with contact_precision.route(jnp.array(q_mask), jnp.array(q_mask)):
        weights = transformed.init(jax.random.PRNGKey(7), act)
    apply = jax.jit(transformed.apply)
    report = {"inference_seconds": []}
    fake_af3 = SimpleNamespace(ModelRunner=Runner)
    feature_example = dict(
        act=act, seq_mask=np.ones(length, dtype=bool),
        empty_output_struc=np.asarray(SimpleNamespace(chains=["A"]), dtype=object),
        asym_id=np.ones(length, dtype=int), residue_index=np.arange(1, length + 1),
    )
    document = dict(bucket=length, token_residues=token_map, q_tokens=q_mask)
    with contact_precision_af3.inference_hooks(
        fake_af3, mode="contact-mixed", document=document, report=report,
    ):
        starting, ending = Runner().run_inference(feature_example, None)
    for actual in (starting, ending.transpose(1, 0, 2)):
        assert np.linalg.norm(actual[0, 0]) > 0
        np.testing.assert_allclose(actual[1], -actual[0])
        np.testing.assert_allclose(actual[4], actual[1])
    assert report["bucket"] == length
    assert report["kernel_backend"] == "xla"
