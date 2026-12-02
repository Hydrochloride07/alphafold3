"""Capture native AF3 triangle-attention tensors and fit shared INT8 scales.

The capture path follows AlphaFold 3's GridSelfAttention (DeepMind, Apache-2.0).
Holdout tensors keep the native attention orientation, including for ending
nodes, where `module_output` corresponds to a column of the final module output.
"""

from contextlib import contextmanager
from functools import cached_property
import hashlib
import json
from pathlib import Path
import threading

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

from . import base


STACKS = {
    "trunk_pairformer": "trunk",
    "msa_stack": "msa",
    "template_embedding_iteration": "template",
}
DIRECTIONS = {"pair_attention1": "starting", "pair_attention2": "ending"}
PROJECTIONS = ("q_projection", "k_projection", "v_projection")
MARKER = "quant_capture_physical_layer_id"
MANIFEST = "capture_manifest.json"


def _site(scope):
    parts = scope.split("/")
    stack = next((STACKS[part] for part in parts if part in STACKS), None)
    direction = DIRECTIONS.get(parts[-1])
    return (stack, direction) if stack and direction else None


def _sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, contents):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(contents, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def _array(value):
    """Preserve native BF16 bits in a portable NPZ array."""
    value = np.asarray(value)
    if value.dtype.name == "bfloat16":
        bits = np.ascontiguousarray(value).view(np.uint16)
        if np.any((bits & np.uint16(0x7f80)) == np.uint16(0x7f80)):
            raise ValueError("nonfinite BF16 tensor in quantization capture")
        return bits, "bfloat16"
    if not np.isfinite(value).all():
        raise ValueError("nonfinite tensor in quantization capture")
    return np.ascontiguousarray(value), str(value.dtype)


def _save(path, tensors):
    arrays, types = {}, {}
    for name, value in tensors.items():
        arrays[name], types[name] = _array(value)
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    return {"file": path.name, "sha256": _sha256(path), "dtypes": types,
            "shapes": {name: list(array.shape) for name, array in arrays.items()}}


def _read(root, record):
    path = root / record["file"]
    if _sha256(path) != record["sha256"]:
        raise ValueError(f"capture hash mismatch for {path}")
    with np.load(path, allow_pickle=False) as data:
        tensors = {}
        for name, dtype in record["dtypes"].items():
            value = data[name]
            stored_dtype = "uint16" if dtype == "bfloat16" else dtype
            if value.dtype.name != stored_dtype or list(value.shape) != record["shapes"][name]:
                raise ValueError(f"capture metadata mismatch for {path}/{name}")
            tensors[name] = value.view(jnp.bfloat16) if dtype == "bfloat16" else value
        return tensors


def prepare_params(parameters):
    """Add integer leaves to the stock Haiku parameter tree consumed by layer_stack."""
    result = hk.data_structures.to_mutable_dict(parameters)
    owners = {}
    output_projections = {}
    for scope, leaves in parameters.items():
        owner, _, projection = scope.rpartition("/")
        if projection in PROJECTIONS and _site(owner):
            weights = np.asarray(leaves["weights"], dtype=jnp.bfloat16)
            if projection != "v_projection":
                weights = np.moveaxis(weights, -1, -3)
            owners.setdefault(owner, {})[projection] = weights
        elif projection == "output_projection" and _site(owner):
            output_projections[owner] = np.asarray(leaves["weights"], dtype=jnp.bfloat16)

    expected = {(stack, direction) for stack in STACKS.values() for direction in DIRECTIONS.values()}
    sites = [_site(owner) for owner in owners]
    if set(sites) != expected or len(sites) != len(expected):
        raise ValueError(f"expected one checkpoint scope per stack/direction, found {sorted(owners)}")

    layers = {}
    for owner, weights in sorted(owners.items()):
        if set(weights) != set(PROJECTIONS) or len({w.shape for w in weights.values()}) != 1:
            raise ValueError(f"incompatible Q/K/V weights for {owner}")
        shape = weights["q_projection"].shape[:-3]
        if not shape or not all(shape):
            raise ValueError(f"expected physical stacked layer axes for {owner}")
        start = len(layers)
        for layer in np.ndindex(shape):
            tensors = {name: w[layer] for name, w in weights.items()}
            if owner in output_projections:
                tensors["output_projection"] = output_projections[owner][layer]
            layers[len(layers)] = (owner, layer, shape, tensors)
        result.setdefault(owner, {})[MARKER] = np.arange(start, len(layers), dtype=np.int32).reshape(shape)
    return result, layers


class Capture:
    def __init__(self, root, *, case, mode, sample_count=64):
        if mode not in ("calibration", "holdout") or sample_count <= 0:
            raise ValueError("capture requires a valid mode and positive sample count")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if any(self.root.iterdir()):
            raise ValueError(f"capture output directory must be empty: {self.root}")
        self.case = case.upper()
        self.mode = mode
        self.sample_count = sample_count
        self.input = None
        self.layers = {}
        self.records = {}
        self.lock = threading.Lock()

    def identify_input(self, path, *, input_name):
        path = Path(path)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("name") != input_name:
            raise ValueError(f"expected AF3 input {input_name!r} in {path}")
        self.input = {"name": input_name, "sha256": _sha256(path), "model_seeds": payload["modelSeeds"]}

    def prepare(self, parameters):
        prepared, layers = prepare_params(parameters)
        if self.layers:
            raise ValueError("use one model runner per capture")
        self.layers = layers
        return prepared

    def record(self, layer_id, named_values):
        layer_id = int(np.asarray(layer_id))
        with self.lock:
            if layer_id in self.records:
                return
            owner, layer, shape, weights = self.layers[layer_id]
            if self.mode == "holdout" and layer != tuple(length // 2 for length in shape):
                return
            if self.mode == "calibration":
                weights = {name: weights[name] for name in PROJECTIONS}
            elif "output_projection" not in weights:
                raise ValueError(f"missing module output weights at {owner}")
            stem = f"layer-{layer_id:03d}"
            self.records[layer_id] = {
                "layer_id": layer_id,
                "layer": list(layer),
                "layer_shape": list(shape),
                "checkpoint_scope": owner,
                "stack": _site(owner)[0],
                "direction": _site(owner)[1],
                "weights": _save(self.root / f"{stem}-weights.npz", weights),
                "event": _save(self.root / f"{stem}-event.npz", named_values),
            }

    def finish(self):
        jax.effects_barrier()
        expected = {
            layer_id for layer_id, (_, layer, shape, _) in self.layers.items()
            if self.mode == "calibration" or layer == tuple(length // 2 for length in shape)
        }
        missing = expected - self.records.keys()
        if not expected or missing:
            raise ValueError(f"capture is incomplete for {self.case}, missing physical IDs {sorted(missing)}")
        _write_json(self.root / MANIFEST, {
            "schema_version": 1, "case": self.case, "mode": self.mode,
            "input": self.input,
            "event_selection": "first execution per physical layer; first row with the most valid keys",
            "records": [self.records[layer_id] for layer_id in sorted(expected)],
        })


def _native_class(stock, capture):
    import tokamax
    from alphafold3.model.components import haiku_modules as hm, mapping
    from alphafold3.model.network.modules import get_shard_size

    class GridSelfAttentionCapture(stock):
        def __call__(self, act, pair_mask):
            if _site(self.module_name) is None or hk.running_init():
                return super().__call__(act, pair_mask)
            layer_id = hk.get_parameter(MARKER, (), jnp.int32)
            length = act.shape[0]
            mask = pair_mask.T.astype(jnp.bool_)
            row = jnp.argmax(jnp.count_nonzero(mask, axis=-1))
            normalized = hm.LayerNorm(name="act_norm")(act)
            bias = hm.Linear(self.config.num_head, use_bias=False, name="pair_bias_projection")(normalized)
            bias = bias.transpose(2, 0, 1)[None]
            oriented = normalized.swapaxes(0, 1) if self.transpose else normalized
            chunk = get_shard_size(length, self.global_config.pair_attention_chunk_size)
            mask = mask[:, None, None, :]

            def attention(inputs, keep, indices):
                channels = inputs.shape[-1]
                heads = self.config.num_head
                assert channels % heads == 0
                depth = max(channels // heads, 16)
                shape = (heads, depth)
                q = hm.Linear(shape, transpose_weights=True, name="q_projection")(inputs)
                k = hm.Linear(shape, transpose_weights=True, name="k_projection")(inputs)
                v = hm.Linear(shape, name="v_projection")(inputs)
                pre_gate = tokamax.dot_product_attention(
                    q, k, v, mask=keep, bias=bias,
                    implementation=self.global_config.flash_attention_implementation,
                )
                gate = hm.Linear(
                    heads * depth, bias_init=1.0, initializer="zeros", transpose_weights=True,
                    name="gating_query",
                )(inputs)
                gate_values = jax.nn.sigmoid(gate)
                weighted = pre_gate.reshape(*pre_gate.shape[:-2], heads * depth)
                output = hm.Linear(
                    channels, initializer=self.global_config.final_init, name="output_projection",
                )(weighted * gate_values)

                def emit():
                    index = jnp.argmax(indices == row)
                    if capture.mode == "calibration":
                        key_mask = keep[index, 0, 0]
                        valid_count = jnp.count_nonzero(key_mask)
                        valid = jnp.nonzero(key_mask, size=length, fill_value=0)[0]
                        count = min(length, capture.sample_count)
                        ranks = jnp.arange(count) * jnp.maximum(valid_count - 1, 0) // max(count - 1, 1)
                        positions = jnp.where(valid_count, valid[ranks], jnp.arange(count))
                        tensors = {"query": q[index, positions], "key": k[index, positions],
                                   "row_index": row, "positions": positions,
                                   "valid_key_count": valid_count}
                    else:
                        def take(array):
                            return jax.lax.dynamic_slice_in_dim(array, index, 1)

                        tensors = {
                            "projection_input": take(inputs), "query": take(q), "key": take(k),
                            "value": take(v), "bias": bias, "mask": take(keep),
                            "pre_gate": take(pre_gate), "module_output": take(output),
                            "gate_values": take(gate_values),
                            "row_index": row, "scale": jnp.float32(depth ** -0.5),
                        }
                    jax.debug.callback(capture.record, layer_id, tensors, ordered=True)

                selected = jnp.any(indices == row)
                if capture.mode == "holdout":
                    representative = [
                        identifier for identifier, (_, layer, shape, _) in capture.layers.items()
                        if layer == tuple(size // 2 for size in shape)
                    ]
                    selected &= jnp.any(layer_id == jnp.asarray(representative, dtype=jnp.int32))
                jax.lax.cond(selected, emit, lambda: None)
                return output

            output = mapping.inference_subbatch(
                attention, chunk, batched_args=[oriented, mask, jnp.arange(length)], nonbatched_args=[],
            )
            return output.swapaxes(0, 1) if self.transpose else output

    return GridSelfAttentionCapture


@contextmanager
def installed(runner, capture):
    """Temporarily instrument the stock runner and preserve non-captured modules."""
    from alphafold3.model.network import modules

    stock_runner = runner.ModelRunner
    stock_grid = modules.GridSelfAttention

    class CapturingModelRunner(stock_runner):
        @cached_property
        def model_params(self):
            return capture.prepare(super().model_params)

    runner.ModelRunner = CapturingModelRunner
    modules.GridSelfAttention = _native_class(stock_grid, capture)
    try:
        yield
    finally:
        modules.GridSelfAttention = stock_grid
        runner.ModelRunner = stock_runner


def calibrate(capture_roots, *, expected_cases, output):
    """Aggregate only frozen calibration captures, verifying every physical layer."""
    captures = {}
    for root in map(Path, capture_roots):
        index_path = root / MANIFEST
        index = json.loads(index_path.read_text(encoding="utf-8"))
        case = index["case"]
        if index["schema_version"] != 1 or index["mode"] != "calibration":
            raise ValueError(f"expected a calibration capture: {index_path}")
        if case in captures:
            raise ValueError(f"duplicate calibration case: {case}")
        records = {(item["checkpoint_scope"], tuple(item["layer"])): item for item in index["records"]}
        if not records or len(records) != len(index["records"]):
            raise ValueError(f"missing or duplicate physical layer: {index_path}")
        captures[case] = (root, records)
    if set(captures) != set(expected_cases) or not expected_cases:
        raise ValueError(f"expected calibration cases {sorted(expected_cases)}, got {sorted(captures)}")

    sites = next(iter(captures.values()))[1].keys()
    if any(records.keys() != sites for _, records in captures.values()):
        raise ValueError("calibration cases have different physical layer coverage")

    scales, diagnostics, shapes = {}, {}, {}
    for site in sorted(sites):
        owner, layer = site
        weights, samples, shape = None, [], None
        for _, (root, records) in sorted(captures.items()):
            record = records[site]
            current = _read(root, record["weights"])
            if weights is None:
                weights = current
                shape = tuple(record["layer_shape"])
            elif (shape != tuple(record["layer_shape"])
                  or any(not np.array_equal(weights[name], current[name]) for name in PROJECTIONS)):
                raise ValueError(f"inconsistent checkpoint weights or layer shape at {site}")
            samples.append(_read(root, record["event"]))
        if owner in shapes and shapes[owner] != shape:
            raise ValueError(f"inconsistent stack axes for {owner}")
        shapes[owner] = shape
        for name, tensor in (("q_projection", "query"), ("k_projection", "key")):
            projected = np.concatenate([
                sample[tensor][np.unique(sample["positions"], return_index=True)[1]] for sample in samples
            ]).astype(np.float32)
            step, metrics = base.calibrate_shared(weights[name], projected)
            scope = f"{owner}/{name}"
            if scope not in scales:
                scales[scope] = np.full((*shape, *step.shape), np.nan, dtype=np.float32)
                diagnostics[scope] = []
            scales[scope][layer] = step
            diagnostics[scope].append({"layer": list(layer), "heads": metrics})
    if any(not np.isfinite(values).all() or np.any(values <= 0) for values in scales.values()):
        raise ValueError("calibration is missing physical layers or produced invalid scales")

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_json(output, {
        "schema_version": 1, "calibration_cases": sorted(captures),
        "capture_manifests": {case: _sha256(root / MANIFEST) for case, (root, _) in sorted(captures.items())},
        "scales": {scope: values.tolist() for scope, values in scales.items()},
        "diagnostics": diagnostics,
    })
