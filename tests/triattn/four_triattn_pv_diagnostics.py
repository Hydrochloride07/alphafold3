"""Report value scale, online probability row sums and BF16 writeback effects."""

import json
from pathlib import Path

import jax
import ml_dtypes
import numpy as np

import verify
from four_triattn_bias import write_csv
from four_triattn_online import arrays
from four_triattn_rank import chosen_indices, sample_count, source_row
from mod.triattn import centered_pv as kernel
from mod.triattn import sageattention2pp as base


def scale_stats(v, keep):
  center = v[keep].mean(axis=0)
  valid_values = np.where(keep[:, None], v, 0.)
  centered = np.where(keep[:, None], v - center, 0.)
  power = np.square(valid_values, dtype=np.float64).sum(axis=0)
  shared = np.divide(keep.sum() * np.square(center, dtype=np.float64), power,
                     where=power > 0, out=np.zeros_like(power))
  before = np.abs(valid_values.reshape(-1, base._KEY_TILE, v.shape[-1])).max(axis=1)
  after = np.abs(centered.reshape(-1, base._KEY_TILE, v.shape[-1])).max(axis=1)
  v_scale = lambda maximum: np.where(maximum > 0, maximum / np.float32(base._VALUE_RANGE), 1.)
  return shared, before, after, v_scale(before), v_scale(after)


def probability_row_sum(q, k, bias, keep, scale):
  centered = np.where(keep[:, None], k - k[keep].mean(axis=0), np.float32(0.))
  result = np.empty(len(q), np.float32)
  q_tile = min(len(q), base._QUERY_TILE)
  k_tile = base._KEY_TILE
  for start in range(0, len(q), q_tile):
    query = q[start:start + q_tile]
    mean = query.mean(axis=0, keepdims=True)
    residual = query - mean
    mx = np.full(len(query), -np.inf, dtype=np.float32)
    normalizer = np.zeros(len(query), np.float32)
    quant_sum = np.zeros(len(query), np.float32)
    for key_start in range(0, len(keep), k_tile):
      sl = slice(key_start, key_start + k_tile)
      valid = keep[sl]
      if not valid.any():
        continue
      keys = centered[sl].T
      logits = ((residual @ keys) + (mean @ keys)) * np.float32(scale) + bias[start:start + len(query), sl]
      logits[:, ~valid] = -np.inf
      next_max = np.maximum(mx, logits.max(axis=1))
      carry = np.exp(mx - next_max)
      weights = np.exp(logits - next_max[:, None])
      limit = np.float32(base._PROBABILITY_RANGE)
      p_scale = weights.max() / limit
      stored = np.clip(weights / p_scale, -limit, limit).astype(ml_dtypes.float8_e4m3fn)
      recovered = stored.astype(np.float32) * p_scale
      normalizer = normalizer * carry + weights.sum(axis=1)
      quant_sum = quant_sum * carry + recovered.sum(axis=1)
      mx = next_max
    result[start:start + len(query)] = quant_sum / normalizer - 1
  return result


@jax.jit(static_argnames=('scale', 'config'))
def prewrite(query, key, value, bias, mask, *, scale, config):
  return kernel.apply(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      config=config, cast_output=False,
  )


def analyze(args):
  output = args.output_dir
  arrays_dir = output / 'scale-data'
  arrays_dir.mkdir(parents=True, exist_ok=False)
  directions = (args.direction,) if args.direction else tuple(verify.DIRECTIONS)
  inputs = (args.input,) if args.input else tuple(verify.RUNS)
  events, _ = verify.discover(args.capture_root, inputs, directions)
  configs = {
      f'{accumulator}-c{int(center)}-p{int(p)}-v{int(v)}': kernel.Config(center, p, v, accumulator)
      for accumulator in ('fp16', 'fp32') for center in (False, True)
      for p, v in ((False, False), (True, True))
  }
  sources, summary, errors = [], [], []
  for event in events:
    raw = verify.load_event(event)
    meta = event.record['metadata']
    valid = raw['mask'][:, 0, 0]
    subset = chosen_indices(valid.any(axis=1), args.sample)
    sources.append(source_row(event, subset, 'PV diagnostics'))
    if not len(subset):
      continue
    sampled_raw = {name: arr if name == 'bias' else arr[subset] for name, arr in raw.items()}
    q, k, v, bias = [verify.decode_bfloat16(sampled_raw[n]) for n in (*verify.QKV, 'bias')]
    kernel_inputs = arrays(sampled_raw)
    precision_outputs = {
        label: np.asarray(prewrite(**kernel_inputs, scale=meta['scale'], config=config))
        for label, config in configs.items()
    }
    measurements = {key: [] for key in ('shared_energy', 'absmax_before', 'absmax_after',
                                         'scale_before', 'scale_after', 'row_sum_deviation')}
    for sample_index, local in enumerate(subset):
      keep = valid[local]
      active_tiles = keep.reshape(-1, base._KEY_TILE).any(axis=1)
      for head in range(4):
        at = sample_index, slice(None), head
        shared, before, after, scale_before, scale_after = scale_stats(v[at], keep)
        p_deviation = probability_row_sum(q[at], k[at], bias[0, head], keep, meta['scale'])
        vals = (shared, before, after, scale_before, scale_after, p_deviation)
        for key, data in zip(measurements, vals, strict=True):
          measurements[key].append(data)
        eligible = active_tiles[:, None] & (before > 0)
        ratio = after[eligible] / before[eligible]
        common = dict(input=meta['input_name'], direction=meta['direction'],
                      i=event.indices[local], head=head, event=event.path.name)
        summary.append(dict(
            **common, mean_shared_channel_energy=float(shared.mean()),
            v_absmax_ratio_p50=float(np.median(ratio)) if ratio.size else None,
            v_absmax_ratio_p95=float(np.percentile(ratio, 95)) if ratio.size else None,
            v_worse_scale_channels=int((active_tiles[:, None] & (after > before)).sum()),
            active_v_tile_channels=int(active_tiles.sum() * before.shape[1]),
            p_row_sum_signed_mean=float(p_deviation.mean(dtype=np.float64)),
            p_row_sum_abs_p95=float(np.percentile(np.abs(p_deviation), 95)),
            p_row_sum_abs_max=float(np.abs(p_deviation).max()),
        ))
        reference = verify.reference_head(q[at], k[at], v[at], bias[0, head], keep, meta['scale'])
        for label, candidate in precision_outputs.items():
          x = candidate[at]
          y = x.astype(ml_dtypes.bfloat16).astype(np.float32)
          errors.append(dict(
              **common, cell=label,
              pre_bf16_relative_l2=verify.metrics(reference, x)['relative_l2'],
              bf16_rounding_relative_l2=verify.metrics(x, y)['relative_l2'],
              **verify.metrics(reference, y),
          ))
    np.savez_compressed(arrays_dir / event.path.name,
                        indices=np.asarray(event.indices)[subset], heads=np.arange(4),
                        **{key: np.stack(data).reshape(len(subset), 4, *data[0].shape)
                           for key, data in measurements.items()})
    print(f'{event.path.name}: {len(subset)} outer rows', flush=True)
  write_csv(output / 'scale-and-p-mass.csv', summary)
  write_csv(output / 'writeback.csv', errors)
  (output / 'diagnostic-sources.json').write_text(json.dumps(sources, indent=2) + '\n')
  return 0


def register(commands):
  parser = commands.add_parser('pv-diagnostics', help='measure P row sums and V scale on a frozen sample')
  parser.add_argument('--input', choices=tuple(verify.RUNS))
  parser.add_argument('--direction', choices=tuple(verify.DIRECTIONS))
  parser.add_argument('--sample', type=sample_count, default=1)
  parser.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.set_defaults(action=analyze)
