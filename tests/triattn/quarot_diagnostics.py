#!/usr/bin/env python3
"""Paired activation and query diagnostics for QuaRot triangle attention."""

import argparse
from collections import defaultdict
import csv
from functools import partial
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import verify

from mod.triattn import sageattention2pp as base
from mod.triattn import sageattention2pp_qk_quarot as kernel


COMPENSATIONS = ('both', 'k', 'q', 'none')
ROTATIONS = ('identity', 'hadamard')
TRACE_METRICS = (
    'centered_logit_rmse', 'probability_l1', 'exact_pv_relative_l2',
    'output_relative_l2', 'output_max_abs',
)
SAMPLE_I = 3
SAMPLE_QUERY = 4
HEADS = 4
CHANNELS = 32


def _token_metrics(x):
  ((quantized, scale),) = kernel.quantize_centered(x, None, 1)
  reconstructed = quantized.astype(jnp.float32) * scale
  return jnp.stack((
      jnp.max(jnp.abs(x), axis=-1),
      jnp.sqrt(jnp.mean(jnp.square(x), axis=-1)),
      scale[..., 0],
      jnp.mean(jnp.square(x - reconstructed), axis=-1),
  ), axis=-1)


@jax.jit
def _activation_metrics(query, key, keep, matrices):
  length, channels = query.shape[-2:]
  query_tile = min(length, base._QUERY_TILE)
  query_pad = -length % query_tile
  key_pad = -length % base._KEY_TILE
  query = jnp.pad(query, ((0, 0), (0, 0), (0, query_pad), (0, 0)))
  key = jnp.pad(key, ((0, 0), (0, 0), (0, key_pad), (0, 0)))
  keep = jnp.pad(keep, ((0, 0), (0, key_pad)))

  def heads_for_i(q, k, valid):
    def one_head(q, k, matrix):
      q, _ = jax.vmap(kernel.center_query)(q.reshape(-1, query_tile, channels))
      q = q.reshape(-1, channels)[:length]
      k = kernel.center_key(k, valid)[:length]
      return jnp.stack([
          jnp.stack([_token_metrics(x), _token_metrics(kernel.rotate_centered(x, matrix))])
          for x in (q, k)
      ])

    return jax.vmap(one_head)(q, k, matrices)

  return jax.vmap(heads_for_i)(query, key, keep)


def _matrix_row(context, metrics, positions):
  peaks = metrics[:, :, 0].astype(np.float64)
  rms = metrics[:, :, 1].astype(np.float64)
  matrix_rms = np.sqrt(np.mean(rms ** 2, axis=1))
  if np.any(matrix_rms == 0):
    if np.any(matrix_rms != 0):
      raise ValueError('Rotation changed a zero matrix into a nonzero matrix')
    return dict(
        **context, valid_tokens=len(positions), zero_tokens=len(positions),
        row_norm_bound=None, top_1pct_energy_fraction=None, max_row_rms_drift=None,
        identity_peak_rms=None, identity_peak_token=None, identity_peak_norm_rank=None,
        hadamard_peak_rms=None, hadamard_peak_token=None, hadamard_peak_norm_rank=None,
        identity_ratio_to_bound=None, hadamard_ratio_to_bound=None,
    )
  bound = rms[0].max() / matrix_rms[0]
  top_count = max(1, (len(positions) + 99) // 100)
  top_energy = np.square(np.sort(rms[0])[-top_count:]).sum() / np.square(rms[0]).sum()
  converted = {
      'valid_tokens': len(positions),
      'zero_tokens': int(np.count_nonzero(rms[0] == 0)),
      'row_norm_bound': float(bound),
      'top_1pct_energy_fraction': float(top_energy),
      'max_row_rms_drift': float(np.max(np.abs(rms[0] - rms[1]))),
  }
  for index, rotation in enumerate(ROTATIONS):
    peak_row = np.argmax(peaks[index])
    peak_rms = peaks[index, peak_row] / matrix_rms[index]
    converted.update({
        f'{rotation}_peak_rms': float(peak_rms),
        f'{rotation}_peak_token': int(positions[peak_row]),
        f'{rotation}_peak_norm_rank': float(np.mean(rms[0] <= rms[0, peak_row])),
        f'{rotation}_ratio_to_bound': float(peak_rms / bound),
    })
  return dict(**context, **converted)


def _collect_activations(event, raw, active, matrices, tokens, matrix_rows, *, batch_size):
  meta = event.record['metadata']
  for begin in range(0, len(active), batch_size):
    local = active[begin:begin + batch_size]
    keep = raw['mask'][local, 0, 0]
    q, k = [verify.decode_bfloat16(raw[name][local]).transpose(0, 2, 1, 3)
            for name in ('query', 'key')]
    stats = np.asarray(_activation_metrics(q, k, keep, matrices))
    if not np.isfinite(stats).all():
      raise ValueError(f'Nonfinite activation metrics in {event.path.name}')
    for offset, batch_index in enumerate(local):
      positions = np.flatnonzero(keep[offset])
      for head in range(HEADS):
        for operand_index, operand in enumerate(('Q', 'K')):
          key = (meta['input_name'], meta['direction'], head, operand)
          context = dict(zip(('input', 'direction', 'head', 'operand'), key, strict=True))
          # Use masks only after FP32 centering/rotation/quantization.
          metrics = stats[offset, head, operand_index][:, positions]
          tokens[key].append(metrics)
          matrix_rows.append(_matrix_row(
              dict(**context, source_event=event.path.name, i=event.indices[batch_index]),
              metrics, positions,
          ))


@partial(jax.jit, static_argnames=('scale', 'compensation'))
def _trace_tile(query, key, value, bias, keep, rows, matrices, *, scale, compensation):
  key_tile = base._KEY_TILE
  q_components, k_components = kernel.qk_components(compensation)
  keep_tiled = keep.reshape(-1, key_tile)

  def one_head(q, k, v, b, matrix=None):
    q_centered, q_mean = kernel.center_query(q)
    k_centered = kernel.center_key(k, keep).reshape(-1, key_tile, k.shape[-1])
    q_terms = jax.tree.map(
        lambda term: term[rows], kernel.quantize_centered(q_centered, matrix, q_components),
    )
    k_terms = kernel.quantize_centered(k_centered, matrix, k_components)

    def score(k_terms, centered, bias_tile, valid):
      return kernel.logit_tile(
          q_terms, k_terms, q_mean, centered, bias_tile, valid,
          scale=scale, compensation=compensation,
      )

    sampled_bias = b[rows].reshape(len(rows), -1, key_tile).transpose(1, 0, 2)
    scores = jax.vmap(score)(k_terms, k_centered, sampled_bias, keep_tiled)
    scores = scores.transpose(1, 0, 2).reshape(len(rows), -1)
    replayed = kernel._attention_head(
        q, k, v, b, keep, scale=scale, matrix=matrix, compensation=compensation,
    )[rows].astype(jnp.bfloat16).astype(jnp.float32)
    return scores, replayed

  if matrices is None:
    return jax.vmap(one_head)(query, key, value, bias)
  return jax.vmap(one_head)(query, key, value, bias, matrices)


def _sample_evenly(positions, maximum):
  return positions[np.linspace(0, len(positions) - 1, min(maximum, len(positions)), dtype=int)]


def _probability(logits):
  weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
  return weights / weights.sum(axis=-1, keepdims=True)


def _relative_l2(error, reference_norm):
  error_norm = float(np.linalg.norm(error))
  return error_norm / reference_norm if reference_norm else (None if error_norm else 0.0)


def _trace_metrics(logits, output, reference_logits, reference_p, reference_output, value):
  error = logits - reference_logits
  error -= error.mean(axis=-1, keepdims=True)
  p = _probability(logits)
  exact_pv_error = p @ value - reference_output
  output_error = output - reference_output
  return [
      dict(
          centered_logit_rmse=float(np.sqrt(np.mean(np.square(row)))),
          probability_l1=float(np.abs(actual_p - expected_p).sum()),
          exact_pv_relative_l2=_relative_l2(exact_error, norm),
          output_relative_l2=_relative_l2(out_error, norm),
          output_max_abs=float(np.abs(out_error).max()),
      )
      for row, actual_p, expected_p, exact_error, out_error, norm in zip(
          error, p, reference_p, exact_pv_error, output_error,
          np.linalg.norm(reference_output, axis=-1), strict=True,
      )
  ]


def _trace_i(event, raw, batch_index, matrices):
  meta = event.record['metadata']
  keep = raw['mask'][batch_index, 0, 0]
  positions = np.flatnonzero(keep)
  selected = _sample_evenly(positions, SAMPLE_QUERY)
  scale = float(meta['scale'])
  length = event.token_count
  query_tile = min(length, base._QUERY_TILE)
  q_pad = -length % query_tile
  k_pad = -length % base._KEY_TILE
  key, value = [
      np.pad(verify.decode_bfloat16(raw[name][batch_index]).transpose(1, 0, 2),
             ((0, 0), (0, k_pad), (0, 0)))
      for name in ('key', 'value')
  ]
  q = np.pad(verify.decode_bfloat16(raw['query'][batch_index]).transpose(1, 0, 2),
             ((0, 0), (0, q_pad), (0, 0)))
  valid = np.pad(keep, (0, k_pad))
  exact_key = key[:, valid].astype(np.float64)
  exact_value = value[:, valid].astype(np.float64)
  for block in np.unique(selected // query_tile):
    start = block * query_tile
    sample_queries = selected[selected // query_tile == block]
    count = len(sample_queries)
    # Pad the gather to a fixed shape so tracing compiles once per input length.
    sample_rows = np.pad(sample_queries - start, (0, SAMPLE_QUERY - count), mode='edge')
    tile = q[:, start:start + query_tile]
    bias = np.pad(
        verify.decode_bfloat16(raw['bias'][0, :, start:start + query_tile, :]),
        ((0, 0), (0, max(start + query_tile - length, 0)), (0, k_pad)),
    )
    reference_logits = (q[:, sample_queries].astype(np.float64)
                        @ exact_key.transpose(0, 2, 1)) * scale
    reference_logits += bias[:, sample_rows[:count]][:, :, valid]
    reference_p = _probability(reference_logits)
    reference_output = reference_p @ exact_value
    for compensation in COMPENSATIONS:
      pair = []
      for rotation in (None, matrices):
        logits, result = [
            np.asarray(x) for x in _trace_tile(
                tile, key, value, bias, valid, sample_rows, rotation,
                scale=scale, compensation=compensation,
            )
        ]
        logits = logits[:, :count, valid].astype(np.float64)
        if not (np.isfinite(logits).all() and np.isfinite(result).all()):
          raise ValueError(f'Nonfinite traced replay in {event.path.name}')
        pair.append([
            _trace_metrics(logit, out, expected_logit, expected_p, expected_out, v)
            for logit, out, expected_logit, expected_p, expected_out, v in zip(
                logits, result[:, :count], reference_logits, reference_p, reference_output,
                exact_value, strict=True,
            )
        ])
      yield from _paired_trace_rows(
          event, batch_index, sample_queries, compensation, pair, len(positions),
      )


def _paired_trace_rows(event, batch_index, sample_queries, compensation, pair, key_count):
  meta = event.record['metadata']
  for head, (identity, hadamard) in enumerate(zip(*pair, strict=True)):
    for query, before, after in zip(sample_queries, identity, hadamard, strict=True):
      fields = {}
      for metric in TRACE_METRICS:
        fields[f'identity_{metric}'] = before[metric]
        fields[f'hadamard_{metric}'] = after[metric]
        fields[f'delta_{metric}'] = (
            after[metric] - before[metric]
            if after[metric] is not None and before[metric] is not None else None
        )
      yield dict(
          input=meta['input_name'], direction=meta['direction'], source_event=event.path.name,
          i=event.indices[batch_index], query=int(query), head=head, key_count=key_count,
          compensation=compensation, **fields,
      )


def _csv(path, rows):
  if not rows:
    raise ValueError(f'No rows for {path}')
  with path.open('x', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def _quantiles(metric, values):
  array = np.asarray(values, dtype=np.float64)
  results = np.quantile(array, (0.5, 0.95, 1)) if array.size else (None,) * 3
  return dict(zip((f'{metric}_{stat}' for stat in ('median', 'p95', 'max')), results, strict=True))


def _token_summary(tokens):
  fields = ('input', 'direction', 'head', 'operand')
  for key, groups in sorted(tokens.items()):
    for index, rotation in enumerate(ROTATIONS):
      metrics = np.concatenate([group[index] for group in groups], axis=0)
      peak, rms, scale, mse = metrics.T
      nonzero = rms > 0
      yield dict(
          zip(fields, key, strict=True), rotation=rotation, tokens=len(peak),
          zero_tokens=int(np.count_nonzero(~nonzero)),
          **_quantiles('peak_rms', peak[nonzero] / rms[nonzero]),
          **_quantiles('int8_scale', scale),
          **_quantiles('reconstruction_mse', mse),
          reconstruction_mse_mean=float(mse.mean(dtype=np.float64)),
      )


def _group_rows(rows, fields):
  groups = defaultdict(list)
  for row in rows:
    groups[tuple(row[field] for field in fields)].append(row)
  return sorted(groups.items())


def _matrix_summary(rows):
  fields = ('input', 'direction', 'head', 'operand')
  metrics = (
      'row_norm_bound', 'top_1pct_energy_fraction', 'max_row_rms_drift',
      'identity_peak_rms', 'hadamard_peak_rms', 'identity_ratio_to_bound',
      'hadamard_ratio_to_bound', 'identity_peak_norm_rank', 'hadamard_peak_norm_rank',
  )
  for key, group in _group_rows(rows, fields):
    stats = {}
    for metric in metrics:
      stats.update(_quantiles(metric, [row[metric] for row in group if row[metric] is not None]))
    yield dict(
        zip(fields, key, strict=True), matrices=len(group),
        zero_matrices=sum(row['row_norm_bound'] is None for row in group),
        zero_tokens=sum(row['zero_tokens'] for row in group), **stats,
    )


def _trace_summary(rows):
  fields = ('input', 'direction', 'compensation')
  all_groups = [(('ALL', 'ALL', compensation), group)
                for (compensation,), group in _group_rows(rows, ('compensation',))]
  summaries, extremes = [], []
  for key, group in all_groups + _group_rows(rows, fields):
    context = dict(zip(fields, key, strict=True))
    for metric in TRACE_METRICS:
      delta = f'delta_{metric}'
      eligible = [row for row in group if row[delta] is not None]
      change = [row[delta] for row in eligible]
      improved = [row for row in eligible if row[delta] < 0]
      worsened = [row for row in eligible if row[delta] > 0]
      summaries.append(dict(
          **context, metric=metric, samples=len(group), undefined_pairs=len(group) - len(eligible),
          improved=len(improved), worsened=len(worsened),
          tied=len(eligible) - len(improved) - len(worsened),
          **_quantiles('identity', [row[f'identity_{metric}'] for row in eligible]),
          **_quantiles('hadamard', [row[f'hadamard_{metric}'] for row in eligible]),
          delta_median=float(np.median(change)) if change else None,
      ))
      for label, subset, pick in (('improved', improved, min), ('worsened', worsened, max)):
        if subset:
          row = pick(subset, key=lambda x: x[delta])
          extremes.append(dict(
              group_input=context['input'], group_direction=context['direction'], metric=metric,
              change=label, identity=row[f'identity_{metric}'], hadamard=row[f'hadamard_{metric}'],
              delta=row[delta], **{k: row[k] for k in (
                  'input', 'direction', 'source_event', 'i', 'query', 'head', 'compensation',
              )},
          ))
  return summaries, extremes


def run(args):
  root = verify.DEFAULT_CAPTURE_ROOT
  baseline_hashes = json.loads(verify.DEFAULT_ACCURACY_BASELINE.read_text())['source_hashes']
  events, _ = verify.discover(root, args.input or tuple(verify.RUNS),
                             args.direction or tuple(verify.DIRECTIONS))
  matrices = kernel.rotation_matrices('hadamard', args.seed, HEADS, CHANNELS, dtype=np.float32)
  args.output_dir.mkdir(parents=True, exist_ok=False)
  matrix_rows, trace_rows, coverage = [], [], []
  tokens = defaultdict(list)
  for event in events:
    files = {
        event.path.relative_to(root).as_posix(): verify.sha256(event.path),
        event.path.with_suffix('.json').relative_to(root).as_posix(): event.record_digest,
    }
    if any(baseline_hashes.get(path) != digest for path, digest in files.items()):
      raise ValueError(f'Frozen input hash mismatch for {event.path}')
    raw = verify.load_event(event)
    active = np.flatnonzero(raw['mask'][:, 0, 0].any(axis=1))
    sampled = _sample_evenly(active, SAMPLE_I)
    _collect_activations(event, raw, active, matrices, tokens, matrix_rows, batch_size=args.batch_size)
    queries = {}
    for local in sampled:
      trace_rows.extend(_trace_i(event, raw, local, matrices))
      positions = np.flatnonzero(raw['mask'][local, 0, 0])
      queries[str(event.indices[local])] = _sample_evenly(positions, SAMPLE_QUERY).tolist()
    coverage.append(dict(
        source_event=event.path.name, captured_i=len(event.indices), valid_i=len(active),
        all_masked_i=len(event.indices) - len(active), sampled_queries=queries, sha256=files,
    ))
    print(f'{event.path.stem}: {len(active)} active i, {len(sampled)} traced i', flush=True)
  _csv(args.output_dir / 'token_profiles.csv', list(_token_summary(tokens)))
  _csv(args.output_dir / 'matrix_profiles.csv', matrix_rows)
  _csv(args.output_dir / 'matrix_summary.csv', list(_matrix_summary(matrix_rows)))
  _csv(args.output_dir / 'query_pairs.csv', trace_rows)
  summary, extremes = _trace_summary(trace_rows)
  _csv(args.output_dir / 'query_summary.csv', summary)
  _csv(args.output_dir / 'query_extremes.csv', extremes)
  metadata = dict(
      rotation_seed=args.seed, events=coverage, matrix_records=len(matrix_rows),
      paired_query_records=len(trace_rows), activations_batch_size=args.batch_size,
      sampled_i_rule='Up to 3 evenly spaced mask-valid captured outer i per frozen event',
      sampled_query_rule='Up to 4 evenly spaced mask-valid query positions per sampled i, every head',
      sample_rounding='Endpoints included, intermediate order statistics rounded down. All arms share rows.',
      query_mask='The frozen row key mask also selects real query positions for diagnostics only.',
      jax_version=jax.__version__, numpy_version=np.__version__,
  )
  (args.output_dir / 'coverage.json').write_text(json.dumps(metadata, indent=2) + '\n')


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output-dir', required=True, type=Path)
  parser.add_argument('--seed', default=0, type=int)
  parser.add_argument('--input', action='append', choices=tuple(verify.RUNS))
  parser.add_argument('--direction', action='append', choices=tuple(verify.DIRECTIONS))
  parser.add_argument('--batch-size', default=16, type=int)
  args = parser.parse_args()
  if args.seed < 0 or args.batch_size < 1:
    parser.error('Provide a nonnegative seed and positive batch size')
  run(args)


if __name__ == '__main__':
  main()
