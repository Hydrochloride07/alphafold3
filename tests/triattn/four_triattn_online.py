"""Lock coarse gate cuts on a development capture and census all active tiles."""

import argparse
import json
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np

import verify
from four_triattn_bias import write_csv
from mod.triattn import coarse_qk_gate as kernel
from mod.triattn import sageattention2pp as base
from reuse_basis_experiment import historical_events


DEVELOPMENT_RECYCLE = 5
DEVELOPMENT_BLOCK = 16


def arrays(raw):
  return {
      name: raw[name] if name == 'mask' else jax.lax.bitcast_convert_type(raw[name], jnp.bfloat16)
      for name in (*verify.QKV, 'bias', 'mask')
  }


@jax.jit(static_argnames=('scale', 'order'))
def observations(query, key, value, bias, mask, *, scale, order):
  return kernel.apply(
      query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
      config=kernel.Config(order=order), observe=True,
  )


def scan(events, label):
  chunks = {order: [] for order in ('natural', 'bias')}
  sources = []
  for event in events:
    raw = verify.load_event(event)
    meta = event.record['metadata']
    source = dict(
        path=str(event.path), sha256=verify.sha256(event.path),
        input=meta['input_name'], recycle=meta['recycle'], block=meta['layer'] + 1,
        direction=meta['direction'], indices=list(event.indices),
    )
    sources.append(source)
    data = arrays(raw)
    for order in chunks:
      stats = np.asarray(observations(**data, scale=meta['scale'], order=order))
      if not np.isfinite(stats).all():
        raise ValueError(f'{event.path}: nonfinite tile observations')
      chunks[order].append(stats[stats[..., 0] > 0])
    print(f'{label}: {event.path.name}', flush=True)
  return {order: np.concatenate(values) for order, values in chunks.items()}, sources


def unpack(stats):
  return dict(zip(kernel.SCORE_NAMES, stats.T, strict=True))


def score(data, mode, side):
  field = f'{side}_{mode}' if mode in ('mse', 'risk') else mode
  return data[field]


def protected(data, mode):
  return data['first'].astype(bool) if mode in ('mass', 'risk') else np.zeros(len(data['valid']), bool)


def closest_cut(data, mode, side, count):
  protect = protected(data, mode)
  pool = score(data, mode, side)[~protect]
  cuts, multiplicities = np.unique(pool, return_counts=True)
  if cuts.size == 0:
    return 0.0
  if cuts[0] > 0:
    cuts = np.r_[np.float32(0), cuts]
    multiplicities = np.r_[0, multiplicities]
  retained = len(data['valid']) - multiplicities.cumsum()
  return float(cuts[np.abs(retained - count).argmin()])


def census(data, config):
  mode = config['mode']
  main = len(data['valid'])
  force = protected(data, mode)
  dots = {}
  for side in ('q', 'k'):
    threshold = config[f'{side}_threshold']
    dots[side] = main if threshold is None else int((force | (score(data, mode, side) > threshold)).sum())
  return dict(main=main, q=dots['q'], k=dots['k'], total=main + dots['q'] + dots['k'],
              first=int(data['first'].sum()))


def design(development, legacy):
  natural = unpack(development['natural'])
  counts = {
      side: int((natural[f'{side}_mse'] > legacy[f'{side}_mse']['512']).sum())
      for side in ('q', 'k')
  }
  cases = {}
  for order in development:
    data = unpack(development[order])
    cases[f'full-{order}'] = dict(mode='full', order=order, q_threshold=None, k_threshold=None)
    modes = ('mse', 'mass', 'risk', 'oracle') if order == 'natural' else ('mse', 'mass', 'risk')
    for mode in modes:
      thresholds = {side: closest_cut(data, mode, side, counts[side]) for side in ('q', 'k')}
      cases[f'{mode}-{order}-k'] = dict(
          mode=mode, order=order, q_threshold=None, k_threshold=thresholds['k'],
      )
      cases[f'{mode}-{order}-qk'] = dict(
          mode=mode, order=order, q_threshold=thresholds['q'], k_threshold=thresholds['k'],
      )
  return cases, counts


def profile(args):
  root = args.output_dir
  root.mkdir(parents=True, exist_ok=True)
  history = historical_events('beta', {DEVELOPMENT_RECYCLE}, DEVELOPMENT_BLOCK)
  if len(history) != 8:
    raise ValueError(f'Expected eight independent beta chunks, found {len(history)}')
  legacy = json.loads(args.legacy_thresholds.read_text())
  development, dev_sources = scan(history.values(), 'development')
  configs, target = design(development, legacy)
  events, _ = verify.discover(args.capture_root, verify.RUNS, verify.DIRECTIONS)
  frozen, frozen_sources = scan(events, 'frozen')
  # Each array has one row for every executed main dot and the same score columns.
  np.savez_compressed(root / 'tile_scores.npz', **{
      f'{label}_{order}': data
      for label, source in [('development', development), ('frozen', frozen)]
      for order, data in source.items()
  })
  result = dict(
      columns=kernel.SCORE_NAMES, development_sources=dev_sources, frozen_sources=frozen_sources,
      development_target=target, legacy_threshold_path=str(args.legacy_thresholds),
      legacy_threshold_sha256=verify.sha256(args.legacy_thresholds),
      cells={
          name: dict(config=config,
                     development=census(unpack(development[config['order']]), config),
                     frozen=census(unpack(frozen[config['order']]), config))
          for name, config in configs.items()
      },
  )
  (root / 'profile.json.tmp').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
  (root / 'profile.json.tmp').replace(root / 'profile.json')
  return 0


def published_census(result, stats):
  thresholds_path = Path(result['legacy_threshold_path'])
  if verify.sha256(thresholds_path) != result['legacy_threshold_sha256']:
    raise ValueError('Published MSE thresholds changed since profiling')
  cuts = json.loads(thresholds_path.read_text())
  offset, q, k = 0, 0, 0
  for source in result['frozen_sources']:
    length = verify.RUNS[source['input']].tokens
    query_tiles = length // min(length, base._QUERY_TILE)
    with np.load(source['path'], allow_pickle=False) as archive:
      keep = archive['mask'].reshape(len(source['indices']), -1, base._KEY_TILE)
    tile_count = int(keep.any(axis=-1).sum()) * 4 * query_tiles
    stop = offset + tile_count
    q += int((stats['q_mse'][offset:stop] > cuts['q_mse'][str(length)]).sum())
    k += int((stats['k_mse'][offset:stop] > cuts['k_mse'][str(length)]).sum())
    offset = stop
  if offset != len(stats['valid']):
    raise ValueError('Published census could not be aligned with the frozen score rows')
  return dict(main=offset, q=q, k=k, total=offset + q + k, first=int(stats['first'].sum()))


def match_frozen(args):
  result = json.loads(args.profile.read_text())
  with np.load(args.profile.parent / 'tile_scores.npz', allow_pickle=False) as saved:
    frozen = {order: unpack(saved[f'frozen_{order}']) for order in ('natural', 'bias')}
  target = (published_census(result, frozen['natural']) if args.published_budget
            else result['cells']['mse-natural-qk']['frozen'])
  matched, disagreement = {}, {}
  for label, original in result['cells'].items():
    config = original['config'].copy()
    mode, order = config['mode'], config['order']
    if mode in ('full', 'mse') or not label.endswith('-qk'):
      continue
    data = frozen[order]
    for side in ('q', 'k'):
      config[f'{side}_threshold'] = closest_cut(data, mode, side, target[side])
    name = f"matched-{'published-' if args.published_budget else ''}{label}"
    matched[name] = dict(config=config, frozen=census(data, config), purpose='frozen-budget diagnostic')
    ideal = frozen[order]['oracle']
    disagreement[name] = {}
    for side in ('q', 'k'):
      dropped = ~protected(data, mode) & (score(data, mode, side) <= config[f'{side}_threshold'])
      disagreement[name][side] = dict(
          dropped=int(dropped.sum()),
          dropped_oracle_mass_p95=float(np.percentile(ideal[dropped], 95)),
          dropped_oracle_mass_max=float(ideal[dropped].max()),
          dropped_oracle_mass_ge_half=int((ideal[dropped] >= .5).sum()),
      )
  args.output.write_text(json.dumps(dict(
      cells=matched, target=target, selection='Cuts chosen from frozen scores for count matching only',
      profile_sha256=verify.sha256(args.profile), disagreement=disagreement,
  ), indent=2) + '\n')
  return 0


@jax.jit(static_argnames=('scale', 'config', 'count_dots'))
def audit_kernel(query, key, value, bias, mask, *, scale, config, count_dots):
  return kernel.apply(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
                      config=config, count_dots=count_dots)


def audit(args):
  output = args.output_dir.resolve()
  output.mkdir(parents=True, exist_ok=True)
  cells = json.loads(args.profile.read_text())['cells']
  events, _ = verify.discover(args.capture_root, verify.RUNS, verify.DIRECTIONS)
  if not args.all:
    selected = {}
    for event in events:
      meta = event.record['metadata']
      selected.setdefault((meta['input_name'], meta['direction']), event)
    events = list(selected.values())
  rows, hlo_stats = [], []
  for label in args.cells:
    config = kernel.Config(**cells[label]['config'])
    compiled = set()
    totals = np.zeros(3, dtype=np.int64)
    for event in events:
      raw = verify.load_event(event)
      meta = event.record['metadata']
      indices = list(event.indices)
      if not args.all:
        mask = raw['mask'].reshape(len(indices), -1).any(axis=-1)
        selection = [int(found[0]) for kind in (mask, ~mask) if len(found := np.flatnonzero(kind))]
        raw = {name: x if name == 'bias' else x[selection] for name, x in raw.items()}
        indices = [indices[local] for local in selection]
      inputs = arrays(raw)
      shape = raw['query'].shape
      scale = meta['scale']
      if (shape, scale) not in compiled:
        compiled.add((shape, scale))
        computation = audit_kernel.lower(**inputs, scale=scale, config=config, count_dots=False)
        text = computation.compile().as_text()
        dest = output / f'{label}-{shape[0]}x{shape[1]}-scale-{scale}.hlo'
        dest.write_text(text, encoding='utf-8')
        hlo_stats.append(dict(
            cell=label, batch=shape[0], tokens=shape[1], scale=scale, hlo=dest.name,
            conditionals=text.count(' conditional('),
            s32_dots=len(re.findall(r'\bs32\[[^\n]*?\bdot\(', text)),
        ))
      result, counters = audit_kernel(**inputs, scale=scale, config=config, count_dots=True)
      count = np.asarray(counters, dtype=np.int64)
      if not args.all:
        plain = audit_kernel(**inputs, scale=scale, config=config, count_dots=False)
        if not np.array_equal(np.asarray(result), np.asarray(plain)):
          raise ValueError(f'{label}: instrumented output differed for {event.path.name}')
      totals += count
      main, q, k = map(int, count)
      rows.append(dict(
          cell=label, event=event.path.name, sha256=verify.sha256(event.path),
          input=meta['input_name'], direction=meta['direction'], indices=' '.join(map(str, indices)),
          main=main, q=q, k=k, q_skipped=main-q, k_skipped=main-k,
      ))
    if args.all:
      expected = cells[label]['frozen']
      if list(totals) != [expected[k] for k in ('main', 'q', 'k')]:
        raise ValueError(f'{label}: dot counters {totals} disagree with the frozen census')
    print(f'{label}: main/Q/K = {totals}', flush=True)
  write_csv(output / 'dot-counts.csv', rows)
  write_csv(output / 'hlo.csv', hlo_stats)
  return 0


def explain(args):
  cells = json.loads(args.profile.read_text())['cells']
  config = cells[args.cell]['config']
  mode = config['mode']
  if mode not in ('mass', 'risk'):
    raise ValueError('Prefix agreement is defined for online mass and residual risk')
  report = json.loads(args.result.read_text())
  failures = {}
  for group in report['accuracy_gate']['groups']:
    for violation in group['violations']:
      row = violation['row']
      position = (row['source_event'], row['i'], row['head'], row['worst_query'])
      failures[position] = row
  events, _ = verify.discover(args.capture_root, verify.RUNS, verify.DIRECTIONS)
  by_path = {str(event.path): event for event in events}
  rows = []
  for (path, i, head, worst_query), fail in failures.items():
    event = by_path[path]
    scale = event.record['metadata']['scale']
    raw = verify.load_event(event)
    local = event.indices.index(i)
    inputs = arrays({name: value if name == 'bias' else value[local:local+1]
                     for name, value in raw.items()})
    stats = np.asarray(observations(**inputs, scale=scale, order=config['order']))
    q_tile = min(event.token_count, base._QUERY_TILE)
    q_block, query_index = divmod(worst_query, q_tile)
    query = slice(q_block*q_tile, (q_block+1)*q_tile)
    q = verify.decode_bfloat16(raw['query'][local, query, head]).astype(np.float64)
    k = verify.decode_bfloat16(raw['key'][local, :, head]).astype(np.float64)
    b = verify.decode_bfloat16(raw['bias'][0, head, query])
    keep = raw['mask'][local, 0, 0]
    logits = (q @ k.T) * scale + b
    logits[:, ~keep] = -np.inf
    probability = np.exp(logits - logits.max(axis=1, keepdims=True))
    probability /= probability.sum(axis=1, keepdims=True)
    probability = probability.reshape(len(q), -1, base._KEY_TILE).sum(axis=-1)
    prefix = np.zeros(len(q), np.float64)
    data = unpack(stats[0, head, q_block])
    for visit in np.flatnonzero(data['valid']):
      tile = int(data['key_tile'][visit])
      full_mass = probability[:, tile]
      prefix += full_mass
      exact_prefix = float(np.divide(full_mass, prefix, out=np.zeros_like(prefix),
                                     where=prefix > 0).max())
      decisions = {}
      for side in ('q', 'k'):
        cut = config[f'{side}_threshold']
        rough = float(score(data, mode, side)[visit])
        exact = exact_prefix * float(np.sqrt(data[f'{side}_mse'][visit])) if mode == 'risk' else exact_prefix
        first = bool(data['first'][visit])
        decisions.update({
            f'{side}_take': cut is None or first or rough > cut,
            f'{side}_take_exact_prefix': cut is None or first or exact > cut,
            f'{side}_score': rough, f'{side}_score_exact_prefix': exact,
        })
      rows.append(dict(
          input=fail['input'], direction=fail['direction'], event=path, i=i, head=head,
          worst_query=worst_query, worst_channel=fail['worst_channel'], query_block=q_block,
          visit_index=int(visit), key_tile=tile, first_protected=bool(data['first'][visit]),
          int8_prefix_max=float(data['mass'][visit]), fp64_prefix_max=exact_prefix,
          full_probability_max=float(full_mass.max()), full_probability_at_worst=float(full_mass[query_index]),
          **decisions,
      ))
  write_csv(args.output, rows)
  return 0


def register(commands):
  parser = commands.add_parser('coarse-profile', help='derive locked cuts on beta r5 and census frozen tiles')
  parser.add_argument('--output-dir', type=Path, required=True)
  parser.add_argument('--legacy-thresholds', type=Path, required=True)
  parser.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  parser.set_defaults(action=profile)
  matched = commands.add_parser('coarse-match-frozen', help='create explicitly diagnostic equal-budget cells')
  matched.add_argument('--profile', type=Path, required=True)
  matched.add_argument('--output', type=Path, required=True)
  matched.add_argument('--published-budget', action='store_true')
  matched.set_defaults(action=match_frozen)
  inspect = commands.add_parser('coarse-audit', help='check CPU HLO and count executed dot decisions')
  inspect.add_argument('--profile', type=Path, required=True)
  inspect.add_argument('--cells', nargs='+', required=True)
  inspect.add_argument('--all', action='store_true', help='count every event and match the frozen census')
  inspect.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  inspect.add_argument('--output-dir', type=Path, required=True)
  inspect.set_defaults(action=audit)
  prefix = commands.add_parser('coarse-explain', help='compare INT8 and FP64 prefix decisions at failed positions')
  prefix.add_argument('--profile', type=Path, required=True)
  prefix.add_argument('--cell', required=True)
  prefix.add_argument('--result', type=Path, required=True)
  prefix.add_argument('--capture-root', type=Path, default=verify.DEFAULT_CAPTURE_ROOT)
  prefix.add_argument('--output', type=Path, required=True)
  prefix.set_defaults(action=explain)
