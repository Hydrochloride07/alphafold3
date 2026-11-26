"""Offline FP64 baselines, matched budgets and held-out history evaluation."""

import json
import time
from collections import defaultdict
from dataclasses import replace
from itertools import combinations

import ml_dtypes
import numpy as np
import recycle_sparse_data as data
import verify
from four_triattn_bias import write_csv

COVERAGE = (0.9, 0.99, 0.999)
CONCENTRATION = (
  *[f'top{k}_mass' for k in (1, 4, 16, 64)],
  *[f'keys_{c:g}' for c in COVERAGE],
  *[f'fraction_{c:g}' for c in COVERAGE],
  'effective_keys',
)


def groups(args):
  for block in args.blocks:
    for direction in args.direction:
      group = data.sources(args.capture_root, args.input, block, args.recycle, direction)
      if args.mode == 'map' and (args.input, block, args.recycle) == ('beta', 16, 10):
        group = [replace(source, indices=source.event.indices) for source in group]
      yield block, direction, group


def concentration(p):
  ordered = np.sort(p, axis=1)[:, ::-1]
  cumulative = ordered.cumsum(axis=1)
  top = [cumulative[:, min(k, p.shape[1]) - 1] for k in (1, 4, 16, 64)]
  cover = [np.minimum((cumulative < target).sum(axis=1) + 1, p.shape[1]) for target in COVERAGE]
  values = np.column_stack(
    [*top, *cover, *[v / p.shape[1] for v in cover], 1 / np.square(p).sum(axis=1)]
  )
  return values, cumulative


def exact_counts(mass, active, valid, epsilons, greedy):
  """An exact cardinality bound for the beta geometry (at most seven keys tiles)."""
  rows = mass[valid]
  if active.sum() > 7 or not len(rows):
    return [-1] * len(epsilons)
  maxima = rows.max(axis=0)
  result = []
  for epsilon, lower in zip(epsilons, greedy.sum(axis=1), strict=True):
    candidates = np.flatnonzero(active & (maxima <= epsilon))
    best = int(lower)
    if epsilon > 0:
      for count in range(min(len(candidates), int(active.sum()) - 1), best, -1):
        if any(
          np.all(rows[:, subset].sum(axis=1) <= epsilon)
          for subset in combinations(candidates, count)
        ):
          best = count
          break
    result.append(best)
  return result


def masks_for_head(q, k, bias, mask, scale, valid, qt, kt, epsilons):
  n = len(mask)
  keys = np.flatnonzero(mask)
  nk = (n + kt - 1) // kt
  active = np.bincount(keys // kt, minlength=nk) > 0
  masks = np.zeros((len(epsilons), (n + qt - 1) // qt, nk), bool)
  masses = np.zeros((n, nk))
  if len(keys):
    for qi, start in enumerate(range(0, n, qt)):
      s = slice(start, start + qt)
      if not valid[s].any():
        continue
      p = data.probability(q[s], k, bias[s], mask, scale)
      mass = data.block_mass(p, keys, kt, n)
      masses[s] = mass
      masks[:, qi] = [data.deletion(mass, active, valid[s], e) for e in epsilons]
  return masks, masses


def history(group, args):
  qt, kt = args.shape
  prior = {}
  start = time.perf_counter()
  for src, i, h, geo, feature, mask, scale, bias, q, k in data.contexts(
    group, args.feature_root, prior=True
  ):
    drop, masses = masks_for_head(q, k, bias, mask, scale, geo[0], qt, kt, args.epsilon)
    prior[i, h] = (drop, masses, mask.copy(), scale, src, feature)
  return prior, time.perf_counter() - start


def distance_rank(keys, query, geo, kt, nk):
  _, chain, residue = geo
  same = chain[query, None] == chain[keys]
  distance = np.abs(residue[query, None] - residue[keys])
  nearest = np.full(nk, np.inf)
  np.minimum.at(nearest, keys // kt, np.where(same, distance, np.inf).min(axis=0))
  return np.argsort(-nearest, kind='stable')


def matched(prior, shifted, mass, active, valid, distance, random_rank, shifted_rank):
  rank = np.argsort(mass[valid].max(axis=0), kind='stable')
  count = int(prior.sum())

  def take(order):
    out = np.zeros(len(active), bool)
    out[order[active[order]][:count]] = True
    return out

  result = {
    'history': prior,
    'oracle_budget': take(rank),
    'shift': shifted,
    'random': take(random_rank),
    'distance': take(distance),
  }
  if shifted_rank is not None:
    # Prefer the moved mask positions and use the donor's early probabilities to fill
    # or trim it to this Q block's historical budget.
    order = np.r_[shifted_rank[shifted[shifted_rank]], shifted_rank[~shifted[shifted_rank]]]
    result['shift_matched'] = take(order)
  return result


def score(p, v, removed, full):
  if not removed.any():
    return full, np.zeros(len(p)), np.zeros_like(full), np.zeros_like(full)
  dropped = p[:, removed]
  mass = dropped.sum(axis=1)
  # Keep the denominator stable even when the retained mass is very small.
  retained = p[:, ~removed]
  remaining = retained.sum(axis=1)
  if (remaining == 0).any():
    raise ValueError('A deletion removed all representable probability mass')
  deleted_sum = dropped @ v[removed]
  out = (full - deleted_sum) / remaining[:, None]
  unstable = remaining < 0.25
  if unstable.any():
    out[unstable] = (retained[unstable] @ v[~removed]) / remaining[unstable, None]
  removed_mean = np.divide(
    deleted_sum, mass[:, None], out=np.zeros_like(deleted_sum), where=mass[:, None] > 0
  )
  diff = np.where(mass[:, None] > 0, removed_mean - out, 0.0)
  return out, mass, diff, full - out


def _bounds():
  path = verify.DEFAULT_ACCURACY_BASELINE
  rows = json.loads(path.read_text())['groups']
  return {
    (r['input'], r['direction']): (
      min(0.01, 1.2 * r['capture_worst']['relative_l2']),
      1.2 * r['capture_worst']['max_abs'],
    )
    for r in rows
    if r['mask_group'] == 'has_keys'
  }


def quantiles(a):
  p50, p95, p99 = np.percentile(a, (50, 95, 99))
  return {
    'mean': float(a.mean()),
    'p50': float(p50),
    'p95': float(p95),
    'p99': float(p99),
    'maximum': float(a.max()),
  }


def provenance(out, items):
  rows = {s.relative: s.provenance() for s in items}
  write_csv(out / 'captures.csv', list(rows.values()))


def _layout(source):
  meta = source.event.record['metadata']
  return tuple(
    meta.get(k)
    for k in (
      'chunk_start',
      'chunk_end',
      'sampled_i',
      'chunk_total',
      'input_name',
      'seed',
      'direction',
      'layout',
      'module_path',
    )
  )


def _rows_summary(identity, arrays):
  for key, values in arrays.items():
    v = np.concatenate(values).astype(np.float64, copy=False)
    fields = {'head': '', 'strategy': '', 'epsilon': '', 'q_tile': '', 'k_tile': '', 'metric': ''}
    fields.update(key)
    yield dict(**identity, **fields, rows=len(v), **quantiles(v))


class Scan:
  def __init__(self, args):
    self.args = args
    self.limits = _bounds()
    self.curve = []
    self.map_rows = []
    self.padding = []
    self.distributions = []
    self.scatter = []
    self.representatives = {}
    self.worst = None
    self.features = {}
    self.timings = []

  def _summarize_concentration(self, identity, arrays):
    for (h, n), parts in sorted(arrays.items()):
      rows = np.concatenate(parts)
      for j, metric in enumerate(CONCENTRATION):
        a = rows[:, j]
        worst = np.argmin(a) if metric.startswith('top') else np.argmax(a)
        self.distributions.append(
          dict(
            **identity,
            head=h,
            key_count=n,
            metric=metric,
            rows=len(a),
            **quantiles(a),
            worst=float(a[worst]),
            worst_i=int(rows[worst, -2]),
            worst_query=int(rows[worst, -1]),
          )
        )

  def scan_group(self, block, direction, group, prior_group):
    args = self.args
    stage = args.mode
    eps = args.epsilon
    qt, kt = args.shape
    prior = {}
    shifted = {}
    if prior_group:
      prior, seconds = history(prior_group, args)
      strata = defaultdict(list)
      for (i, h), (_, _, mask, _, _, _) in prior.items():
        strata[h, data.packed(mask)].append(i)
      for (h, _), ids in strata.items():
        ids.sort()
        for i, j in zip(ids, ids[1:] + ids[:1], strict=True):
          shifted[i, h] = j
      self.timings.append(
        {
          'input': args.input,
          'block': block,
          'direction': direction,
          'prior': args.prior,
          'target': args.recycle,
          'i_head': len(prior),
          'offline_prior_seconds': seconds,
        }
      )
    identity = {
      'input': args.input,
      'block': block,
      'direction': direction,
      'target': args.recycle,
      'prior': args.prior if prior else '',
      'gap': args.recycle - args.prior if prior else '',
    }
    conc = defaultdict(list)
    aggregate = defaultdict(list)
    limits = self.limits.get((args.input, direction))
    seen = set()
    for src, i, h, geo, feature, mask, scale, bias, q, k, v in data.contexts(
      group, args.feature_root
    ):
      self.features[args.input] = feature
      keys = np.flatnonzero(mask)
      n = len(q)
      if not h:
        self.padding.append(
          dict(
            **identity,
            i=i,
            queries=n,
            valid_queries=int(geo[0].sum()),
            key_count=len(keys),
            all_masked=not len(keys),
          )
        )
      if not len(keys):
        continue
      if prior:
        old_drop, old_mass, old_mask, old_scale, old_src, old_feature = prior[i, h]
        if (
          not np.array_equal(mask, old_mask)
          or scale != old_scale
          or feature != old_feature
          or _layout(src) != _layout(old_src)
          or src.event.path.parent != old_src.event.path.parent
        ):
          raise ValueError(f'Misaligned recycle pair at {i}/{h}')
        seen.add((i, h))
      v64 = v[keys].astype(np.float64)
      valid, chain, _ = geo
      metrics = {}
      map_counts = defaultdict(lambda: np.zeros(len(MAP_COUNT_FIELDS), dtype=np.int64))
      dense = np.empty_like(q, dtype=np.float64)
      # Keep the original key positions and compute padding-query outputs for the gate.
      for first in range(0, n, qt):
        index = slice(first, first + qt)
        p = data.probability(q[index], k, bias[index], mask, scale)
        full = p @ v64
        dense[index] = full
        qv = valid[index]
        if qv.any() and stage == 'map':
          values, cumulative = concentration(p[qv])
          qpos = np.flatnonzero(qv) + first
          conc[h, len(keys)].append(np.column_stack((values, np.full(len(qpos), i), qpos)))
          self._representative(identity, src, i, h, first, qpos, keys, p[qv], values)
        else:
          cumulative = None

        if stage == 'map':
          shapes = args.shapes
        else:
          shapes = (args.shape,)
        for qs, ks in shapes:
          mass = data.block_mass(p, keys, ks, n)
          key_tile = keys // ks
          key_counts = np.bincount(key_tile, minlength=mass.shape[1])
          active = key_counts > 0
          for offset in range(0, len(p), qs):
            part = slice(offset, offset + qs)
            sl = slice(first + offset, first + min(offset + qs, len(p)))
            rows = valid[sl]
            m = mass[part]
            greedy = np.stack([data.deletion(m, active, rows, e) for e in eps])
            if stage == 'map':
              self._map_counts(
                map_counts,
                m,
                active,
                key_counts,
                rows,
                greedy,
                eps,
                qs,
                ks,
                cumulative,
                qv,
                part,
                n,
              )
            if not rows.any():
              continue
            aligned = first == sl.start and (qs, ks) == (qt, kt)
            options = [('oracle', e, drop, None) for e, drop in zip(eps, greedy, strict=True)]
            if prior:
              qi = first // qt
              donor_drop, donor_mass, *_ = prior[shifted[i, h], h]
              shifted_drop = donor_drop[:, qi]
              shifted_rank = (
                np.argsort(donor_mass[sl][rows].max(axis=0), kind='stable')
                if args.match_shift_budget
                else None
              )
              budgets = dict(zip(eps, old_drop[:, qi].sum(axis=1), strict=True))
              seed = np.random.SeedSequence([args.seed, block, args.recycle, i, h, qi])
              random_rank = np.random.default_rng(seed).permutation(len(active))
              query_idx = np.flatnonzero(rows) + sl.start
              distances = distance_rank(keys, query_idx, geo, ks, len(active))
              for e, old, shift in zip(eps, old_drop[:, qi], shifted_drop, strict=True):
                options.extend(
                  (name, e, drop, old if name == 'history' else None)
                  for name, drop in matched(
                    old, shift, m, active, rows, distances, random_rank, shifted_rank
                  ).items()
                )
            cache = {}
            same_chain = (
              (chain[np.arange(sl.start, sl.stop), None] == chain[keys])
              if args.input == 'demo'
              else None
            )
            if same_chain is not None and aligned:
              same = np.sum(p[part] * same_chain, axis=1)
              aggregate[(('head', h), ('metric', 'same_chain_mass'))].append(same[rows])
              aggregate[(('head', h), ('metric', 'cross_chain_mass'))].append(1.0 - same[rows])

            for strategy, epsilon, drop, original in options:
              mask_id = drop.tobytes()
              if mask_id not in cache:
                cache[mask_id] = score(p[part], v64, drop[key_tile], full[part])
              out, lost, vdiff, delta = cache[mask_id]
              idx = strategy, epsilon, qs, ks
              state = metrics.get(idx)
              if state is None:
                state = metrics[idx] = {
                  'output': np.empty_like(dense),
                  'evaluated': np.zeros(n, bool),
                  'skipped': 0,
                  'work_saved': 0,
                  'loss': [],
                  'drift': 0,
                  'shifted_self': 0,
                  'same_lost': 0.0,
                  'cross_lost': 0.0,
                  'budget_mismatch': 0,
                  'max_budget_delta': 0,
                }
              state['output'][sl] = out
              state['evaluated'][sl] = True
              state['skipped'] += int(drop.sum())
              state['work_saved'] += int(rows.sum() * key_counts[drop].sum())
              state['loss'].append(lost[rows])
              if same_chain is not None and drop.any():
                removed = drop[key_tile]
                same_lost = np.sum(p[part][rows][:, removed] * same_chain[rows][:, removed])
                state['same_lost'] += float(same_lost)
                state['cross_lost'] += float(lost[rows].sum() - same_lost)
              if prior and strategy in ('shift', 'shift_matched'):
                state['shifted_self'] += int(shifted[i, h] == i)
              if prior and args.match_shift_budget and strategy != 'oracle':
                budget_delta = abs(int(drop.sum()) - int(budgets[epsilon]))
                state['budget_mismatch'] += int(budget_delta != 0)
                state['max_budget_delta'] = max(state['max_budget_delta'], budget_delta)
              if original is not None:
                old_loss = old_mass[sl][:, original].sum(axis=1)
                state['drift'] += int(
                  np.count_nonzero((old_loss[rows] <= epsilon) & (lost[rows] > epsilon))
                )
                if drop.any():
                  for j in np.flatnonzero(rows)[::32]:
                    self.scatter.append(
                      dict(
                        **identity,
                        i=i,
                        head=h,
                        query=sl.start + j,
                        epsilon=epsilon,
                        prior_mass=float(old_loss[j]),
                        target_mass=float(lost[j]),
                      )
                    )
                  self._worst_history(
                    identity,
                    src,
                    i,
                    h,
                    sl,
                    qs,
                    ks,
                    lost,
                    vdiff,
                    delta,
                    old_loss,
                    epsilon,
                    drop,
                    chain,
                    rows,
                    keys,
                    p[part],
                  )
      if stage == 'map':
        for qs, ks, e in map_counts:
          counts = map_counts[qs, ks, e]
          self.map_rows.append(
            dict(
              **identity,
              i=i,
              head=h,
              q_tile=qs,
              k_tile=ks,
              epsilon=e,
              **dict(zip(MAP_COUNT_FIELDS, map(int, counts), strict=True)),
            )
          )
      for identity_fields, state in metrics.items():
        strategy, epsilon, qs, ks = identity_fields
        self._score_head(
          identity, i, h, strategy, epsilon, qs, ks, state, dense, keys, valid, limits, aggregate
        )
      if prior and args.input == '37aa_2JO9':
        self._short_drift(identity, i, h, q, k, bias, mask, scale, valid, aggregate)
    if prior and {k for k, v in prior.items() if v[2].any()} != seen:
      raise ValueError('Earlier and later captures have different valid i/head coverage')
    self._summarize_concentration(identity, conc)
    self._group_stats.extend(_rows_summary(identity, aggregate))

  def _short_drift(self, identity, i, h, q, k, bias, mask, scale, valid, summary):
    oq, ok, ob, old_mask = self._short_prior[i, h]
    if not np.array_equal(old_mask, mask):
      raise ValueError('Short-pair key masks differ')
    early = data.probability(oq[valid], ok, ob[valid], mask, scale)
    late = data.probability(q[valid], k, bias[valid], mask, scale)
    for name, arr in {
      'total_variation': 0.5 * np.abs(early - late).sum(axis=1),
      'top1_changed': (early.argmax(axis=1) != late.argmax(axis=1)),
    }.items():
      summary[(('head', h), ('metric', name))].append(arr)

  def _score_head(
    self, group, i, h, strategy, e, qs, ks, state, dense, keys, valid, limits, summary
  ):
    used = state['evaluated']
    out = state.pop('output')
    out[~used] = dense[~used]
    dtype_out = out.astype(ml_dtypes.bfloat16).astype(np.float32)
    pure = verify.metrics(dense, out)
    bf16 = verify.metrics(dense, dtype_out)
    active_key = len(np.unique(keys // ks))
    total_q = (len(dense) + qs - 1) // qs
    valid_q = len(np.unique(np.flatnonzero(valid) // qs))
    loss = np.concatenate(state['loss'])
    summary[
      (
        ('head', h),
        ('strategy', strategy),
        ('epsilon', e),
        ('q_tile', qs),
        ('k_tile', ks),
        ('metric', 'removed_mass'),
      )
    ].append(loss)
    exceed = int(
      sum(
        bf16[k] is not None and bf16[k] > t
        for k, t in zip(('relative_l2', 'max_abs'), limits or (np.inf, np.inf), strict=True)
      )
    )
    budget = {}
    if getattr(self.args, 'match_shift_budget', False):
      budget = {
        'q_tile_budget_mismatches': state['budget_mismatch'],
        'max_abs_q_tile_budget_delta': state['max_budget_delta'],
      }
    self.curve.append(
      dict(
        **group,
        **budget,
        head=h,
        i=i,
        strategy=strategy,
        epsilon=e,
        q_tile=qs,
        k_tile=ks,
        skipped=state['skipped'],
        valid_tiles=valid_q * active_key,
        executed_dense=total_q * active_key,
        dense_valid_pairs=int(valid.sum() * len(keys)),
        saved_valid_pairs=state['work_saved'],
        mask_drift_rows=state['drift'],
        shifted_self_q_tiles=state['shifted_self'],
        lost_above_epsilon=int((loss > e).sum()),
        floating_l2=pure['relative_l2'],
        floating_max_abs=pure['max_abs'],
        bf16_l2=bf16['relative_l2'],
        bf16_max_abs=bf16['max_abs'],
        worst_query=bf16['worst_query'],
        removed_mass_max=float(loss.max()),
        bf16_violations=exceed if limits else '',
        same_chain_mass_lost=state['same_lost'],
        cross_chain_mass_lost=state['cross_lost'],
      )
    )

  def _map_counts(
    self, counts, mass, active, kc, valid, greedy, eps, qs, ks, cumulative, qv, part, n
  ):
    exact = (
      exact_counts(mass, active, valid, eps, greedy)
      if self.args.input == 'beta'
      else [-1] * len(eps)
    )
    if valid.any():
      per_block = np.sort(mass[valid][:, active], axis=1).cumsum(axis=1)
      query_positions = np.arange(part.start, part.stop)[valid]
      per_key = cumulative[np.cumsum(qv)[query_positions] - 1]
    for e, drop, optimum in zip(eps, greedy, exact, strict=True):
      key = (qs, ks, e)
      c = counts[key]
      c[7] += int(active.sum())
      c[8] += int(active.sum() * min(qs, n) * ks - valid.sum() * kc.sum())
      if not valid.any():
        continue
      c[0] += int(valid.sum() * kc.sum())
      c[1] += int(valid.sum() * active.sum())
      c[2] += int(active.sum())
      c[3] += (
        int(np.minimum((per_key < 1.0 - e).sum(axis=1) + 1, per_key.shape[1]).sum())
        if e
        else int(valid.sum() * kc.sum())
      )
      c[4] += (
        int(np.minimum((per_block <= e).sum(axis=1), per_block.shape[1] - 1).sum()) if e else 0
      )
      c[5] += int(drop.sum())
      if optimum >= 0:
        c[6] += optimum
        c[9] += 1

  def _representative(self, identity, source, i, h, start, qpos, keys, p, values):
    fraction = float(np.median(values[:, -1]) / len(keys))
    title = dict(
      **identity,
      i=i,
      head=h,
      query_start=start,
      source=source.relative,
      effective_fraction=fraction,
    )
    for label, compare in (('concentrated', min), ('diffuse', max)):
      key = identity['input'], label
      previous = self.representatives.get(key)
      if previous is None or fraction == compare(fraction, previous[0]['effective_fraction']):
        self.representatives[key] = title, qpos, keys, p.astype(np.float32)

  def _worst_history(
    self,
    identity,
    source,
    i,
    h,
    sl,
    qs,
    ks,
    loss,
    vdiff,
    delta,
    old_loss,
    epsilon,
    drop,
    chain,
    valid,
    keys,
    p,
  ):
    if not drop.any():
      return
    row_error = np.max(np.abs(delta), axis=1)
    row = int(np.argmax(np.where(valid, row_error, -1)))
    error = float(row_error[row])
    if self.worst is not None and error <= self.worst[0]['max_abs']:
      return
    j = sl.start + row
    worst = dict(
      **identity,
      i=i,
      head=h,
      query=j,
      query_tile=j // qs,
      epsilon=epsilon,
      dropped_tiles=np.flatnonzero(drop).tolist(),
      chain=int(chain[j]),
      dropped_chains=np.unique(chain[keys[drop[keys // ks]]]).tolist(),
      prior_mass=float(old_loss[row]),
      target_mass=float(loss[row]),
      max_abs=error,
      v_mean_delta_linf=float(np.max(np.abs(vdiff[row]))),
      source=source.relative,
    )
    self.worst = worst, np.arange(sl.start, sl.stop), keys, p.astype(np.float32)

  def run(self):
    args = self.args
    args.output.mkdir(parents=True, exist_ok=False)
    self._group_stats = []
    captures = []
    for block, direction, group in groups(args):
      old = (
        data.sources(args.capture_root, args.input, block, args.prior, direction)
        if args.prior is not None
        else None
      )
      if old and args.input == '37aa_2JO9':
        self._short_prior = {
          (i, h): (q.copy(), k.copy(), bias.copy(), mask.copy())
          for _, i, h, _, _, mask, _, bias, q, k in data.contexts(
            old, args.feature_root, prior=True
          )
        }
      self.scan_group(block, direction, group, old)
      captures.extend(group + (old or []))
      print(f'{args.input} b{block} {direction} r{args.recycle} complete', flush=True)
    provenance(args.output, captures)
    for name, rows in (
      ('heads', self.curve),
      ('concentration', self.distributions),
      ('padding', self.padding),
      ('block-work', self.map_rows),
      ('mass-distributions', self._group_stats),
      ('history-cost', self.timings),
      ('history-scatter', self.scatter),
    ):
      if rows:
        write_csv(args.output / f'{name}.csv', rows)
    data.write_json(args.output / 'features.json', self.features)
    for (name, label), sample in self.representatives.items():
      self._save_sample(f'{name}-{label}', sample)
    if self.worst is not None:
      self._save_sample('worst-history', self.worst)

  def _save_sample(self, label, sample):
    title, query, keys, p = sample
    data.write_json(self.args.output / f'{label}.json', title)
    np.savez_compressed(self.args.output / f'{label}.npz', query=query, keys=keys, p=p)


MAP_COUNT_FIELDS = (
  'valid_pairs',
  'per_query_key_tiles',
  'shared_tiles',
  'arbitrary_keys_retained',
  'per_query_tiles_skipped',
  'shared_skipped',
  'exact_skipped',
  'dense_executed_tiles',
  'dense_tail_wasted_pairs',
  'exact_tested_q_tiles',
)
