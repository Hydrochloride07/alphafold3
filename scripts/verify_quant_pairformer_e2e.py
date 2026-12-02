#!/usr/bin/env python3
"""Gate AF3 native/Flash/shared/independent outputs on the six holdouts.

Expected run layout (AF3 output roots may also sit inside one job directory):

  RUNS_ROOT/<PDB_ID>/native/seed-<seed>_sample-<sample>/...
  RUNS_ROOT/<PDB_ID>/flash/...
  RUNS_ROOT/<PDB_ID>/shared/...
  RUNS_ROOT/<PDB_ID>/independent/...

All variants require seeds 1-3 with samples 0-4.  The native variant also
requires seeds 4-6 with samples 0-4.  Native seeds 4-6 define the per-case
score, averaged-pLDDT and top-1 C-alpha Kabsch RMSD envelope.  Every other
variant is compared against native at matching seeds on samples 0-4 and on its
top-1 structure per seed.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Mapping, Sequence


VARIANTS = ('native', 'flash', 'shared', 'independent')
PAIRED_SEEDS = (1, 2, 3)
CONTROL_SEEDS = (4, 5, 6)
SAMPLES = (0, 1, 2, 3, 4)
HOLDOUT_CASES = ('1UBQ', '1AKE', '1YPI', '1DPJ', '1GZX', '2HAV')
DEFAULT_HOLDOUT_TOKENS = {
    '1UBQ': 76,
    '1AKE': 214,
    '1YPI': 494,
    '1DPJ': 362,
    '1GZX': 574,
    '2HAV': 676,
}
SEED_SAMPLE_RE = re.compile(r'^seed-(\d+)_sample-(\d+)$')
STANDARD_AMINO_ACIDS = frozenset('ACDEFGHIKLMNPQRSTVWY')


class ToolError(Exception):
  """Raised for invalid or incomplete gate inputs."""


def _read_json(path: Path) -> Any:
  try:
    if path.name.endswith('.gz'):
      with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)
    return json.loads(path.read_text(encoding='utf-8'))
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise ToolError(f'cannot read JSON {path}: {exc}') from exc


def _read_text(path: Path) -> str:
  try:
    if path.name.endswith('.gz'):
      with gzip.open(path, 'rb') as stream:
        data = stream.read()
    else:
      data = path.read_bytes()
    return data.decode('utf-8')
  except (OSError, UnicodeDecodeError) as exc:
    raise ToolError(f'cannot read text {path}: {exc}') from exc


def _finite_float(value: Any, label: str) -> float:
  if isinstance(value, bool) or not isinstance(value, (int, float)):
    raise ToolError(f'{label} must be numeric, got {value!r}')
  value = float(value)
  if not math.isfinite(value):
    raise ToolError(f'{label} must be finite, got {value!r}')
  return value


def _cif_float(value: Any, label: str) -> float:
  try:
    return _finite_float(float(value), label)
  except (TypeError, ValueError) as exc:
    raise ToolError(f'{label} must be numeric, got {value!r}') from exc


def _json_dump(path: Path, value: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(
      json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8'
  )


@dataclasses.dataclass(frozen=True)
class SampleFiles:
  seed: int
  sample: int
  directory: Path
  summary: Path
  confidence: Path
  model: Path


@dataclasses.dataclass(frozen=True)
class SampleMetrics:
  seed: int
  sample: int
  ranking_score: float
  mean_plddt: float
  token_count: int
  token_chain_ids: tuple[str, ...]
  files: SampleFiles


@dataclasses.dataclass(frozen=True)
class CaModel:
  keys: tuple[tuple[str, int], ...]
  coords: tuple[tuple[float, float, float], ...]
  parser: str


def _find_model(directory: Path) -> Path:
  matches = sorted(directory.glob('*_model.cif')) + sorted(
      directory.glob('*_model.cif.gz')
  )
  if len(matches) != 1:
    raise ToolError(
        f'{directory}: expected exactly one *_model.cif[.gz], got '
        f'{[path.name for path in matches]}'
    )
  return matches[0]


def _find_summary(directory: Path) -> Path:
  matches = sorted(directory.glob('*_summary_confidences.json')) + sorted(
      directory.glob('*_summary_confidences.json.gz')
  )
  if len(matches) != 1:
    raise ToolError(
        f'{directory}: expected exactly one *_summary_confidences.json[.gz], '
        f'got {[path.name for path in matches]}'
    )
  return matches[0]


def _find_confidence(directory: Path) -> Path:
  matches = []
  for path in sorted(directory.glob('*_confidences.json')):
    if not path.name.endswith('_summary_confidences.json'):
      matches.append(path)
  for path in sorted(directory.glob('*_confidences.json.gz')):
    if not path.name.endswith('_summary_confidences.json.gz'):
      matches.append(path)
  if len(matches) != 1:
    raise ToolError(
        f'{directory}: expected exactly one *_confidences.json[.gz], got '
        f'{[path.name for path in matches]}'
    )
  return matches[0]


def _sample_directories(root: Path) -> dict[tuple[int, int], Path]:
  found: dict[tuple[int, int], Path] = {}
  for child in root.iterdir():
    if not child.is_dir():
      continue
    match = SEED_SAMPLE_RE.fullmatch(child.name)
    if match is None:
      continue
    key = (int(match.group(1)), int(match.group(2)))
    if key in found:
      raise ToolError(f'{root}: duplicate sample directory {child.name}')
    found[key] = child
  return found


def _af3_output_root(variant_dir: Path) -> Path:
  if _sample_directories(variant_dir):
    return variant_dir
  nested = [
      child for child in variant_dir.iterdir()
      if child.is_dir() and _sample_directories(child)
  ]
  if len(nested) != 1:
    raise ToolError(
        f'{variant_dir}: expected AF3 sample directories directly or in one '
        f'job directory, found {[path.name for path in nested]}'
    )
  return nested[0]


def _variant_dir(runs_root: Path, case_id: str, variant: str) -> Path:
  candidates = [
      runs_root / case_id / variant,
      runs_root / variant / case_id,
  ]
  existing = [path for path in candidates if path.is_dir()]
  if not existing:
    raise ToolError(
        f'{case_id}/{variant}: missing output directory; tried '
        f'{", ".join(str(path) for path in candidates)}'
    )
  if len(existing) > 1:
    raise ToolError(
        f'{case_id}/{variant}: ambiguous output directories '
        f'{", ".join(str(path) for path in existing)}'
    )
  return existing[0]


def _discover_samples(
    runs_root: Path,
    case_id: str,
    variant: str,
) -> dict[tuple[int, int], SampleFiles]:
  expected_seeds = PAIRED_SEEDS + CONTROL_SEEDS if variant == 'native' else PAIRED_SEEDS
  expected = {(seed, sample) for seed in expected_seeds for sample in SAMPLES}
  root = _af3_output_root(_variant_dir(runs_root, case_id, variant))
  found = _sample_directories(root)
  missing = sorted(expected - set(found))
  extra = sorted(set(found) - expected)
  if missing or extra:
    raise ToolError(
        f'{case_id}/{variant}: sample set mismatch; missing={missing}, '
        f'extra={extra}'
    )
  files: dict[tuple[int, int], SampleFiles] = {}
  for key, directory in sorted(found.items()):
    seed, sample = key
    files[key] = SampleFiles(
        seed=seed,
        sample=sample,
        directory=directory,
        summary=_find_summary(directory),
        confidence=_find_confidence(directory),
        model=_find_model(directory),
    )
  return files


def _load_sample(files: SampleFiles) -> SampleMetrics:
  summary = _read_json(files.summary)
  if not isinstance(summary, dict):
    raise ToolError(f'{files.summary}: summary must be a JSON object')
  ranking_score = _finite_float(
      summary.get('ranking_score'), f'{files.summary}: ranking_score'
  )

  confidence = _read_json(files.confidence)
  if not isinstance(confidence, dict):
    raise ToolError(f'{files.confidence}: confidences must be a JSON object')
  atom_plddts = confidence.get('atom_plddts')
  if not isinstance(atom_plddts, list) or not atom_plddts:
    raise ToolError(f'{files.confidence}: missing non-empty atom_plddts')
  mean_plddt = statistics.fmean(
      _finite_float(value, f'{files.confidence}: atom_plddts[{i}]')
      for i, value in enumerate(atom_plddts)
  )

  token_chain_ids = confidence.get('token_chain_ids')
  if not isinstance(token_chain_ids, list) or not token_chain_ids:
    raise ToolError(f'{files.confidence}: missing token_chain_ids metadata')
  if any(not isinstance(chain_id, str) for chain_id in token_chain_ids):
    raise ToolError(f'{files.confidence}: token_chain_ids must be strings')
  return SampleMetrics(
      seed=files.seed,
      sample=files.sample,
      ranking_score=ranking_score,
      mean_plddt=mean_plddt,
      token_count=len(token_chain_ids),
      token_chain_ids=tuple(token_chain_ids),
      files=files,
  )


def _tokenize_cif(text: str) -> list[str]:
  tokens: list[str] = []
  lines = text.splitlines()
  line_no = 0
  while line_no < len(lines):
    line = lines[line_no]
    if line.startswith(';'):
      block = [line[1:]]
      line_no += 1
      while line_no < len(lines) and not lines[line_no].startswith(';'):
        block.append(lines[line_no])
        line_no += 1
      if line_no >= len(lines):
        raise ToolError(f'unterminated mmCIF text field at line {line_no}')
      line_no += 1
      tokens.append('\n'.join(block))
      continue
    stripped = line.strip()
    if not stripped or stripped.startswith('#'):
      line_no += 1
      continue
    pos = 0
    while pos < len(stripped):
      while pos < len(stripped) and stripped[pos].isspace():
        pos += 1
      if pos >= len(stripped) or stripped[pos] == '#':
        break
      quote = stripped[pos]
      if quote in ('"', "'"):
        pos += 1
        value: list[str] = []
        while pos < len(stripped):
          if stripped[pos] == quote and (
              pos + 1 == len(stripped) or stripped[pos + 1].isspace()
          ):
            break
          value.append(stripped[pos])
          pos += 1
        if pos >= len(stripped):
          raise ToolError(
              f'unterminated mmCIF quote at line {line_no + 1}: {stripped}'
          )
        tokens.append(''.join(value))
        pos += 1
      else:
        end = pos
        while end < len(stripped) and not stripped[end].isspace():
          end += 1
        tokens.append(stripped[pos:end])
        pos = end
    line_no += 1
  return tokens


class CifData:
  """Minimal one-block mmCIF view with scalar values as one-item lists."""

  def __init__(self, text: str):
    self._values: dict[str, list[str]] = {}
    tokens = _tokenize_cif(text)
    index = 0
    while index < len(tokens):
      token = tokens[index]
      if token.startswith('data_'):
        index += 1
      elif token == 'loop_':
        index += 1
        tags: list[str] = []
        while index < len(tokens) and tokens[index].startswith('_'):
          tags.append(tokens[index])
          index += 1
        if not tags:
          raise ToolError('mmCIF loop_ has no tags')
        values: list[str] = []
        while index < len(tokens):
          value = tokens[index]
          if value in ('loop_', 'stop_') or value.startswith('data_'):
            break
          if value.startswith('_') and len(values) % len(tags) == 0:
            break
          values.append(value)
          index += 1
        if len(values) % len(tags):
          raise ToolError(
              f'mmCIF loop {tags[0]} has {len(values)} values for '
              f'{len(tags)} columns'
          )
        for offset, tag in enumerate(tags):
          self._values[tag] = values[offset::len(tags)]
      elif token.startswith('_'):
        if index + 1 >= len(tokens):
          raise ToolError(f'missing mmCIF value for {token}')
        self._values[token] = [tokens[index + 1]]
        index += 2
      elif token == 'stop_':
        index += 1
      else:
        index += 1

  def values(self, tag: str) -> list[str]:
    return list(self._values.get(tag, ()))

  def rows(self, tags: Sequence[str]) -> list[dict[str, str]]:
    columns = [self.values(tag) for tag in tags]
    width = max((len(column) for column in columns), default=0)
    for tag, column in zip(tags, columns, strict=True):
      if column and len(column) != width:
        raise ToolError(
            f'mmCIF column {tag} has {len(column)} values, expected {width}'
        )
    return [
        {
            tag: column[i] for tag, column in zip(tags, columns, strict=True)
            if column
        }
        for i in range(width)
    ]


def _protein_entity_ids(cif: CifData) -> set[str]:
  return {
      entity_id
      for entity_id, entity_type in zip(
          cif.values('_entity_poly.entity_id'),
          cif.values('_entity_poly.type'),
          strict=True,
      )
      if entity_type == 'polypeptide(L)'
  }


def _ca_from_builtin(text: str) -> CaModel:
  cif = CifData(text)
  atom_rows = cif.rows([
      '_atom_site.group_PDB',
      '_atom_site.label_atom_id',
      '_atom_site.label_comp_id',
      '_atom_site.label_asym_id',
      '_atom_site.label_seq_id',
      '_atom_site.label_entity_id',
      '_atom_site.auth_seq_id',
      '_atom_site.Cartn_x',
      '_atom_site.Cartn_y',
      '_atom_site.Cartn_z',
      '_atom_site.pdbx_PDB_model_num',
  ])
  if not atom_rows:
    raise ToolError('model mmCIF has no _atom_site rows')
  protein_entities = _protein_entity_ids(cif)
  first_model = atom_rows[0].get('_atom_site.pdbx_PDB_model_num')
  by_key: dict[tuple[str, int], tuple[float, float, float]] = {}
  for row in atom_rows:
    if row.get('_atom_site.label_atom_id') != 'CA':
      continue
    if first_model not in (None, '?', '.') and row.get(
        '_atom_site.pdbx_PDB_model_num'
    ) != first_model:
      continue
    entity_id = row.get('_atom_site.label_entity_id')
    comp_id = row.get('_atom_site.label_comp_id')
    if protein_entities:
      if entity_id not in protein_entities:
        continue
    elif (
        row.get('_atom_site.group_PDB') != 'ATOM'
        or comp_id not in STANDARD_AMINO_ACIDS
    ):
      continue
    residue_id = row.get('_atom_site.label_seq_id')
    if residue_id in (None, '.', '?'):
      residue_id = row.get('_atom_site.auth_seq_id')
    try:
      residue_index = int(residue_id)
    except (TypeError, ValueError) as exc:
      raise ToolError(f'invalid C-alpha residue ID {residue_id!r}') from exc
    key = (row['_atom_site.label_asym_id'], residue_index)
    if key in by_key:
      raise ToolError(f'duplicate C-alpha atom for residue {key}')
    by_key[key] = (
        _cif_float(row.get('_atom_site.Cartn_x'), f'{key}: x'),
        _cif_float(row.get('_atom_site.Cartn_y'), f'{key}: y'),
        _cif_float(row.get('_atom_site.Cartn_z'), f'{key}: z'),
    )
  if len(by_key) < 3:
    raise ToolError(f'model mmCIF has only {len(by_key)} protein C-alpha atoms')
  keys = tuple(sorted(by_key))
  return CaModel(
      keys=keys,
      coords=tuple(by_key[key] for key in keys),
      parser='builtin',
  )


def _ca_from_af3(text: str) -> CaModel:
  try:
    import numpy as np  # pylint: disable=import-outside-toplevel
    from alphafold3 import structure as af3_structure  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    raise ToolError(f'official AF3 parser unavailable: {exc}') from exc
  try:
    struc = af3_structure.from_mmcif(
        text, include_water=False, include_other=False
    )
    atom_name = np.asarray(struc.atom_name)
    protein_mask = np.asarray(struc.is_protein_mask)
    ca_mask = (atom_name == 'CA') & protein_mask
    chain_ids = np.asarray(struc.chain_id)[ca_mask]
    residue_ids = np.asarray(struc.res_id)[ca_mask]
    x = np.asarray(struc.atom_x)[ca_mask]
    y = np.asarray(struc.atom_y)[ca_mask]
    z = np.asarray(struc.atom_z)[ca_mask]
  except Exception as exc:  # Official parser failures fall back by design.
    raise ToolError(f'official AF3 parser failed: {exc}') from exc
  by_key: dict[tuple[str, int], tuple[float, float, float]] = {}
  for chain_id, residue_id, cx, cy, cz in zip(
      chain_ids.tolist(), residue_ids.tolist(), x.tolist(), y.tolist(),
      z.tolist(), strict=True
  ):
    key = (str(chain_id), int(residue_id))
    if key in by_key:
      raise ToolError(f'duplicate C-alpha atom for residue {key}')
    by_key[key] = (
        _finite_float(cx, f'{key}: x'),
        _finite_float(cy, f'{key}: y'),
        _finite_float(cz, f'{key}: z'),
    )
  if len(by_key) < 3:
    raise ToolError(f'model mmCIF has only {len(by_key)} protein C-alpha atoms')
  keys = tuple(sorted(by_key))
  return CaModel(
      keys=keys,
      coords=tuple(by_key[key] for key in keys),
      parser='alphafold3',
  )


def load_ca_model(path: Path, parser: str) -> CaModel:
  text = _read_text(path)
  if parser == 'builtin':
    return _ca_from_builtin(text)
  if parser == 'af3':
    return _ca_from_af3(text)
  if parser != 'auto':
    raise ToolError(f'unknown structure parser {parser!r}')
  try:
    return _ca_from_af3(text)
  except ToolError:
    return _ca_from_builtin(text)


def _jacobi_largest_eigenvector(matrix: Sequence[Sequence[float]]) -> list[float]:
  size = len(matrix)
  a = [list(row) for row in matrix]
  vectors = [[float(i == j) for j in range(size)] for i in range(size)]
  for _ in range(100):
    p, q = 0, 1
    largest = abs(a[p][q])
    for i in range(size):
      for j in range(i + 1, size):
        if abs(a[i][j]) > largest:
          largest = abs(a[i][j])
          p, q = i, j
    if largest < 1e-15:
      break
    angle = 0.5 * math.atan2(
        2.0 * a[p][q], a[q][q] - a[p][p]
    )
    cosine = math.cos(angle)
    sine = math.sin(angle)
    app, aqq, apq = a[p][p], a[q][q], a[p][q]
    for k in range(size):
      if k in (p, q):
        continue
      akp, akq = a[k][p], a[k][q]
      a[k][p] = a[p][k] = cosine * akp - sine * akq
      a[k][q] = a[q][k] = sine * akp + cosine * akq
    a[p][p] = cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq
    a[q][q] = sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq
    a[p][q] = a[q][p] = 0.0
    for k in range(size):
      vkp, vkq = vectors[k][p], vectors[k][q]
      vectors[k][p] = cosine * vkp - sine * vkq
      vectors[k][q] = sine * vkp + cosine * vkq
  largest_index = max(range(size), key=lambda i: a[i][i])
  return [vectors[i][largest_index] for i in range(size)]


def kabsch_rmsd(
    mobile: Sequence[Sequence[float]],
    reference: Sequence[Sequence[float]],
) -> float:
  """Returns aligned RMSD using Horn's quaternion form of the Kabsch fit."""
  if len(mobile) != len(reference):
    raise ToolError(
        f'C-alpha count mismatch: {len(mobile)} != {len(reference)}'
    )
  if len(mobile) < 3:
    raise ToolError('Kabsch RMSD needs at least three C-alpha atoms')
  mobile_center = tuple(
      statistics.fmean(point[axis] for point in mobile) for axis in range(3)
  )
  reference_center = tuple(
      statistics.fmean(point[axis] for point in reference) for axis in range(3)
  )
  p = [
      tuple(point[axis] - mobile_center[axis] for axis in range(3))
      for point in mobile
  ]
  q = [
      tuple(point[axis] - reference_center[axis] for axis in range(3))
      for point in reference
  ]
  covariance = [[0.0] * 3 for _ in range(3)]
  for point_p, point_q in zip(p, q, strict=True):
    for i in range(3):
      for j in range(3):
        covariance[i][j] += point_p[i] * point_q[j]
  sxx, sxy, sxz = covariance[0]
  syx, syy, syz = covariance[1]
  szx, szy, szz = covariance[2]
  quaternion_matrix = [
      [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
      [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
      [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
      [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
  ]
  w, x, y, z = _jacobi_largest_eigenvector(quaternion_matrix)
  rotation = [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ]
  squared_error = 0.0
  for point_p, point_q in zip(p, q, strict=True):
    rotated = tuple(
        sum(rotation[i][j] * point_p[j] for j in range(3)) for i in range(3)
    )
    squared_error += sum(
        (rotated[axis] - point_q[axis]) ** 2 for axis in range(3)
    )
  return math.sqrt(squared_error / len(p))


def aligned_ca_rmsd(native: CaModel, variant: CaModel) -> float:
  if native.keys != variant.keys:
    native_keys = set(native.keys)
    variant_keys = set(variant.keys)
    raise ToolError(
        'C-alpha residue keys differ between top-1 structures: '
        f'native_only={sorted(native_keys - variant_keys)[:5]}, '
        f'variant_only={sorted(variant_keys - native_keys)[:5]}'
    )
  return kabsch_rmsd(variant.coords, native.coords)


def _top1_sample(metrics: Mapping[int, SampleMetrics]) -> int:
  return max(SAMPLES, key=lambda sample: (metrics[sample].ranking_score, -sample))


def _load_holdouts(manifest_path: Path | None) -> dict[str, int]:
  expected_tokens = dict(DEFAULT_HOLDOUT_TOKENS)
  if manifest_path is None:
    return expected_tokens
  manifest = _read_json(manifest_path)
  if not isinstance(manifest, dict):
    raise ToolError('manifest must be a JSON object')
  raw_cases = manifest.get('cases', manifest.get('entries'))
  if not isinstance(raw_cases, list):
    raise ToolError('manifest must contain cases (or entries)')
  holdouts = [case for case in raw_cases if case.get('split') == 'holdout']
  if len(raw_cases) == 6 and not holdouts:
    holdouts = list(raw_cases)
  ids = {str(case.get('pdb_id', '')).upper() for case in holdouts}
  if len(holdouts) != 6 or ids != set(HOLDOUT_CASES):
    raise ToolError(
        f'manifest must contain exactly the six holdouts {HOLDOUT_CASES}; '
        f'got {sorted(ids)}'
    )
  for case in holdouts:
    pdb_id = str(case.get('pdb_id', '')).upper()
    value = case.get('expected_tokens', case.get('expected_af3_tokens'))
    if value is not None:
      if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f'{pdb_id}: expected token count must be an int')
      expected_tokens[pdb_id] = value
  return expected_tokens


def _load_variant_metrics(
    runs_root: Path,
    case_id: str,
    variant: str,
    expected_tokens: int,
) -> dict[tuple[int, int], SampleMetrics]:
  files = _discover_samples(runs_root, case_id, variant)
  metrics = {key: _load_sample(value) for key, value in files.items()}
  token_counts = {sample.token_count for sample in metrics.values()}
  if token_counts != {expected_tokens}:
    raise ToolError(
        f'{case_id}/{variant}: observed token counts {sorted(token_counts)} '
        f'do not match expected {expected_tokens}'
    )
  chain_id_sets = {sample.token_chain_ids for sample in metrics.values()}
  if len(chain_id_sets) != 1:
    raise ToolError(f'{case_id}/{variant}: inconsistent token_chain_ids')
  return metrics


def _control_envelope(
    native: Mapping[tuple[int, int], SampleMetrics],
    native_ca: Mapping[int, CaModel],
) -> dict[str, Any]:
  score_best = (-1.0, None)
  plddt_best = (-1.0, None)
  rmsd_best = (-1.0, None)
  for seed_a, seed_b in itertools.combinations(CONTROL_SEEDS, 2):
    for sample_a in SAMPLES:
      for sample_b in SAMPLES:
        score_a = native[(seed_a, sample_a)].ranking_score
        score_b = native[(seed_b, sample_b)].ranking_score
        value = abs(score_a - score_b)
        if value > score_best[0]:
          score_best = (value, {
              'seed_a': seed_a, 'seed_b': seed_b,
              'sample_a': sample_a, 'sample_b': sample_b,
          })
        plddt_a = native[(seed_a, sample_a)].mean_plddt
        plddt_b = native[(seed_b, sample_b)].mean_plddt
        value = abs(plddt_a - plddt_b)
        if value > plddt_best[0]:
          plddt_best = (value, {
              'seed_a': seed_a, 'seed_b': seed_b,
              'sample_a': sample_a, 'sample_b': sample_b,
          })
    value = aligned_ca_rmsd(native_ca[seed_a], native_ca[seed_b])
    if value > rmsd_best[0]:
      rmsd_best = (value, {'seed_a': seed_a, 'seed_b': seed_b})
  return {
      'source_seeds': list(CONTROL_SEEDS),
      'score_abs_diff': {'max': score_best[0], 'source': score_best[1]},
      'mean_plddt_abs_diff': {
          'max': plddt_best[0], 'source': plddt_best[1]
      },
      'top1_ca_kabsch_rmsd': {
          'max': rmsd_best[0], 'source': rmsd_best[1]
      },
  }


def _variant_case_gate(
    case_id: str,
    variant: str,
    native: Mapping[tuple[int, int], SampleMetrics],
    variant_metrics: Mapping[tuple[int, int], SampleMetrics],
    native_ca: Mapping[int, CaModel],
    variant_ca: Mapping[int, CaModel],
    envelope: Mapping[str, Any],
    epsilon: float,
) -> dict[str, Any]:
  score_checks: list[dict[str, Any]] = []
  plddt_checks: list[dict[str, Any]] = []
  top1_checks: list[dict[str, Any]] = []
  failures: list[str] = []
  score_limit = float(envelope['score_abs_diff']['max']) + epsilon
  plddt_limit = float(envelope['mean_plddt_abs_diff']['max']) + epsilon
  rmsd_limit = float(envelope['top1_ca_kabsch_rmsd']['max']) + epsilon

  for seed in PAIRED_SEEDS:
    for sample in SAMPLES:
      native_sample = native[(seed, sample)]
      variant_sample = variant_metrics[(seed, sample)]
      score_diff = abs(
          variant_sample.ranking_score - native_sample.ranking_score
      )
      score_checks.append({
          'seed': seed,
          'sample': sample,
          'native': native_sample.ranking_score,
          'variant': variant_sample.ranking_score,
          'abs_diff': score_diff,
          'limit': score_limit,
          'pass': score_diff <= score_limit,
      })
      if score_diff > score_limit:
        failures.append(f'seed {seed} sample {sample} ranking_score')
      plddt_diff = abs(variant_sample.mean_plddt - native_sample.mean_plddt)
      plddt_checks.append({
          'seed': seed,
          'sample': sample,
          'native': native_sample.mean_plddt,
          'variant': variant_sample.mean_plddt,
          'abs_diff': plddt_diff,
          'limit': plddt_limit,
          'pass': plddt_diff <= plddt_limit,
      })
      if plddt_diff > plddt_limit:
        failures.append(f'seed {seed} sample {sample} mean_plddt')

    native_top = _top1_sample({
        sample: native[(seed, sample)] for sample in SAMPLES
    })
    variant_top = _top1_sample({
        sample: variant_metrics[(seed, sample)] for sample in SAMPLES
    })
    rmsd = aligned_ca_rmsd(native_ca[seed], variant_ca[seed])
    top1_checks.append({
        'seed': seed,
        'native_sample': native_top,
        'variant_sample': variant_top,
        'ca_kabsch_rmsd': rmsd,
        'limit': rmsd_limit,
        'pass': rmsd <= rmsd_limit,
    })
    if rmsd > rmsd_limit:
      failures.append(f'seed {seed} top-1 C-alpha RMSD')

  passed = not failures
  return {
      'variant': variant,
      'pass': passed,
      'exit_status': 0 if passed else 1,
      'limits': {
          'score_abs_diff': score_limit,
          'mean_plddt_abs_diff': plddt_limit,
          'top1_ca_kabsch_rmsd': rmsd_limit,
      },
      'score_checks': score_checks,
      'mean_plddt_checks': plddt_checks,
      'top1_checks': top1_checks,
      'failures': failures,
  }


def gate_case(
    runs_root: Path,
    case_id: str,
    expected_tokens: int,
    epsilon: float,
    parser: str,
    require_dispatch: bool = False,
) -> dict[str, Any]:
  metrics = {
      variant: _load_variant_metrics(
          runs_root, case_id, variant, expected_tokens
      )
      for variant in VARIANTS
  }

  ca_cache: dict[Path, CaModel] = {}
  def _cached_ca(path: Path) -> CaModel:
    if path not in ca_cache:
      ca_cache[path] = load_ca_model(path, parser)
    return ca_cache[path]

  def _ca_for_cached(variant: str, seed: int) -> CaModel:
    top_sample = _top1_sample({
        sample: metrics[variant][(seed, sample)] for sample in SAMPLES
    })
    return _cached_ca(metrics[variant][(seed, top_sample)].files.model)

  native_ca = {
      seed: _ca_for_cached('native', seed)
      for seed in PAIRED_SEEDS + CONTROL_SEEDS
  }
  variant_ca = {
      variant: {
          seed: _ca_for_cached(variant, seed) for seed in PAIRED_SEEDS
      }
      for variant in VARIANTS
  }

  envelope = _control_envelope(metrics['native'], native_ca)
  variant_reports = {
      variant: _variant_case_gate(
          case_id=case_id,
          variant=variant,
          native=metrics['native'],
          variant_metrics=metrics[variant],
          native_ca=native_ca,
          variant_ca=variant_ca[variant],
          envelope=envelope,
          epsilon=epsilon,
      )
      for variant in VARIANTS
  }
  if require_dispatch:
    expected = {
        (stack, direction)
        for stack in ('trunk_pairformer', 'msa_stack', 'template_embedding_iteration')
        for direction in ('starting', 'ending')
    }
    for variant in ('shared', 'independent'):
      gate = variant_reports[variant]
      directory = _variant_dir(runs_root, case_id, variant) / 'dispatch'
      for seed in PAIRED_SEEDS:
        path = directory / f'seed-{seed}.json'
        if not path.is_file():
          gate['failures'].append(f'no runtime dispatch report for seed {seed}')
          continue
        report = _read_json(path)
        rows = report.get('runtime') if isinstance(report, dict) else None
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
          gate['failures'].append(f'invalid runtime dispatch report for seed {seed}')
          continue
        observed = {
            (row.get('stack'), row.get('direction')) for row in rows
            if row.get('route') == f'quant:{variant}:fused'
            and isinstance(row.get('count'), int) and row['count'] > 0
        }
        if observed != expected:
          gate['failures'].append(f'seed {seed} quant dispatch: expected {sorted(expected)}, got {sorted(observed)}')
      gate['pass'] = not gate['failures']
      gate['exit_status'] = int(not gate['pass'])
  token_chain_ids = metrics['native'][(PAIRED_SEEDS[0], SAMPLES[0])].token_chain_ids
  return {
      'case_id': case_id,
      'pass': variant_reports['native']['pass'] and variant_reports['flash']['pass']
      and (variant_reports['shared']['pass'] or variant_reports['independent']['pass']),
      'token_count': expected_tokens,
      'token_chain_ids': list(token_chain_ids),
      'envelope': envelope,
      'variants': variant_reports,
  }


def run_gate(
    runs_root: Path,
    holdout_tokens: Mapping[str, int],
    epsilon: float,
    parser: str,
    require_dispatch: bool = False,
) -> dict[str, Any]:
  case_reports = {
      case_id: gate_case(
          runs_root=runs_root,
          case_id=case_id,
          expected_tokens=holdout_tokens[case_id],
          epsilon=epsilon,
          parser=parser,
          require_dispatch=require_dispatch,
      )
      for case_id in HOLDOUT_CASES
  }
  variants: dict[str, Any] = {}
  for variant in VARIANTS:
    failed_cases = [
        case_id for case_id in HOLDOUT_CASES
        if not case_reports[case_id]['variants'][variant]['pass']
    ]
    exit_status = 0 if not failed_cases else 1
    variants[variant] = {
        'pass': exit_status == 0,
        'exit_status': exit_status,
        'failed_cases': failed_cases,
    }
  accepted = (
      variants['native']['pass'] and variants['flash']['pass']
      and (variants['shared']['pass'] or variants['independent']['pass'])
  )
  command_exit_status = int(not accepted)
  return {
      'schema_version': 1,
      'status': 'pass' if command_exit_status == 0 else 'fail',
      'holdout_cases': list(HOLDOUT_CASES),
      'paired_seeds': list(PAIRED_SEEDS),
      'control_seeds': list(CONTROL_SEEDS),
      'samples': list(SAMPLES),
      'epsilon': epsilon,
      'require_dispatch': require_dispatch,
      'variants': variants,
      'cases': case_reports,
      'exit_status': command_exit_status,
  }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--runs-root',
      type=Path,
      required=True,
      help='root containing <case>/<variant>/seed-*_sample-* outputs',
  )
  parser.add_argument(
      '--manifest',
      type=Path,
      help='optional cohort manifest; must contain the six fixed holdouts',
  )
  parser.add_argument(
      '--out',
      type=Path,
      help='write the JSON report here instead of stdout',
  )
  parser.add_argument(
      '--epsilon',
      type=float,
      default=1e-9,
      help='absolute slack added to each control envelope (default: %(default)s)',
  )
  parser.add_argument(
      '--structure-parser',
      choices=('auto', 'af3', 'builtin'),
      default='auto',
      help='C-alpha parser; auto prefers official AF3 then stdlib fallback',
  )
  parser.add_argument('--require-dispatch', action='store_true',
                      help='require per-seed runtime coverage for both quant variants')
  return parser.parse_args(argv)


def _invalid_report(error: str) -> dict[str, Any]:
  return {
      'schema_version': 1,
      'status': 'invalid_input',
      'error': error,
      'variants': {
          variant: {'exit_status': 2, 'pass': False}
          for variant in VARIANTS
      },
      'exit_status': 2,
  }


def main(argv: Sequence[str] | None = None) -> int:
  args = _parse_args(argv)
  try:
    if not math.isfinite(args.epsilon) or args.epsilon < 0:
      raise ToolError('--epsilon must be finite and non-negative')
    holdout_tokens = _load_holdouts(args.manifest)
    report = run_gate(
        runs_root=args.runs_root,
        holdout_tokens=holdout_tokens,
        epsilon=args.epsilon,
        parser=args.structure_parser,
        require_dispatch=args.require_dispatch,
    )
  except ToolError as exc:
    report = _invalid_report(str(exc))
    if args.out is not None:
      _json_dump(args.out, report)
    else:
      print(json.dumps(report, indent=2, sort_keys=True))
    print(f'error: {exc}', file=sys.stderr)
    return 2

  if args.out is not None:
    _json_dump(args.out, report)
  else:
    print(json.dumps(report, indent=2, sort_keys=True))
  return int(report['exit_status'])


if __name__ == '__main__':
  raise SystemExit(main())
