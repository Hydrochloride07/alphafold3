#!/usr/bin/env python3
"""Prepare the public PDB protein cohort for AF3 Flash/quantisation runs.

The tool consumes a JSON manifest with twelve assembly-expanded protein cases
and writes one AF3 JSON input per case plus a deterministic index.  RCSB
assembly mmCIF files can be read from an existing cache/raw directory or
downloaded on request.  Token counts always come from prepared protein
sequences; padded buckets and monomer-only residue counts are never used.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Mapping, Sequence


RCSB_ASSEMBLY_URL = (
    'https://files.rcsb.org/download/'
    '{pdb_id}-assembly{assembly_id}.cif.gz'
)
TOKEN_STRATA = ('<256', '256-511', '512-799')
SPLITS = ('calibration', 'holdout')
STRATUM_RANGES = {
    '<256': (0, 255),
    '256-511': (256, 511),
    '512-799': (512, 799),
}
EXPECTED_CASE_COUNT = 12
ENTRY_KEYS = frozenset({
    'pdb_id',
    'case_id',
    'assembly_id',
    'split',
    'expected_tokens',
    'expected_af3_tokens',
    'stratum',
    'mmcif',
    'mmcif_url',
    'mmcif_sha256',
    'description',
})


class ToolError(Exception):
  """Raised for invalid manifests, data, or inputs."""


def _sha256_bytes(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as stream:
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
      digest.update(chunk)
  return digest.hexdigest()


def _write_json(path: Path, value: Any) -> str:
  """Writes canonical JSON and returns the SHA-256 of the written bytes."""
  data = (json.dumps(value, indent=2, sort_keys=True) + '\n').encode('utf-8')
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(data)
  return _sha256_bytes(data)


def _validate_af3_input_if_available(prepared: Mapping[str, Any]) -> str:
  """Uses the checked-in AF3 JSON reader when the runtime provides it."""
  try:
    from alphafold3.common import folding_input  # pylint: disable=import-outside-toplevel
  except ImportError:
    return 'unavailable'
  try:
    folding_input.Input.from_json(json.dumps(prepared))
  except Exception as exc:  # A successful import makes this a hard failure.
    raise ToolError(f'official AF3 input validation failed: {exc}') from exc
  return 'passed'


def _read_json(path: Path) -> Any:
  try:
    return json.loads(path.read_text(encoding='utf-8'))
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    raise ToolError(f'cannot read JSON {path}: {exc}') from exc


def _tokenize_cif(text: str) -> list[str]:
  """Tokenises a single mmCIF data block well enough for RCSB assemblies."""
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
  """Small CIF view where scalar values are represented as one-item lists."""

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
          # A new tag at a row boundary terminates an implicit-ended loop.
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

  def scalar(self, tag: str, default: str | None = None) -> str | None:
    values = self.values(tag)
    if not values:
      return default
    return values[0]

  def rows(self, tags: Sequence[str]) -> list[dict[str, str]]:
    columns = [self.values(tag) for tag in tags]
    width = max((len(column) for column in columns), default=0)
    for tag, column in zip(tags, columns, strict=True):
      if column and len(column) != width:
        raise ToolError(
            f'mmCIF column {tag} has {len(column)} values, expected {width}'
        )
    return [
        {tag: column[i] for tag, column in zip(tags, columns, strict=True)}
        for i in range(width)
    ]


def _normalise_sequence(sequence: str) -> str:
  sequence = re.sub(r'\s+', '', sequence)
  if not sequence:
    raise ToolError('empty polymer sequence')
  if not re.fullmatch(r'[A-Z]+', sequence):
    raise ToolError(
        'non-standard or modified one-letter polymer sequence is not '
        f'supported by the prepared-sequence path: {sequence[:40]!r}'
    )
  return sequence


def _make_chain_id(index: int) -> str:
  """Returns A..Z, AA..AZ, ... for a zero-based chain index."""
  if index < 0:
    raise ValueError(index)
  number = index + 1
  result = ''
  while number:
    number, remainder = divmod(number - 1, 26)
    result = chr(ord('A') + remainder) + result
  return result


def stratum_for_tokens(token_count: int) -> str:
  for stratum, (low, high) in STRATUM_RANGES.items():
    if low <= token_count <= high:
      return stratum
  raise ToolError(
      f'AF3 token count {token_count} is outside the allowed <800 cohort '
      'range'
  )


def _entry_token_expectation(entry: Mapping[str, Any]) -> int | None:
  values = [
      entry.get('expected_af3_tokens'),
      entry.get('expected_tokens'),
  ]
  values = [value for value in values if value is not None]
  if not values:
    return None
  if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
    raise ToolError(f'{entry.get("pdb_id")}: expected token count must be int')
  if len(set(values)) != 1:
    raise ToolError(
        f'{entry.get("pdb_id")}: conflicting expected token counts {values}'
    )
  return values[0]


def _normalise_case(entry: Mapping[str, Any], index: int) -> dict[str, Any]:
  bad_keys = set(entry) - ENTRY_KEYS
  if bad_keys:
    raise ToolError(f'case {index}: unknown manifest keys {sorted(bad_keys)}')

  pdb_id = str(entry.get('pdb_id', '')).upper()
  if not re.fullmatch(r'[0-9][A-Z0-9]{3}', pdb_id):
    raise ToolError(f'case {index}: invalid PDB ID {pdb_id!r}')
  case_id = str(entry.get('case_id') or pdb_id).upper()
  if case_id != pdb_id:
    raise ToolError(
        f'case {index}: case_id {case_id!r} must equal PDB ID {pdb_id!r}'
    )

  assembly_id = str(entry.get('assembly_id', '')).strip()
  if not re.fullmatch(r'[1-9][0-9]*', assembly_id):
    raise ToolError(f'{pdb_id}: invalid assembly_id {assembly_id!r}')

  split = entry.get('split')
  if split not in SPLITS:
    raise ToolError(f'{pdb_id}: split must be one of {SPLITS}, got {split!r}')

  expected_tokens = _entry_token_expectation(entry)
  declared_stratum = entry.get('stratum')
  if declared_stratum is not None and declared_stratum not in TOKEN_STRATA:
    raise ToolError(f'{pdb_id}: invalid stratum {declared_stratum!r}')

  mmcif = entry.get('mmcif')
  if mmcif is not None and not isinstance(mmcif, str):
    raise ToolError(f'{pdb_id}: mmcif must be a path string')
  mmcif_url = entry.get('mmcif_url')
  if mmcif_url is not None and not isinstance(mmcif_url, str):
    raise ToolError(f'{pdb_id}: mmcif_url must be a string')
  mmcif_sha256 = entry.get('mmcif_sha256')
  if mmcif_sha256 is not None:
    mmcif_sha256 = str(mmcif_sha256).lower()
    if not re.fullmatch(r'[0-9a-f]{64}', mmcif_sha256):
      raise ToolError(f'{pdb_id}: invalid mmcif_sha256')

  return {
      'pdb_id': pdb_id,
      'case_id': case_id,
      'assembly_id': assembly_id,
      'split': split,
      'expected_tokens': expected_tokens,
      'declared_stratum': declared_stratum,
      'mmcif': mmcif,
      'mmcif_url': mmcif_url,
      'mmcif_sha256': mmcif_sha256,
      'description': entry.get('description'),
  }


def load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  manifest = _read_json(path)
  if not isinstance(manifest, dict):
    raise ToolError(f'manifest {path} must contain a JSON object')
  raw_cases = manifest.get('cases', manifest.get('entries'))
  if not isinstance(raw_cases, list):
    raise ToolError('manifest must contain a cases (or entries) list')
  if len(raw_cases) != EXPECTED_CASE_COUNT:
    raise ToolError(
        f'manifest must contain exactly {EXPECTED_CASE_COUNT} cases, got '
        f'{len(raw_cases)}'
    )

  cases = [_normalise_case(entry, i) for i, entry in enumerate(raw_cases)]
  seen: set[str] = set()
  for case in cases:
    if case['pdb_id'] in seen:
      raise ToolError(f'duplicate PDB ID {case["pdb_id"]}')
    seen.add(case['pdb_id'])

  split_counts = collections.Counter(case['split'] for case in cases)
  if split_counts != collections.Counter({split: 6 for split in SPLITS}):
    raise ToolError(f'manifest must have six cases per split: {split_counts}')
  return manifest, cases


def _candidate_mmcif_paths(
    case: Mapping[str, Any],
    manifest_dir: Path,
    raw_dir: Path | None,
    cache_dir: Path | None,
) -> list[Path]:
  filename_stem = f'{case["pdb_id"]}-assembly{case["assembly_id"]}'
  names = [f'{filename_stem}.cif', f'{filename_stem}.cif.gz']
  paths: list[Path] = []
  if case['mmcif']:
    manifest_path = Path(case['mmcif'])
    if not manifest_path.is_absolute():
      manifest_path = manifest_dir / manifest_path
    paths.append(manifest_path)
  if raw_dir is not None:
    paths.extend(raw_dir / name for name in names)
  if cache_dir is not None:
    paths.extend(cache_dir / 'mmcif' / name for name in names)
    paths.extend(cache_dir / 'downloads' / name for name in names)
  return paths


def _decompress_mmcif(data: bytes, path: Path) -> bytes:
  if data[:2] == b'\x1f\x8b':
    try:
      return gzip.decompress(data)
    except OSError as exc:
      raise ToolError(f'cannot decompress gzip mmCIF {path}: {exc}') from exc
  return data


def _download_bytes(url: str, attempts: int = 4) -> bytes:
  headers = {'User-Agent': 'flash-pairformer-cohort/1.0'}
  last_error: Exception | None = None
  for attempt in range(attempts):
    try:
      request = urllib.request.Request(url, headers=headers)
      with urllib.request.urlopen(request, timeout=30) as response:
        return response.read()
    except urllib.error.HTTPError as exc:
      if exc.code == 404:
        raise ToolError(f'RCSB assembly not found: {url}') from exc
      last_error = exc
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
      last_error = exc
    if attempt + 1 < attempts:
      time.sleep(0.5 * (2**attempt))
  raise ToolError(f'cannot download {url}: {last_error}')


def _resolve_mmcif(
    case: Mapping[str, Any],
    manifest_dir: Path,
    raw_dir: Path | None,
    cache_dir: Path | None,
    allow_download: bool,
) -> dict[str, Any]:
  candidates = _candidate_mmcif_paths(case, manifest_dir, raw_dir, cache_dir)
  local_path = next((path for path in candidates if path.is_file()), None)
  downloaded = False
  url = case['mmcif_url'] or RCSB_ASSEMBLY_URL.format(
      pdb_id=case['pdb_id'], assembly_id=case['assembly_id']
  )

  if local_path is None:
    if not allow_download:
      searched = ', '.join(str(path) for path in candidates) or '<none>'
      raise ToolError(
          f'{case["pdb_id"]}: assembly mmCIF cache miss; searched {searched}'
      )
    if cache_dir is None:
      raise ToolError(f'{case["pdb_id"]}: --cache-dir is required to download')
    data = _download_bytes(url)
    suffix = Path(urllib.parse.urlparse(url).path).suffix or '.cif'
    if suffix == '.gz':
      cache_name = (
          f'{case["pdb_id"]}-assembly{case["assembly_id"]}.cif.gz'
      )
    else:
      cache_name = f'{case["pdb_id"]}-assembly{case["assembly_id"]}.cif'
    local_path = cache_dir / 'downloads' / cache_name
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(data)
    downloaded = True

  raw_data = local_path.read_bytes()
  mmcif_data = _decompress_mmcif(raw_data, local_path)
  try:
    mmcif_text = mmcif_data.decode('utf-8')
  except UnicodeDecodeError as exc:
    raise ToolError(f'{case["pdb_id"]}: mmCIF is not UTF-8: {exc}') from exc

  digest = _sha256_bytes(mmcif_data)
  if case['mmcif_sha256'] and digest != case['mmcif_sha256']:
    raise ToolError(
        f'{case["pdb_id"]}: mmCIF SHA-256 mismatch: expected '
        f'{case["mmcif_sha256"]}, got {digest}'
    )

  return {
      'path': local_path,
      'downloaded': downloaded,
      'url': url,
      'sha256': digest,
      'raw_sha256': _sha256_bytes(raw_data),
      'compressed': raw_data[:2] == b'\x1f\x8b',
      'text': mmcif_text,
  }


def _parse_assembly_cif(
    cif: CifData,
    case: Mapping[str, Any],
) -> dict[str, Any]:
  entity_ids = cif.values('_entity_poly.entity_id')
  entity_types = cif.values('_entity_poly.type')
  sequences = cif.values('_entity_poly.pdbx_seq_one_letter_code_can')
  strand_sets = cif.values('_entity_poly.pdbx_strand_id')
  if not entity_ids:
    raise ToolError(f'{case["pdb_id"]}: mmCIF has no _entity_poly rows')
  if not (
      len(entity_ids) == len(entity_types) == len(sequences) == len(strand_sets)
  ):
    raise ToolError(f'{case["pdb_id"]}: inconsistent _entity_poly columns')

  entity_rows = cif.rows([
      '_entity.id',
      '_entity.type',
      '_entity.pdbx_number_of_molecules',
      '_entity.pdbx_description',
  ]) if cif.values('_entity.id') else []
  entity_by_id = {row['_entity.id']: row for row in entity_rows}

  atom_label_asym = cif.values('_atom_site.label_asym_id')
  atom_label_entity = cif.values('_atom_site.label_entity_id')
  atom_auth_asym = cif.values('_atom_site.auth_asym_id')
  atom_entity_types: dict[str, set[str]] = collections.defaultdict(set)
  label_chains_by_entity: dict[str, list[str]] = collections.defaultdict(list)
  auth_by_label: dict[str, str] = {}
  for label_asym, label_entity, auth_asym in zip(
      atom_label_asym, atom_label_entity, atom_auth_asym, strict=True
  ):
    atom_entity_types[label_entity].add(label_asym)
    if label_asym not in label_chains_by_entity[label_entity]:
      label_chains_by_entity[label_entity].append(label_asym)
    auth_by_label.setdefault(label_asym, auth_asym)

  protein_entities: list[dict[str, Any]] = []
  non_protein_entities: list[dict[str, Any]] = []
  expected_chain_instances = 0
  for entity_id, entity_type, sequence, strands in zip(
      entity_ids, entity_types, sequences, strand_sets, strict=True
  ):
    strand_ids = [value for value in strands.split(',') if value]
    if not strand_ids:
      raise ToolError(f'{case["pdb_id"]}: entity {entity_id} has no strand IDs')
    if len(set(strand_ids)) != len(strand_ids):
      raise ToolError(
          f'{case["pdb_id"]}: entity {entity_id} repeats assembly strand IDs'
      )
    sequence = _normalise_sequence(sequence)
    label_chains = label_chains_by_entity.get(entity_id, [])
    if not label_chains:
      raise ToolError(
          f'{case["pdb_id"]}: polymer entity {entity_id} has no atom_site '
          'chain instances'
      )
    if len(label_chains) != len(strand_ids):
      raise ToolError(
          f'{case["pdb_id"]}: entity {entity_id} has {len(label_chains)} '
          f'pre-expanded atom_site chains but {len(strand_ids)} declared '
          'strand IDs'
      )
    entity_info = {
        'entity_id': entity_id,
        'entity_poly_type': entity_type,
        'strand_ids': label_chains,
        'declared_strand_ids': strand_ids,
        'sequence': sequence,
        'sequence_sha256': _sha256_bytes(sequence.encode('ascii')),
        'sequence_length': len(sequence),
    }
    if entity_type != 'polypeptide(L)':
      raise ToolError(
          f'{case["pdb_id"]}: non-protein polymer entity {entity_id} has '
          f'type {entity_type!r}; this cohort is protein-only'
      )
    expected_chain_instances += len(label_chains)
    entity_info['polymer_entity_row'] = entity_by_id.get(entity_id)
    protein_entities.append(entity_info)

  if not protein_entities:
    raise ToolError(f'{case["pdb_id"]}: mmCIF has no protein chains')

  protein_label_chains = {
      chain
      for entity in protein_entities
      for chain in atom_entity_types.get(entity['entity_id'], set())
  }
  if len(protein_label_chains) != expected_chain_instances:
    raise ToolError(
        f'{case["pdb_id"]}: expanded assembly has '
        f'{len(protein_label_chains)} protein chain instances but entity_poly '
        f'lists {expected_chain_instances}'
    )

  declared_assembly_ids = cif.values('_pdbx_struct_assembly.id')
  requested_assembly = str(case['assembly_id'])
  if declared_assembly_ids and requested_assembly not in declared_assembly_ids:
    raise ToolError(
        f'{case["pdb_id"]}: requested assembly {requested_assembly} absent '
        f'from declared assemblies {declared_assembly_ids}'
    )

  assembly_gen_tags = [
      '_pdbx_struct_assembly_gen.assembly_id',
      '_pdbx_struct_assembly_gen.oper_expression',
      '_pdbx_struct_assembly_gen.asym_id_list',
  ]
  assembly_generators = [
      row for row in cif.rows(assembly_gen_tags)
      if row['_pdbx_struct_assembly_gen.assembly_id'] == requested_assembly
  ] if cif.values('_pdbx_struct_assembly_gen.assembly_id') else []

  oper_tags = [
      '_pdbx_struct_oper_list.id',
      '_pdbx_struct_oper_list.type',
      '_pdbx_struct_oper_list.name',
      '_pdbx_struct_oper_list.symmetry_operation',
  ]
  oper_tags.extend(
      f'_pdbx_struct_oper_list.matrix[{i}][{j}]'
      for i in (1, 2, 3) for j in (1, 2, 3)
  )
  oper_tags.extend(
      f'_pdbx_struct_oper_list.vector[{i}]' for i in (1, 2, 3)
  )
  operators = (
      cif.rows(oper_tags)
      if all(cif.values(tag) for tag in oper_tags) else []
  )

  ignored_entities = list(non_protein_entities)
  for entity_row in entity_rows:
    if entity_row['_entity.type'] != 'polymer':
      ignored_entities.append({
          'entity_id': entity_row['_entity.id'],
          'entity_type': entity_row['_entity.type'],
          'description': entity_row['_entity.pdbx_description'],
          'number_of_molecules': entity_row[
              '_entity.pdbx_number_of_molecules'
          ],
      })

  return {
      'protein_entities': protein_entities,
      'non_protein_entities': ignored_entities,
      'protein_chain_instance_count': len(protein_label_chains),
      'assembly': {
          'id': requested_assembly,
          'source_kind': 'rcsb_pre_expanded_assembly_mmcif',
          'coordinates_already_expanded': True,
          'declared_assembly_ids': declared_assembly_ids,
          'assembly_generators': assembly_generators,
          'operator_list': operators,
          'transform_policy': (
              'Consume the RCSB pre-expanded assembly coordinates directly; '
              'operators are recorded as provenance and not reapplied.'
          ),
      },
      'auth_asym_by_label_asym': auth_by_label,
  }


def _build_prepared_input(
    case: Mapping[str, Any],
    assembly: Mapping[str, Any],
    seeds: Sequence[int],
) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
  sequences: list[dict[str, Any]] = []
  chain_map: list[dict[str, Any]] = []
  chain_index = 0
  for entity in assembly['protein_entities']:
    af3_ids = []
    for source_chain in entity['strand_ids']:
      af3_id = _make_chain_id(chain_index)
      chain_index += 1
      af3_ids.append(af3_id)
      chain_map.append({
          'af3_chain_id': af3_id,
          'source_label_asym_id': source_chain,
          'source_auth_asym_id': assembly['auth_asym_by_label_asym'].get(
              source_chain
          ),
          'entity_id': entity['entity_id'],
          'sequence_length': entity['sequence_length'],
      })
    sequences.append({
        'protein': {
            'id': af3_ids,
            'sequence': entity['sequence'],
            'description': (
                f'RCSB {case["pdb_id"]} assembly {case["assembly_id"]} '
                f'entity {entity["entity_id"]}'
            ),
        }
    })

  token_count = sum(
      entity['sequence_length'] * len(entity['strand_ids'])
      for entity in assembly['protein_entities']
  )
  prepared = {
      'name': f'{case["pdb_id"]}_assembly{case["assembly_id"]}',
      'modelSeeds': list(seeds),
      'dialect': 'alphafold3',
      'version': 1,
      'sequences': sequences,
  }
  return prepared, chain_map, token_count


def _metadata_token_count_from_json(value: Any) -> int | None:
  """Finds an actual (not padded) AF3 token count in JSON metadata."""
  if isinstance(value, dict):
    for key in ('token_chain_ids', 'token_residues'):
      if isinstance(value.get(key), list):
        return len(value[key])
    for key in ('num_tokens', 'seq_length'):
      candidate = value.get(key)
      if isinstance(candidate, int) and not isinstance(candidate, bool):
        return candidate
    for nested in value.values():
      if isinstance(nested, (dict, list)):
        found = _metadata_token_count_from_json(nested)
        if found is not None:
          return found
  elif isinstance(value, list):
    for nested in value:
      if isinstance(nested, (dict, list)):
        found = _metadata_token_count_from_json(nested)
        if found is not None:
          return found
  return None


def _metadata_token_count_from_npz(path: Path) -> int | None:
  try:
    import numpy as np  # pylint: disable=import-outside-toplevel
  except ImportError:
    return None
  try:
    with np.load(path, allow_pickle=False) as arrays:
      for key in ('token_chain_ids', 'token_residues'):
        if key in arrays:
          return int(arrays[key].shape[0])
      for key in ('num_tokens', 'seq_length'):
        if key in arrays:
          array = np.asarray(arrays[key])
          if array.size == 1 and np.issubdtype(array.dtype, np.integer):
            return int(array.reshape(()))
  except (OSError, ValueError, KeyError):
    return None
  return None


def _metadata_token_count(path: Path) -> int | None:
  if path.suffix == '.npz':
    return _metadata_token_count_from_npz(path)
  if path.suffix in ('.json', '.gz'):
    try:
      if path.suffix == '.gz':
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
          value = json.load(stream)
      else:
        value = _read_json(path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ToolError):
      return None
    return _metadata_token_count_from_json(value)
  return None


def _scan_observed_token_counts(
    verify_root: Path,
    case: Mapping[str, Any],
) -> list[dict[str, Any]]:
  case_root = verify_root / case['case_id']
  if case_root.is_dir():
    candidates = list(case_root.rglob('*'))
  else:
    needle = case['case_id'].lower()
    candidates = [
        path for path in verify_root.rglob('*')
        if needle in str(path).lower()
    ]
  observations: list[dict[str, Any]] = []
  for path in sorted(candidates):
    if not path.is_file() or path.suffix not in ('.json', '.npz', '.gz'):
      continue
    if path.suffix == '.gz' and not path.name.endswith('.json.gz'):
      continue
    count = _metadata_token_count(path)
    if count is None:
      continue
    observations.append({
        'path': str(path),
        'sha256': _sha256_file(path),
        'token_count': count,
    })
  return observations


def _verify_observed_tokens(
    verify_root: Path | None,
    case: Mapping[str, Any],
    prepared_token_count: int,
) -> tuple[int, list[dict[str, Any]], bool]:
  if verify_root is None:
    return prepared_token_count, [], False
  observations = _scan_observed_token_counts(verify_root, case)
  if not observations:
    return prepared_token_count, [], False
  counts = {observation['token_count'] for observation in observations}
  if len(counts) != 1:
    raise ToolError(
        f'{case["pdb_id"]}: inconsistent observed AF3 token counts {sorted(counts)}'
    )
  observed = counts.pop()
  if observed != prepared_token_count:
    raise ToolError(
        f'{case["pdb_id"]}: featurised/observed token count {observed} != '
        f'prepared protein token count {prepared_token_count}'
    )
  return observed, observations, True


def _parse_seed_list(value: str) -> list[int]:
  seeds: list[int] = []
  for item in value.split(','):
    item = item.strip()
    if not item:
      continue
    try:
      seed = int(item)
    except ValueError as exc:
      raise ToolError(f'invalid seed {item!r}') from exc
    if not 0 <= seed <= 2**32 - 1:
      raise ToolError(f'seed {seed} is outside the AF3 uint32 range')
    seeds.append(seed)
  if not seeds:
    raise ToolError('at least one seed is required')
  if len(set(seeds)) != len(seeds):
    raise ToolError(f'duplicate seeds: {seeds}')
  return seeds


def build_cohort(
    manifest_path: Path,
    out_dir: Path,
    raw_dir: Path | None,
    cache_dir: Path | None,
    download: bool,
    verify_token_root: Path | None,
    seeds: Sequence[int],
) -> dict[str, Any]:
  manifest, cases = load_manifest(manifest_path)
  manifest_dir = manifest_path.resolve().parent
  records: list[dict[str, Any]] = []
  stratum_counts: dict[str, collections.Counter[str]] = {
      split: collections.Counter() for split in SPLITS
  }

  for case in cases:
    source = _resolve_mmcif(
        case, manifest_dir, raw_dir, cache_dir, allow_download=download
    )
    cif = CifData(source['text'])
    assembly = _parse_assembly_cif(cif, case)
    prepared, chain_map, prepared_tokens = _build_prepared_input(
        case, assembly, seeds
    )
    af3_input_validation = _validate_af3_input_if_available(prepared)
    actual_tokens, observations, observed = _verify_observed_tokens(
        verify_token_root, case, prepared_tokens
    )
    stratum = stratum_for_tokens(actual_tokens)
    if case['declared_stratum'] and case['declared_stratum'] != stratum:
      raise ToolError(
          f'{case["pdb_id"]}: declared stratum {case["declared_stratum"]} != '
          f'actual {stratum} for {actual_tokens} tokens'
      )
    if case['expected_tokens'] is not None and (
        case['expected_tokens'] != actual_tokens
    ):
      raise ToolError(
          f'{case["pdb_id"]}: declared expected_tokens '
          f'{case["expected_tokens"]} != actual prepared token count '
          f'{actual_tokens}'
      )
    stratum_counts[case['split']][stratum] += 1

    prepared_path = out_dir / 'inputs' / f'{case["case_id"]}.json'
    prepared_sha256 = _write_json(prepared_path, prepared)
    records.append({
        'case_id': case['case_id'],
        'pdb_id': case['pdb_id'],
        'split': case['split'],
        'assembly_id': case['assembly_id'],
        'stratum': stratum,
        'token_count': actual_tokens,
        'token_count_source': {
            'kind': (
                'af3_metadata' if observed else
                'prepared_protein_sequence_length'
            ),
            'verified_from_featurised_metadata': observed,
            'observations': observations,
            'pdb_monomer_length_used': False,
            'padded_bucket_used': False,
        },
        'declared_expected_tokens': case['expected_tokens'],
        'prepared_json': str(prepared_path),
        'prepared_json_sha256': prepared_sha256,
        'af3_input_validation': af3_input_validation,
        'mmcif': {
            'path': str(source['path']),
            'url': source['url'],
            'downloaded': source['downloaded'],
            'compressed_on_disk': source['compressed'],
            'raw_sha256': source['raw_sha256'],
            'mmcif_sha256': source['sha256'],
        },
        'assembly': {
            **assembly['assembly'],
            'chain_instances': chain_map,
            'protein_chain_instance_count': assembly[
                'protein_chain_instance_count'
            ],
            'ignored_entities': assembly['non_protein_entities'],
        },
        'sequences': [
            {
                'entity_id': entity['entity_id'],
                'length': entity['sequence_length'],
                'sha256': entity['sequence_sha256'],
                'source_strand_ids': entity['strand_ids'],
            }
            for entity in assembly['protein_entities']
        ],
    })

  for split in SPLITS:
    for stratum in TOKEN_STRATA:
      if stratum_counts[split][stratum] != 2:
        raise ToolError(
            f'{split}/{stratum} has {stratum_counts[split][stratum]} cases, '
            'expected exactly 2'
        )

  index = {
      'schema_version': 1,
      'cohort_id': manifest.get(
          'cohort_id', 'flashpairformer-public-protein-assembly1-v1'
      ),
      'manifest_path': str(manifest_path.resolve()),
      'manifest_sha256': _sha256_file(manifest_path),
      'token_count_policy': (
          'Sum full AF3 prepared protein-chain residues across explicit '
          'assembly instances. Padded buckets and PDB monomer lengths are '
          'never used.'
      ),
      'strata': {
          split: dict(stratum_counts[split]) for split in SPLITS
      },
      'cases': records,
  }
  index_path = out_dir / 'index.json'
  _write_json(index_path, index)
  return index


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      '--manifest',
      type=Path,
      default=Path(__file__).with_name('cohort_manifest.json'),
      help='JSON manifest with exactly twelve cases (default: %(default)s)',
  )
  parser.add_argument(
      '--out-dir',
      type=Path,
      required=True,
      help='write inputs/ and index.json below this directory',
  )
  parser.add_argument(
      '--raw-dir',
      type=Path,
      help='directory containing PDB-ID-assemblyN.cif[.gz] files',
  )
  parser.add_argument(
      '--cache-dir',
      type=Path,
      help='download cache (default: <out-dir>/cache when downloading)',
  )
  parser.add_argument(
      '--download',
      action='store_true',
      help='download missing assemblies from files.rcsb.org with retries',
  )
  parser.add_argument(
      '--verify-token-root',
      type=Path,
      help=(
          'optional AF3 feature/output root; token metadata such as '
          'token_chain_ids, token_residues, num_tokens or seq_length is '
          'checked against the prepared sequences'
      ),
  )
  parser.add_argument(
      '--seeds',
      default='1,2,3,4,5,6',
      help='comma-separated modelSeeds for generated AF3 JSON (default: %(default)s)',
  )
  return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
  args = _parse_args(argv)
  try:
    seeds = _parse_seed_list(args.seeds)
    cache_dir = args.cache_dir
    if cache_dir is None and args.download:
      cache_dir = args.out_dir / 'cache'
    index = build_cohort(
        manifest_path=args.manifest,
        out_dir=args.out_dir,
        raw_dir=args.raw_dir,
        cache_dir=cache_dir,
        download=args.download,
        verify_token_root=args.verify_token_root,
        seeds=seeds,
    )
  except ToolError as exc:
    print(f'error: {exc}', file=sys.stderr)
    return 2

  counts = collections.Counter(
      (case['split'], case['stratum']) for case in index['cases']
  )
  summary = ', '.join(
      f'{split}/{stratum}={counts[(split, stratum)]}'
      for split in SPLITS for stratum in TOKEN_STRATA
  )
  print(f'ok: 12 cases ({summary}) -> {args.out_dir / "index.json"}')
  return 0


if __name__ == '__main__':
  raise SystemExit(main())
