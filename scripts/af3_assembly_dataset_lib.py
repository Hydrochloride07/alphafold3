"""Small, dependency-free mmCIF utilities for benign AF3 assembly fixtures."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


def canonical_json(value: Any) -> str:
  return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(content: bytes) -> str:
  return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open("rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
      digest.update(chunk)
  return digest.hexdigest()


def write_json_if_changed(path: Path, value: Any) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  content = (canonical_json(value) + "\n").encode()
  if path.exists():
    if path.read_bytes() == content:
      return
    raise FileExistsError(f"Refusing to overwrite different existing file: {path}")
  with path.open("xb") as handle:
    handle.write(content)


def _tokens(text: str) -> Iterable[tuple[str, bool]]:
  lines = text.splitlines(keepends=True)
  index = 0
  while index < len(lines):
    line = lines[index].rstrip("\r\n")
    if line.startswith(";"):
      multiline = [line[1:]]
      index += 1
      while index < len(lines) and not lines[index].startswith(";"):
        multiline.append(lines[index].rstrip("\r\n"))
        index += 1
      if index == len(lines):
        raise ValueError("Unterminated mmCIF multiline value")
      yield "\n".join(multiline), False
      index += 1
      continue
    position = 0
    while position < len(line):
      if line[position].isspace():
        position += 1
        continue
      if line[position] == "#":
        break
      if line[position] in "'\"":
        quote = line[position]
        end = position + 1
        while end < len(line):
          candidate = line.find(quote, end)
          if candidate < 0:
            raise ValueError("Unterminated quoted mmCIF value")
          if candidate + 1 == len(line) or line[candidate + 1].isspace():
            break
          end = candidate + 1
        else:
          raise ValueError("Unterminated quoted mmCIF value")
        if candidate + 1 < len(line) and line[candidate + 1] == "#":
          raise ValueError("Missing whitespace after quoted mmCIF value")
        yield line[position + 1 : candidate], False
        position = candidate + 1
        continue
      start = position
      while position < len(line) and not line[position].isspace():
        position += 1
      value = line[start:position]
      yield value, True
    index += 1


def parse_cif(text: str) -> dict[str, dict[str, list[str]]]:
  """Return data blocks mapping lowercase tags to string values."""
  tokens = list(_tokens(text))
  blocks: dict[str, dict[str, list[str]]] = {}
  current: dict[str, list[str]] | None = None
  index = 0
  while index < len(tokens):
    value, control = tokens[index]
    lowered = value.lower()
    if control and lowered.startswith("data_"):
      name = value[5:]
      current = blocks.setdefault(name, {})
      index += 1
    elif current is None:
      index += 1
    elif control and lowered == "loop_":
      index += 1
      tags: list[str] = []
      while index < len(tokens) and tokens[index][1] and tokens[index][0].startswith("_"):
        tags.append(tokens[index][0].lower())
        index += 1
      if not tags:
        raise ValueError("Empty mmCIF loop")
      values: list[str] = []
      while index < len(tokens):
        item, item_control = tokens[index]
        item_lower = item.lower()
        if item_control and (
          item_lower.startswith("data_")
          or item_lower.startswith("save_")
          or item_lower in {"loop_", "stop_", "global_"}
          or item.startswith("_")
        ):
          break
        values.append(item)
        index += 1
      if len(values) % len(tags):
        raise ValueError(f"Ragged mmCIF loop for {tags[0]}")
      for column, tag in enumerate(tags):
        current.setdefault(tag, []).extend(values[column :: len(tags)])
    elif control and value.startswith("_"):
      tag = lowered
      if index + 1 >= len(tokens):
        raise ValueError(f"Missing value for {tag}")
      next_value, next_control = tokens[index + 1]
      if next_control and (next_value.startswith("_") or next_value.lower() in {"data_", "loop_", "save_", "stop_", "global_"} or next_value.lower().startswith("data_") or next_value.lower().startswith("save_")):
        raise ValueError(f"Missing value for {tag}")
      current.setdefault(tag, []).append(tokens[index + 1][0])
      index += 2
    else:
      index += 1
  return blocks


def first_block(path: Path) -> dict[str, list[str]]:
  blocks = parse_cif(path.read_text(encoding="utf-8"))
  if len(blocks) != 1:
    raise ValueError(f"Expected one mmCIF data block in {path}, found {len(blocks)}")
  return next(iter(blocks.values()))


def loop_rows(block: dict[str, list[str]], prefix: str) -> list[dict[str, str]]:
  tags = sorted(tag for tag in block if tag.startswith(prefix))
  if not tags:
    return []
  lengths = {len(block[tag]) for tag in tags}
  if len(lengths) != 1:
    raise ValueError(f"Inconsistent columns for {prefix}: {lengths}")
  return [
    {tag[len(prefix) :]: block[tag][index] for tag in tags}
    for index in range(len(block[tags[0]]))
  ]


def category_rows(block: dict[str, list[str]], prefix: str) -> list[dict[str, str]]:
  rows = loop_rows(block, prefix)
  if rows:
    return rows
  tags = sorted(tag for tag in block if tag.startswith(prefix))
  values = [block[tag] for tag in tags]
  if values and all(len(items) == 1 for items in values):
    return [{tag[len(prefix) :]: block[tag][0] for tag in tags}]
  return []


def entity_sequences(block: dict[str, list[str]]) -> dict[str, dict[str, str]]:
  result = {}
  for row in loop_rows(block, "_entity_poly."):
    sequence = re.sub(r"\s+", "", row.get("pdbx_seq_one_letter_code_can", row.get("seq_one_letter_code_can", "")))
    result[row["entity_id"]] = {
        "sequence": sequence,
        "canonical_sequence": sequence,
        "seq_one_letter_code": re.sub(r"\s+", "", row.get("pdbx_seq_one_letter_code", row.get("seq_one_letter_code", ""))),
    }
  return result


def chain_entities(block: dict[str, list[str]]) -> dict[str, str]:
  return {row["id"]: row["entity_id"] for row in loop_rows(block, "_struct_asym.")}


@dataclass(frozen=True)
class Atom:
  label_asym_id: str
  auth_asym_id: str
  label_entity_id: str
  label_seq_id: str
  auth_seq_id: str
  insertion_code: str
  comp_id: str
  atom_id: str
  element: str
  xyz: tuple[float, float, float]


def read_atoms(path: Path) -> list[Atom]:
  block = first_block(path)
  atoms = []
  for row in loop_rows(block, "_atom_site."):
    atoms.append(
        Atom(
            label_asym_id=row["label_asym_id"],
            auth_asym_id=row.get("auth_asym_id", row["label_asym_id"]),
            label_entity_id=row.get("label_entity_id", "?"),
            label_seq_id=row.get("label_seq_id", "."),
            auth_seq_id=row.get("auth_seq_id", "."),
            insertion_code=row.get("pdbx_pdb_ins_code", "?"),
            comp_id=row["label_comp_id"],
            atom_id=row["label_atom_id"],
            element=re.sub(r"[^A-Za-z]", "", row.get("type_symbol", row["label_atom_id"])).upper(),
            xyz=(float(row["cartn_x"]), float(row["cartn_y"]), float(row["cartn_z"])),
        )
    )
  return atoms


def is_heavy(atom: Atom) -> bool:
  return atom.element not in {"H", "D", "T"}


def residue_key(atom: Atom) -> tuple[str, str, str, str, str]:
  return (
      atom.label_asym_id,
      atom.label_seq_id,
      atom.auth_seq_id,
      atom.insertion_code,
      atom.comp_id,
  )


def native_interfaces(
  atoms: list[Atom], receptor_chains: Iterable[str], partner_chains: Iterable[str]
) -> list[dict[str, Any]]:
  """Compute experimental heavy-atom contacts; never add crystal mates."""
  by_chain: dict[str, list[Atom]] = defaultdict(list)
  for atom in atoms:
    if is_heavy(atom):
      by_chain[atom.label_asym_id].append(atom)
  interfaces = []
  for receptor in receptor_chains:
    for partner in partner_chains:
      atom_pairs = 0
      receptor_residues: set[tuple[str, str, str, str, str]] = set()
      partner_residues: set[tuple[str, str, str, str, str]] = set()
      minimum_squared = float("inf")
      for left in by_chain[receptor]:
        for right in by_chain[partner]:
          squared = sum((left.xyz[axis] - right.xyz[axis]) ** 2 for axis in range(3))
          if squared <= 4.5**2:
            atom_pairs += 1
            receptor_residues.add(residue_key(left))
            partner_residues.add(residue_key(right))
            minimum_squared = min(minimum_squared, squared)
      if atom_pairs:
        interfaces.append(
            {
                "receptor_chain": receptor,
                "partner_chain": partner,
                "distance_cutoff_angstrom": 4.5,
                "atom_pairs": atom_pairs,
                "minimum_distance_angstrom": minimum_squared**0.5,
                "receptor_contact_residues": len(receptor_residues),
                "partner_contact_residues": len(partner_residues),
                "receptor_contact_residue_ids": sorted(receptor_residues),
                "partner_contact_residue_ids": sorted(partner_residues),
            }
        )
  contacted_chains = [
      chain
      for chain in receptor_chains
      if any(item["receptor_chain"] == chain and item["receptor_contact_residues"] >= 3 for item in interfaces)
  ]
  for interface in interfaces:
    interface["cross_chain_pocket"] = len(contacted_chains) >= 2
  return interfaces
