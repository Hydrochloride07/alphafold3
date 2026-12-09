"""NumPy-compatible indexing functions used by AF3 structure tables."""

from __future__ import annotations

import numpy as np


def _as_int64(value) -> np.ndarray:
  array = np.asarray(value)
  if array.ndim != 1 or not np.issubdtype(array.dtype, np.signedinteger):
    raise IndexError("Keys must be 1D signed-integer arrays.")
  return array.astype(np.int64, copy=False)


def index_of(keys, table_keys) -> np.ndarray:
  keys64 = _as_int64(keys)
  table64 = _as_int64(table_keys)
  if keys64.size == 0:
    return np.empty(0, dtype=np.int64)
  table_is_unique = table64.size == np.unique(table64).size
  if table_is_unique:
    positions = np.searchsorted(table64, keys64)
    present = (positions < table64.size) & (
        table64[np.minimum(positions, table64.size - 1)] == keys64
        if table64.size
        else False
    )
  else:
    lookup = {int(key): index for index, key in reversed(list(enumerate(table64)))}
    present = np.fromiter(
        (int(key) in lookup for key in keys64),
        dtype=bool,
        count=keys64.size,
    )
    positions = np.fromiter(
        (lookup.get(int(key), -1) for key in keys64),
        dtype=np.int64,
        count=keys64.size,
    )
  if not np.all(present):
    raise IndexError("Keys missing from table.")
  return positions


def nonzero_indices(mask) -> np.ndarray | None:
  array = np.asarray(mask)
  if array.dtype != np.bool_ or array.ndim != 1:
    raise IndexError("Mask must be a 1D bool array.")
  indices = np.flatnonzero(array)
  return None if indices.size == array.size else indices


def _validate_values(values, table_keys) -> np.ndarray:
  array = np.asarray(values)
  if array.ndim != 1 or array.size != table_keys.size:
    raise ValueError("values must be a 1D array matching table_keys.")
  if array.dtype.kind not in {"O", "b", "i", "u", "f"}:
    raise TypeError("values must be object, bool, integer, or floating arrays.")
  if not array.flags.c_contiguous:
    raise ValueError("values must be C-contiguous.")
  return array


def take_by_key(values, keys, table_keys) -> np.ndarray:
  values_array = _validate_values(values, np.asarray(table_keys))
  indices = index_of(keys, table_keys)
  return values_array[indices]
