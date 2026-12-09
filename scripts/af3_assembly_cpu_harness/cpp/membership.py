"""Compatibility wrapper for the stock AF3 membership binding.

The installed extension predates object-array support.  Integer inputs stay on
that native implementation; object inputs use the same documented NumPy
semantics without modifying the baseline installation.
"""

from __future__ import annotations

import numpy as np


def configure(native_module):
  native_isin = native_module.isin

  def isin(array, test_elements, *, invert=False):
    values = np.asarray(array)
    if values.ndim == 1 and np.issubdtype(values.dtype, np.signedinteger):
      if isinstance(test_elements, np.ndarray):
        test_elements = set(test_elements.tolist())
      return native_isin(values, test_elements, invert=invert)
    if isinstance(test_elements, (set, frozenset)):
      test_elements = np.asarray(list(test_elements), dtype=values.dtype)
    return np.isin(values, test_elements, invert=invert)

  return isin
