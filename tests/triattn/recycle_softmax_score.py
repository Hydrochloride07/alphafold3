"""Earlier-recycle K sensitivity proxy using P, V-O, Q norm and residual MSE."""

import argparse
from pathlib import Path

import numpy as np
import verify
from tile_residual_token_replay import CAPTURES


def score(q, k, v, b, valid, scale, mse):
  length, dim = q.shape
  kt, qt = 64, 128
  # Use model padding in query centering and in the max over output rows,
  # matching the frozen gate. O and P here are FP32 analytical approximations.
  qcenter = q.reshape(-1, qt, dim)
  qnorm = np.linalg.norm(qcenter - qcenter.mean(axis=1, keepdims=True), axis=2).reshape(-1)
  logits = (q @ k.T) * scale + b
  logits[:, ~valid] = -np.inf
  p = np.exp(logits - logits.max(axis=1, keepdims=True))
  p /= p.sum(axis=1, keepdims=True)
  o = p @ v
  norm_o = (o * o).sum(axis=1)
  norm_v = (v * v).sum(axis=1)
  result = np.full((len(mse), 2), np.nan)
  for ki in np.unique(np.flatnonzero(valid) // kt):
    sl = slice(ki * kt, (ki + 1) * kt)
    w = p[:, sl]
    mass = w.sum(axis=1)
    pv = w @ v[sl]
    spread = np.maximum(0, w @ norm_v[sl] - 2 * (pv * o).sum(axis=1) + mass * norm_o)
    factor = scale * np.sqrt(mse[ki]) * qnorm
    result[ki] = [np.max(factor * np.sqrt(mass * spread)), np.max(factor * mass)]
  return result


def collect(folder, out):
  out.mkdir(parents=True, exist_ok=True)
  for snap in sorted(folder.glob('*.npz')):
    with np.load(snap) as z:
      if int(z['recycle']) == 10:
        continue
      path = CAPTURES / str(z['source'])
      if verify.sha256(path) != str(z['sha256']):
        raise ValueError('Source hash mismatch')
      import json

      meta = json.loads(path.with_suffix('.json').read_text())['metadata']
      idx = z['i'] - meta['chunk_start']
      with np.load(path) as raw:
        q, k, v = (verify.decode_bfloat16(raw[n][idx]) for n in verify.QKV)
        bias = verify.decode_bfloat16(raw['bias'][0])
        keep = raw['mask'][idx, 0, 0]
      proxy = np.stack(
        [
          [
            score(
              q[j, :, h], k[j, :, h], v[j, :, h], bias[h], keep[j], meta['scale'], z['k_mse'][j, h]
            )
            for h in range(q.shape[2])
          ]
          for j in range(len(idx))
        ]
      )
      with (out / snap.name).open('xb') as f:
        np.savez_compressed(f, i=z['i'], proxy=proxy, source=z['source'], sha256=z['sha256'])
    print(snap.name, flush=True)


if __name__ == '__main__':
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('folder', type=Path)
  p.add_argument('out', type=Path)
  a = p.parse_args()
  collect(a.folder, a.out)
