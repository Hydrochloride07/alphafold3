#!/usr/bin/env python3
"""Select a QuaRot ablation and run the standard frozen accuracy verifier."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import verify

from mod.triattn import sageattention2pp_qk_quarot as kernel


SPEC = 'mod.triattn.sageattention2pp_qk_quarot:replay_attention'


def config(args, verifier_args):
  matrices = kernel.rotation_matrices(args.rotation, args.rotation_seed, dtype='<f4')
  signs = None
  if args.rotation == 'hadamard':
    signs = kernel.rotation_signs(args.rotation_seed).tolist()
  q_components, k_components = kernel.qk_components(args.compensation)
  return {
      'rotation': args.rotation,
      'rotation_seed': args.rotation_seed,
      'compensation': args.compensation,
      'int8_qk_dots_per_tile': q_components + k_components - 1,
      'head_order': list(range(matrices.shape[0])),
      'head_dim': matrices.shape[-1],
      'matrix_layout': 'C order, [head, in_channel, out_channel]',
      'matrix_dtype': np.dtype('<f4').str,
      'matrix_sha256': hashlib.sha256(matrices.tobytes(order='C')).hexdigest(),
      'sign_generator': (
          'NumPy Generator(PCG64(seed)).integers(0, 2, size=(num_heads, head_dim), dtype=int8)'
          if signs is not None else None
      ),
      'sign_mapping': {'0': -1, '1': 1} if signs is not None else None,
      'signs': signs,
      'verifier_args': verifier_args,
      'source_sha256': {
          path.name: verify.sha256(path) for path in map(Path, (
              __file__, kernel.__file__, kernel.base.__file__, kernel.baseline.__file__,
              verify.__file__,
          ))
      },
  }


def main(argv=None):
  parser = argparse.ArgumentParser(
      description=__doc__,
      epilog='Verifier options include --all or --input / --direction / --i, '
             '--capture-root, and --visualize.',
      allow_abbrev=False,
  )
  parser.add_argument('--rotation', choices=kernel.ROTATIONS, default='hadamard')
  parser.add_argument('--rotation-seed', type=int, default=0)
  parser.add_argument('--compensation', choices=kernel.COMPENSATIONS, default='both')
  parser.add_argument('--output-dir', required=True, type=Path)
  args, forwarded = parser.parse_known_args(argv)
  if args.rotation_seed < 0:
    parser.error('--rotation-seed must be nonnegative')
  if any(flag.partition('=')[0] in {
      '--triangle_attention_kernel', '--prepare-accuracy-baseline'
  } for flag in forwarded):
    parser.error('QuaRot replay requires its own candidate kernel and the frozen baseline')
  verifier_args = [
      *forwarded, '--triangle_attention_kernel', SPEC, '--output-dir', str(args.output_dir),
  ]
  metadata = config(args, verifier_args)
  token = kernel.replay_kernel.set(partial(
      kernel.attention, rotation=args.rotation, rotation_seed=args.rotation_seed,
      compensation=args.compensation,
  ))
  try:
    status = verify.main(verifier_args)
  finally:
    kernel.replay_kernel.reset(token)
  config_path = args.output_dir.expanduser() / 'config.json'
  config_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
  return status


if __name__ == '__main__':
  raise SystemExit(main())
