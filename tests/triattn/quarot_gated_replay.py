#!/usr/bin/env python3
"""Run the frozen verifier with MSE-gated QuaRot first-order residual terms."""

import argparse
from functools import partial
import json
from pathlib import Path

import quarot_replay
import verify

from mod.triattn import sageattention2pp_qk_quarot_gated as kernel


SPEC = 'mod.triattn.sageattention2pp_qk_quarot_gated:replay_attention'


def cutoff(text):
  try:
    return kernel.normalize_cutoffs(json.loads(text))
  except (ValueError, OverflowError) as exc:
    raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
  parser = argparse.ArgumentParser(
      description=__doc__,
      epilog='Verifier options include --all or --input / --direction / --i, '
             '--capture-root, and --visualize.',
      allow_abbrev=False,
  )
  parser.add_argument('--rotation', choices=kernel.quarot.ROTATIONS, default='hadamard')
  parser.add_argument('--rotation-seed', type=int, default=0)
  parser.add_argument('--residual-bits', type=int, choices=tuple(sorted(kernel.RESIDUAL_LIMITS)), default=8)
  for operand in ('q', 'k'):
    parser.add_argument(
        f'--{operand}-mse', type=cutoff, metavar='JSON',
        help='Cutoff number or object keyed by sequence length. Omit for unconditional residual.',
    )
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
  metadata = quarot_replay.config(
      argparse.Namespace(**vars(args), compensation='both'), verifier_args,
  )
  metadata.pop('int8_qk_dots_per_tile')
  limit = int(kernel.RESIDUAL_LIMITS[args.residual_bits])
  metadata.update(
      main_bits=8, residual_bits=args.residual_bits, residual_codes=[-limit, limit],
      residual_carrier_dtype='int8', accumulator_dtype='int32',
      q_mse=args.q_mse, k_mse=args.k_mse, max_qk_dots_per_valid_tile=3,
      gate='Keep the residual if post-rotation main INT8 tile MSE > cutoff; '
           'null is unconditional.',
  )
  metadata['source_sha256'].update({
      path.name: verify.sha256(path)
      for path in map(Path, (__file__, kernel.__file__, kernel.tile.__file__))
  })
  token = kernel.replay_kernel.set(partial(
      kernel.attention, rotation=args.rotation, rotation_seed=args.rotation_seed,
      residual_bits=args.residual_bits, q_mse=args.q_mse, k_mse=args.k_mse,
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
