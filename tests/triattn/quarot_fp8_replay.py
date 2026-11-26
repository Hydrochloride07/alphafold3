#!/usr/bin/env python3
"""Run the frozen verifier with one-term QuaRot FP8 E4M3FN QK."""

import argparse
from functools import partial
import json
from pathlib import Path

import quarot_replay
import verify

from mod.triattn import sageattention2pp_qk_quarot_fp8 as kernel


SPEC = 'mod.triattn.sageattention2pp_qk_quarot_fp8:replay_attention'


def main(argv=None):
  parser = argparse.ArgumentParser(
      description=__doc__,
      epilog='Verifier options include --all or --input / --direction / --i, '
             '--capture-root, and --visualize.',
      allow_abbrev=False,
  )
  parser.add_argument('--rotation', choices=kernel.quarot.ROTATIONS, default='identity')
  parser.add_argument('--rotation-seed', type=int, default=0)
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
      argparse.Namespace(**vars(args), compensation='none'), verifier_args,
  )
  metadata.pop('int8_qk_dots_per_tile')
  metadata.update(
      qk_operand_dtype=kernel.FP8_DTYPE.name,
      qk_scale_dtype='float32',
      qk_scale='per-token absmax / 448, with 1.0 for zero scale',
      qk_code_range=[-kernel.FP8_LIMIT, kernel.FP8_LIMIT],
      qk_compute_dtype='float32',
      qk_accumulator_dtype='float32',
      qk_dots_per_tile=1,
  )
  metadata['source_sha256'].update({
      path.name: verify.sha256(path)
      for path in map(Path, (__file__, kernel.__file__, kernel.tile.__file__))
  })
  token = kernel.replay_kernel.set(partial(
      kernel.attention, rotation=args.rotation, rotation_seed=args.rotation_seed,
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
