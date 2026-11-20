"""Replay a three-term mixed-width candidate with the existing per-token CLI."""
import sys
from unittest.mock import patch

import per_token_recycle_experiment as experiment
from mod.triattn import per_token_int8_int4 as kernel


if __name__ == '__main__':
  if '--short-int8' in sys.argv:
    sys.argv.remove('--short-int8')
    from mod.triattn import per_token_int8_int4_short_fallback as kernel
  with patch.object(experiment, 'kernel', kernel), patch.object(
      experiment, 'SPEC', kernel.__name__ + ':attention'
  ):
    raise SystemExit(experiment.main())
