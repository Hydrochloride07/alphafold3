"""Vendored A100 Pallas kernels for the AF3 FlashPairformer port.

Source: Anthropic uplifting-biomolecular-modeling @ f4f62fa, ``common/opt_core/opt_core/kernels``
(``fpf_pallas/{triattn_pallas,trimul_pallas}.py`` plus ``fpf_pallas_serve.py``), with the NOTICE carried alongside.
The AF3 Haiku adapter imports these as ``triattn_pallas as A``, ``trimul_pallas as K``, ``fpf_pallas_serve as S``.
"""
