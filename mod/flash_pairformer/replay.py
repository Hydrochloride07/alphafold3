"""Entry points for the AF3 frozen triangle-attention verifier."""

from .kernels import fpf_pallas_serve, triattn_pallas


def _attention(*, query, key, value, bias, mask, scale, interpret):
    config = fpf_pallas_serve.attn_cfg(query.shape[1], cc="8.0")
    return triattn_pallas.flash_attention_bshd(
        query,
        key,
        value,
        bias,
        mask,
        scale=scale,
        bq=config["bq"],
        bk=config["bk"],
        num_warps=config["wa"],
        num_stages=config["sa"],
        interpret=interpret,
        pv_precision="bf16_split",
    )


def attention(*, query, key, value, bias, mask, scale):
    """Run the A100 Pallas core with the verifier's chunk layout."""
    return _attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
        interpret=False,
    )


def attention_interpret(*, query, key, value, bias, mask, scale):
    """Execute the Pallas program in JAX interpret mode for CPU validation."""
    return _attention(
        query=query, key=key, value=value, bias=bias, mask=mask, scale=scale,
        interpret=True,
    )
