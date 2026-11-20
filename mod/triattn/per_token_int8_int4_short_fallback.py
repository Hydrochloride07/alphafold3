"""Use INT8 residuals at the frozen short length, INT4 residuals elsewhere."""
from mod.triattn import per_token_int8_int4 as mixed
from mod.triattn import sageattention2pp_per_token_recycle as int8

prior_key_skip = mixed.prior_key_skip


def attention(*, query, key, value, bias, mask, scale):
  kernel = int8.attention if query.shape[1] == 128 else mixed.attention
  return kernel(query=query, key=key, value=value, bias=bias, mask=mask, scale=scale)
