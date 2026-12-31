"""The native duplex FP32 softmax and visual attention scores."""

import torch


def _shared_attention(query, key, value, scale, mask, start, end, history_weights=None):
    """Use one causal FP32 softmax for output and the media query scores."""
    _, heads, nq, dim = query.shape
    groups, nk = key.shape[1:3]
    grouped = query[0].reshape(groups, -1, dim).float()
    logits = torch.bmm(grouped, key[0].float().transpose(1, 2)).reshape(heads, nq, nk)
    logits.mul_(scale)
    if mask is None:
        positions = torch.arange(nk, device=query.device)
        logits.masked_fill_(positions[None, :] > positions[-nq:, None], -torch.inf)
    elif mask.dtype == torch.bool:
        logits.masked_fill_(~mask[0, ..., :nk], -torch.inf)
    else:
        logits.add_(mask[0, ..., :nk])
    probability = logits.softmax(-1)
    importance = probability[:, start:end].sum(dim=(0, 1)) / heads
    if history_weights is not None:
        probability[..., :history_weights.numel()].mul_(history_weights)
        probability.div_(probability.sum(-1, keepdim=True))
    output = torch.bmm(probability.reshape(groups, -1, nk), value[0].float())
    output = output.reshape(1, heads, nq, dim).transpose(1, 2).contiguous().to(query.dtype)
    return output, importance
