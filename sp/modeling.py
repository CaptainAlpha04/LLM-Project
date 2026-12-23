"""Memory-lean causal-LM loss for a 151k-vocabulary model on an 8 GB GPU.

Qwen2.5's vocabulary is 151,936 tokens, so the logits of one 2048-token
sequence are 1.2 GB in fp32. Liger's fused linear + cross-entropy kernel
computes the loss chunk by chunk from the final hidden states without ever
materialising the logits. Its auto-patching does not hook transformers 5.x,
so we call the kernel directly: run the decoder body, then fuse lm_head + CE.
"""

from __future__ import annotations

import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

_FLCE = LigerFusedLinearCrossEntropyLoss(ignore_index=-100, reduction="sum")


def causal_lm_loss(model, input_ids, labels, attention_mask=None, position_ids=None,
                   return_count: bool = False):
    """Mean next-token NLL over positions whose (shifted) label != -100."""
    body = model.get_base_model() if hasattr(model, "get_base_model") else model
    out = body.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                     use_cache=False)
    h = out.last_hidden_state[:, :-1, :].reshape(-1, out.last_hidden_state.size(-1))
    y = labels[:, 1:].reshape(-1)
    w = body.lm_head.weight
    total = _FLCE(w, h, y)
    n = (y != -100).sum()
    if return_count:
        return total, n
    return total / n.clamp(min=1)
