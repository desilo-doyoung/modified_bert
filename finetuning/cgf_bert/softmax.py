"""The two attention-softmax variants used in this project.

``cgf_softmax`` is the division-free FHE-friendly approximation; ``exact_softmax``
is ordinary softmax with matching visible-mask semantics, used as the teacher in
distillation and as the ceiling in the exact-vs-CGF probe.
"""
import torch

# Damping factor on the 2nd-cumulant (variance) term of the log-sum-exp
# estimate. Re-swept under the reference recipe (frozen emb + linear decay +
# 5 ep) over 10 paired seeds: 0.65 is the robust optimum for CE fine-tuning
# (mean acc 0.819, std 0.009, no collapses). The neighbours 0.60 and 0.70 each
# collapse on some seed (the basin is narrow); >=0.85 over-subtracts. Note that
# under knowledge distillation the principled Gaussian value 0.5 is best (it
# matches exact softmax) — the empirical bump to 0.65 is a CE-only crutch.
VARIANCE_COEFF = 0.65


def visible_mask(mask, x):
    """Resolve an attention mask to a float 0/1 visible-token mask broadcastable
    over ``x``.

    Accepts either an additive attention mask (0 for visible, negative for
    masked) or a binary/bool visible mask. A bool mask is unambiguous; an
    all-zero additive mask (an unpadded, fully-visible sequence) is treated as
    fully visible rather than fully masked.
    """
    if mask is None:
        return torch.ones_like(x)

    mask = mask.to(device=x.device)
    if mask.dtype == torch.bool:
        return mask.to(dtype=x.dtype)

    if torch.is_floating_point(mask):
        if mask.numel() > 0 and mask.detach().min() < 0:
            return (mask >= 0).to(dtype=x.dtype)
        return mask.to(dtype=x.dtype)

    return (mask != 0).to(dtype=x.dtype)


def cgf_softmax(x, mask=None, dim=-1, coeff=None):
    """CGF-style softmax approximation using PyTorch-native differentiable ops.

    The normalization uses only the plaintext visible-token count instead of an
    input-dependent exp-sum division (the operation hardest to evaluate under
    FHE), and there is no max-subtraction/comparison.

    ``coeff`` overrides the global ``VARIANCE_COEFF`` damping on the variance
    term; it may be a scalar or a broadcastable tensor. After training it
    collapses to a fixed scalar, so it keeps the division-free / comparison-free
    FHE structure.
    """
    if coeff is None:
        coeff = VARIANCE_COEFF

    visible = visible_mask(mask, x)
    n_visible = visible.sum(dim=dim, keepdim=True).clamp_min(1.0)

    x_visible = x * visible
    mean = x_visible.sum(dim=dim, keepdim=True) / n_visible
    second_moment = (x.square() * visible).sum(dim=dim, keepdim=True) / n_visible
    variance = second_moment - mean.square()

    logits = x - mean - coeff * variance - n_visible.log()
    return logits.exp() * visible


def exact_softmax(x, mask=None, dim=-1, coeff=None):
    """Exact softmax with the same visible-mask semantics as ``cgf_softmax``:
    masked KEY positions are excluded (set to -inf before softmax). ``coeff`` is
    accepted for a uniform call signature and ignored."""
    if mask is not None:
        visible = visible_mask(mask, x).bool()
        not_visible = ~(visible.expand_as(x) if visible.shape != x.shape else visible)
        x = x.masked_fill(not_visible, float("-inf"))
    return torch.softmax(x, dim=dim)
