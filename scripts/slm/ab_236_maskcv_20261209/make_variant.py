"""Build the masked-CV variant of the CURRENT master fit.py (#236 port).

Source: fit_head.py (master HEAD blob, verbatim bytes).
Patch: the five additive hunks of lane-236-maskcv
(ce70e317..b8943d69 fit.py), re-applied to today's file.
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "fit_head.py").read_text(encoding="utf-8")
assert src.startswith("\ufeff") is False

def sub(text: str, old: str, new: str, count: int = 1) -> str:
    assert text.count(old) == count, (text.count(old), old[:60])
    return text.replace(old, new)

# 1. FitComponents gains the mask field (lane hunk 1).
src = sub(src,
"""    differential: "Any" = None
""",
"""    differential: "Any" = None
    #: Optional boolean core mask on the sampling grid (issue #236). ``None``
    #: keeps the CV term full-frame, which is the historical behaviour.
    mask: "Any" = None
""")

# 2. build_fit_model signature (lane hunk 2).
src = sub(src,
"""                   lowfreq_gain_init=None):
""",
"""                   lowfreq_gain_init=None,
                   mask=None):
""")

# 3. FitComponents construction (lane hunk 3).
src = sub(src,
"""                        differential=differential)
""",
"""                        differential=differential,
                        mask=mask)
""")

# 4a. masked_cv_pair before fit_loss (lane hunk 4, verbatim).
src = sub(src,
"""def fit_loss(model, comps, radiometry_mode="exposure", iteration=0):
""",
'''def masked_cv_pair(p, target, mask):
    """Per-sample masked CV (``std / mean``) of prediction and measured frames.

    The differentiable twin of :func:`ao_shaping.utils.image.beam_metrics.masked_cv`
    (issue #199 R3): the numpy primitive stays the single definition of "CV
    inside a mask", and this is the torch form the fit loss needs (finite
    gradients, so the mean is clamped instead of degenerating to ``0.0``).

    Args:
        p: prediction frames, ``(N, H, W)``.
        target: measured frames, ``(N, H, W)``.
        mask: boolean mask on the ``(H, W)`` sampling grid — the acceptance
            core region (:attr:`UniformityObjective.mask_core`).

    Returns:
        ``(cv, target_cv)``, each ``(N,)``.
    """
    import torch

    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=p.device)
    if tuple(mask_t.shape) != tuple(p.shape[1:]):
        raise ValueError(
            f"mask shape {tuple(mask_t.shape)} does not match the sampling grid "
            f"{tuple(p.shape[1:])}")
    if not bool(mask_t.any()):
        raise ValueError("mask is empty")
    values = p[:, mask_t]
    measured = target[:, mask_t]
    cv = values.std(1, correction=0) / values.mean(1).clamp_min(1e-9)
    target_cv = measured.std(1, correction=0) / measured.mean(1).clamp_min(1e-9)
    return cv, target_cv


def fit_loss(model, comps, radiometry_mode="exposure", iteration=0, *, mask=None):
''')

# 4b. docstring note + mask resolution (lane hunk 4).
src = sub(src,
'''    """One forward pass + loss + provenance entry. No backward / step / file write."""
    import torch
    from torch.nn.functional import conv2d
    from .radiometry import fit_radiometry

    started = clock()
''',
'''    """One forward pass + loss + provenance entry. No backward / step / file write.

    ``mask`` (or ``comps.mask``) is the boolean core mask on the sampling grid:
    with one, the CV term is computed inside the mask — the same region the
    acceptance reads (:attr:`UniformityObjective.mask_core`) — instead of over
    the whole frame. Without one the CV term stays full-frame, bit for bit.
    """
    import torch
    from torch.nn.functional import conv2d
    from .radiometry import fit_radiometry

    if mask is None:
        mask = getattr(comps, "mask", None)

    started = clock()
''')

# 4c. the masked CV substitution (after the full-frame pair is computed).
src = sub(src,
"""    cv = p.std((1, 2), correction=0) / p.mean((1, 2)).clamp_min(1e-9)
    target_normalized = target / target_mean
""",
"""    cv = p.std((1, 2), correction=0) / p.mean((1, 2)).clamp_min(1e-9)
    if mask is not None:
        # Issue #236: the CV term reads the same core region the acceptance
        # does (``UniformityObjective.mask_core``), so the fit optimises the
        # number it is judged on. The full-frame values above are kept as the
        # default path and stay bit-for-bit unchanged when no mask is given.
        cv, target_cv = masked_cv_pair(p, target, mask)
    target_normalized = target / target_mean
""")

# 5. fit(args) forwards the mask (lane hunk 5).
src = sub(src,
"""                            registration_scale=getattr(args, "registration_scale", None))
    import torch
""",
"""                            registration_scale=getattr(args, "registration_scale", None),
                            mask=getattr(args, "mask", None))
    import torch
""")

out = HERE / "fit_variant_mask.py"
out.write_bytes(src.encode("utf-8"))
print("wrote", out, len(src.encode("utf-8")), "sha256", hashlib.sha256(out.read_bytes()).hexdigest())
