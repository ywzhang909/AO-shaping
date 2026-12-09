"""Build the #262 ablation variant: master HEAD fit.py + the uncommitted
Sobel high-frequency term (its only piece that master HEAD lacks).

F04 differential supervision is already in master HEAD, so only the Sobel term
and its switch are ported, verbatim from the wt-236 uncommitted diff.
"""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
src = (HERE / "fit_head.py").read_text(encoding="utf-8")


def sub(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:70])
    return text.replace(old, new)


# 1. the pre-registered default weight (0.0 = term skipped entirely).
src = sub(src,
"""def spot(row):""",
"""# High-frequency Sobel gradient term. Registered at 0.0 so the default fit path
# stays bit-for-bit the historical one; a non-zero value must be passed in.
HF_GRADIENT_WEIGHT = 0.0


def spot(row):""")

# 2. the Sobel term itself, verbatim from the uncommitted diff.
src = sub(src,
"""def fit_loss(model, comps, radiometry_mode="exposure", iteration=0):""",
'''def sobel_gradient_loss(prediction, measured):
    """Issue #236 high-frequency term: mean squared Sobel-gradient mismatch.

    ``L_grad = ||Sobel(I_pred) - Sobel(I_meas)||^2`` over training frames in the
    same radiometry-scaled units. The 3x3 Sobel kernels are fixed constants of
    the computation (zero learnable parameters), so the term is fully
    differentiable. Both predictions and measured frames are ``(N, H, W)``.
    """
    import torch
    from torch.nn.functional import conv2d

    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                      dtype=prediction.dtype, device=prediction.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
                      dtype=prediction.dtype, device=prediction.device).view(1, 1, 3, 3)

    def _grad(image):
        gx = conv2d(image[:, None], kx, padding=1)[:, 0]
        gy = conv2d(image[:, None], ky, padding=1)[:, 0]
        return gx, gy

    gpx, gpy = _grad(prediction)
    gmx, gmy = _grad(measured)
    return ((gpx - gmx) ** 2 + (gpy - gmy) ** 2).mean()


def fit_loss(model, comps, radiometry_mode="exposure", iteration=0,
             *, gradient_weight=None):''')

# 3. FitComponents gains the weight field.
src = sub(src,
"""    differential: "Any" = None
""",
"""    differential: "Any" = None
    #: Pre-registered weight of the Sobel high-frequency term (issue #236).
    gradient_weight: float = HF_GRADIENT_WEIGHT
""")

# 4. the guard, inserted exactly where the lane puts it (before the F04 block).
src = sub(src,
"""    loss = correlation_loss + .25 * relative_mse + .25 * ((cv - target_cv) / target_cv.clamp_min(.1)).square().mean()
    # F04: differential supervision""",
"""    loss = correlation_loss + .25 * relative_mse + .25 * ((cv - target_cv) / target_cv.clamp_min(.1)).square().mean()
    # Issue #236 high-frequency term. Pre-registered weight 0.0 by default: a
    # zero weight skips the term entirely, keeping the golden path bit-for-bit.
    if gradient_weight != 0.0:
        loss = loss + float(gradient_weight) * sobel_gradient_loss(p, target)
    # F04: differential supervision""")

# 5. weight resolution.
src = sub(src,
"""    started = clock()
    prediction = model.prediction()""",
"""    if gradient_weight is None:
        gradient_weight = getattr(comps, "gradient_weight", HF_GRADIENT_WEIGHT)

    started = clock()
    prediction = model.prediction()""")

# 6. build_fit_model accepts the weight.
src = sub(src,
"""                   lowfreq_gain_init=None):""",
"""                   lowfreq_gain_init=None,
                   gradient_weight=HF_GRADIENT_WEIGHT):""")

# 7. FitComponents carries it.
src = sub(src,
"""                        differential=differential)""",
"""                        differential=differential,
                        gradient_weight=gradient_weight)""")

# 8. fit() forwards the caller's choice.
src = sub(src,
"""                            registration_scale=getattr(args, "registration_scale", None))
    import torch""",
"""                            registration_scale=getattr(args, "registration_scale", None),
                            gradient_weight=getattr(args, "gradient_weight", HF_GRADIENT_WEIGHT))
    import torch""")

out = HERE / "fit_ablation.py"
out.write_bytes(src.encode("utf-8"))
print("wrote", out, len(src.encode("utf-8")),
      "sha256", hashlib.sha256(out.read_bytes()).hexdigest())