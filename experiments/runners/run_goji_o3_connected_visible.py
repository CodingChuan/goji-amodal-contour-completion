"""Run the severe workflow with connected source evidence restoration."""

from experiments.runners.run_goji_shared_ellipse import collect_visible
from stereo_goji.goji_visible_enclosing_ellipse import enclosing_ellipse
from stereo_goji.natural_goji_connected_visible_refit import refit_connected_visible
from stereo_goji.natural_goji_visible_support_fallback import select_visible_support


def complete(entry, predictor, rgb, weak, roi, aspect):
    original, associated, _ = collect_visible(entry, predictor, rgb, weak, roi, aspect)
    ellipse, _ = enclosing_ellipse(associated)
    baseline, _ = select_visible_support(rgb, associated, original, ellipse, roi)
    return refit_connected_visible(rgb, associated, baseline, roi)
