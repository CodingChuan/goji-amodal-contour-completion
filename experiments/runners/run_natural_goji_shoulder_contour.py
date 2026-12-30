"""Run RGB and visible-shape contour completion on a registered fruit crop."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_natural_goji_acceptance_replay as replay
from experiments.runners import run_natural_goji_target_contour_update as contour
from stereo_goji.natural_goji_shoulder_occlusion import complete_leaf_hidden_shoulder

sys.path.insert(0, str(contour.DEV))
from arc_candidate_v3 import propose_arc
from elliptical_leaf_candidate_v4 import complete_bounded_leaf
from flank_contact_candidate_v2 import recover_contact_flank
from terminal_fruit_candidate_v2 import recover_terminal_fruit
from upper_shoulder_candidate import complete_upper_shoulder

base = replay.base


class Predictor(replay.Predictor):
    @torch.no_grad()
    def complete(self, rgb, raw, seen, probability, roi, *, compensate_shoulder=True):
        associated, fragment = ((seen, None) if roi is None
                                else contour.associate_across_rgb_leaf(rgb, raw, seen, roi))
        if fragment:
            seen, _ = replay.separate_target_core_lateral(seen, associated)
            probability = None
        if probability is None:
            probability = base.predict_probability(self.leaf, self.device, rgb, seen)
        initial, outline, _ = contour.propose(rgb, seen, raw, probability)
        baseline, points, repairs = propose_arc(rgb, seen, probability, initial, outline)
        prior = baseline
        if any(item["route"] == "flank_profile_geometry_guard" for item in repairs):
            baseline, points, repairs = recover_contact_flank(rgb, seen, probability, initial, outline)
            baseline, points, _ = recover_terminal_fruit(rgb, seen, probability, baseline, points, repairs)
        baseline, points, shoulder = complete_upper_shoulder(
            rgb, raw, seen, probability, roi, baseline, points
        )
        if (not np.array_equal(baseline, prior) or fragment
            or any(item["route"] in {"fixed_axis_curved_flank", "continuous_leaf_contact_arc"}
                   for item in repairs)
            or (shoulder and shoulder["route"] == "small_red_shoulder_restored")):
            return prior, baseline, points, None, seen
        mask, points, action = complete_bounded_leaf(rgb, seen, probability, baseline, points)
        if compensate_shoulder and action and action["route"] == "elliptical_leaf_flank":
            mask, points, repair = complete_leaf_hidden_shoulder(
                rgb, seen, probability, mask, points, action["side"], action["anchor_rows"]
            )
            if repair is not None:
                action = {**action, "shoulder": repair}
        return prior, mask, points, action, seen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="RGB crop")
    parser.add_argument("visible_mask", type=Path, help="registered binary candidate mask")
    parser.add_argument("output", type=Path, help="new PNG path for the completed mask")
    parser.add_argument("--roi", type=int, nargs=4, required=True, metavar=("L", "T", "R", "B"))
    args = parser.parse_args()
    with Image.open(args.image) as photo, Image.open(args.visible_mask) as candidate:
        rgb = np.asarray(photo.convert("RGB"))
        raw = np.asarray(candidate.convert("L")) > 0
    l, t, r, b = args.roi
    if rgb.shape[:2] != raw.shape or not (0 <= l < r <= raw.shape[1] and 0 <= t < b <= raw.shape[0]):
        parser.error("the image, mask and target bounds must use the same pixel coordinates")
    if not raw[t:b, l:r].any():
        parser.error("the target region contains no foreground candidate")
    if args.output.exists():
        parser.error("choose a new output path")
    _, mask, _, _, _ = Predictor().predict(rgb, raw, np.asarray(args.roi))
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output, format="PNG")


if __name__ == "__main__":
    main()
