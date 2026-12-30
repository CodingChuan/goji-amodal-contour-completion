"""Complete a target-fruit contour using visible edges and a hidden shape prior."""

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.runners import run_natural_goji_shoulder_contour as legacy
from stereo_goji.natural_goji_shape_prediction import (
    predict_occluded_contour,
    separated_rival_candidates,
)

base = legacy.base
contour = legacy.contour
replay = legacy.replay


class Predictor(legacy.Predictor):
    @torch.no_grad()
    def complete(self, rgb, raw, seen, probability, roi, *, compensate_shoulder=True):
        if roi is not None:
            rivals = separated_rival_candidates(rgb, raw, seen, roi)
            if rivals.any():
                revised = self._complete(
                    rgb, raw & ~rivals, seen & ~rivals, None, roi,
                    compensate_shoulder=compensate_shoulder,
                )
                confirmed_body = ndimage.binary_erosion(seen & ~rivals)
                prior, mask, points, action, visible = revised
                if not ((mask & rivals).any() or (confirmed_body & ~mask).any()):
                    return prior, mask, points, {
                        **(action or {}), 'rejected_remote_fruit_px': int(rivals.sum()),
                    }, visible
        return self._complete(rgb, raw, seen, probability, roi,
                              compensate_shoulder=compensate_shoulder)

    def _complete(self, rgb, raw, seen, probability, roi, *, compensate_shoulder):
        associated, fragment = ((seen, None) if roi is None
                                else contour.associate_across_rgb_leaf(rgb, raw, seen, roi))
        if fragment:
            visible, _ = replay.separate_target_core_lateral(seen, associated)
            probability = None
        else:
            visible = seen
            if probability is None:
                probability = base.predict_probability(self.leaf, self.device, rgb, seen)
        try:
            prior, mask, points, action, visible = super().complete(
                rgb, raw, seen, probability, roi, compensate_shoulder=compensate_shoulder
            )
        except RuntimeError as error:
            if str(error) != 'repaired outline is not solid':
                raise
            if probability is None:
                probability = base.predict_probability(self.leaf, self.device, rgb, visible)
            mask, context = contour.previous.base_candidate(rgb, visible, raw, probability)
            if (ndimage.label(mask)[1] != 1
                or not np.array_equal(mask, ndimage.binary_fill_holes(mask))):
                raise
            prior, points = mask, np.asarray(context['outline_xy'])
            action = {'route': 'invalid_optional_outline_fallback'}
            fragment = None
        if fragment:
            probability = base.predict_probability(self.leaf, self.device, rgb, visible)
        revised, revised_points, refinement = predict_occluded_contour(
            rgb, visible, probability, mask, roi, raw=raw
        )
        if refinement is None:
            return prior, mask, points, action, visible
        if revised_points is None:
            return prior, mask, points, {**(action or {}), 'shape_prediction': refinement}, visible
        return prior, revised, revised_points, {
            **(action or {}), 'shape_prediction': refinement
        }, visible


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('visible_mask', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--roi', type=int, nargs=4, required=True, metavar=('L', 'T', 'R', 'B'))
    args = parser.parse_args()
    with Image.open(args.image) as photo, Image.open(args.visible_mask) as candidate:
        rgb = np.asarray(photo.convert('RGB'))
        raw = np.asarray(candidate.convert('L')) > 0
    l, t, r, b = args.roi
    if rgb.shape[:2] != raw.shape or not (0 <= l < r <= raw.shape[1] and 0 <= t < b <= raw.shape[0]):
        parser.error('the image, mask and target bounds must use the same coordinates')
    if not raw[t:b, l:r].any() or args.output.exists():
        parser.error('supply a target containing a foreground candidate and a new output path')
    _, mask, _, _, _ = Predictor().predict(rgb, raw, np.asarray(args.roi))
    Image.fromarray(mask.astype(np.uint8) * 255).save(args.output, format='PNG')


if __name__ == '__main__':
    main()
