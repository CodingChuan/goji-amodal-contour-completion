"""Associate visible pieces of a fruit separated by a supported leaf gap."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

from stereo_goji.draft5_shoulder_tangent_cap import reconstruct_shoulder_cap


@dataclass(frozen=True)
class LeafRecovery:
    visible: np.ndarray
    bridge: np.ndarray
    cap: np.ndarray
    status: str
    candidates: list

    @property
    def silhouette(self):
        return self.visible | self.bridge | self.cap


def _hull(mask):
    points = np.argwhere(mask)
    y, x = np.ogrid[:mask.shape[0], :mask.shape[1]]
    envelope = np.ones(mask.shape, dtype=bool)
    for ny, nx, bias in ConvexHull(points).equations:
        envelope &= ny*y+nx*x+bias <= 1e-8
    return envelope


def recover_leaf_split_fruit(rgb, mask):
    foreground = np.asarray(mask) != 0
    if foreground.ndim != 2 or rgb.shape != (*foreground.shape, 3) or not foreground.any():
        raise ValueError('expected a registered RGB image and nonempty binary mask')
    labels, count = ndimage.label(foreground)
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    sizes[0] = 0
    empty = np.zeros_like(foreground)
    if np.count_nonzero(sizes == sizes.max()) != 1:
        return LeafRecovery(empty, empty, empty, 'ambiguous_primary', [])
    primary = int(sizes.argmax())
    body = labels == primary
    points = np.argwhere(body).astype(float)
    points -= points.mean(axis=0)
    values, axes = np.linalg.eigh(points.T @ points)
    if values[0] <= 1e-8:
        return LeafRecovery(body, empty, empty, 'invalid_primary_shape', [])
    low, high = np.percentile(points @ axes[:, 0], [5, 95])
    width = high-low
    r, g, b = np.asarray(rgb, dtype=np.int16).transpose(2, 0, 1)
    green = (g-r >= 3) & (g-b >= 8)
    distance = ndimage.distance_transform_edt(~body)
    evidence = []
    eligible = []
    for index in range(1, count+1):
        if index == primary:
            continue
        part = labels == index
        gap = float(distance[part].min())
        fraction = float(sizes[index]/sizes[primary])
        record = {'component': index, 'pixels': int(sizes[index]), 'distance_px': gap, 'area_ratio': fraction}
        evidence.append(record)
        if fraction < 0.06 or gap > 0.65*width:
            record['status'] = 'outside_size_or_distance'
            continue
        envelope = _hull(body | part)
        distance_from_part = ndimage.distance_transform_edt(~part)
        gap_interior = envelope & ~foreground & (distance > 1) & (distance_from_part > 1)
        support = float(np.mean(green[gap_interior])) if gap_interior.any() else 0.0
        record['green_support'] = support
        if support < 0.75:
            record['status'] = 'insufficient_leaf_support'
            continue
        score = support * np.sqrt(fraction)/(1+gap/width)
        record.update(status='supported', score=float(score))
        eligible.append((score, index, envelope))
    eligible.sort(key=lambda entry: entry[0], reverse=True)
    if not eligible:
        return LeafRecovery(body, empty, empty, 'no_leaf_supported_fragment', evidence)
    if len(eligible) > 1 and eligible[0][0] < 1.5*eligible[1][0]:
        return LeafRecovery(body, empty, empty, 'ambiguous_fragment', evidence)

    _, index, envelope = eligible[0]
    part = labels == index
    visible = body | part
    allowed = envelope & ndimage.binary_dilation(green, iterations=2) & ~foreground
    components, _ = ndimage.label(allowed)
    body_neighbors = np.unique(components[ndimage.binary_dilation(body)])
    part_neighbors = np.unique(components[ndimage.binary_dilation(part)])
    shared = np.intersect1d(body_neighbors, part_neighbors)
    bridge = np.isin(components, shared[shared != 0])
    if not bridge.any() or ndimage.label(visible | bridge)[1] != 1:
        return LeafRecovery(visible, empty, empty, 'no_connected_leaf_bridge', evidence)
    bridge |= ndimage.binary_fill_holes(visible | bridge) & allowed
    combined = visible | bridge
    if bridge.sum()/combined.sum() > 0.25:
        return LeafRecovery(visible, empty, empty, 'gap_exceeds_development_limit', evidence)
    try:
        fitted = reconstruct_shoulder_cap(combined.astype(np.uint8)*255)
    except ValueError:
        cap = empty
    else:
        cap = fitted.added & allowed & ~combined
        if ndimage.label(combined | cap)[1] != 1 or (bridge | cap).sum()/(combined | cap).sum() > 0.25:
            cap = empty
    return LeafRecovery(visible, bridge, cap, 'connected', evidence)
