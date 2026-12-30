"""Identify competing red fruit before fitting the target outline."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def _color_distance(rgb, support, target, external):
    pixels = np.arange(support.size).reshape(support.shape)
    edges = []
    for axis in range(2):
        tail, head = [slice(None)] * 2, [slice(None)] * 2
        tail[axis], head[axis] = slice(None, -1), slice(1, None)
        tail, head = tuple(tail), tuple(head)
        valid = support[tail] & support[head]
        color = rgb[tail][valid].astype(float) - rgb[head][valid]
        weights = 1 + np.linalg.norm(color, axis=1)
        edges.append((pixels[tail][valid], pixels[head][valid], weights))
    source, destination, costs = map(np.concatenate, zip(*edges))
    graph = coo_matrix((costs, (source, destination)), shape=(support.size,)*2).tocsr()
    target_distance = dijkstra(graph, directed=False, indices=pixels[target], min_only=True)
    external_distance = dijkstra(graph, directed=False, indices=pixels[external], min_only=True)
    return (external_distance < target_distance).reshape(support.shape)


def foreign_fruit_evidence(rgb, seen, roi, excess, width):
    """Return visible pixels attributable to a competing fruit.

    A target marker comes from the interior of its visible seed. An exterior
    marker must lie outside both the detector region and the plausible fruit
    profile. RGB edge costs determine ownership between those markers when
    red foreground is connected.
    """
    neighbors = np.ones((3, 3))
    foreign = np.zeros_like(seen)
    depth = ndimage.distance_transform_edt(seen)
    if depth.max() < 4 or ndimage.label(seen)[1] != 1:
        return foreign
    deep = depth >= .5 * depth.max()
    red, green, blue = rgb.astype(float).transpose(2, 0, 1)
    chroma = red - np.maximum(green, blue)
    hue = (green - blue) / np.maximum(1., red - np.minimum(green, blue))
    x0, y0, x1, y1 = roi
    yy, xx = np.ogrid[:seen.shape[0], :seen.shape[1]]
    pad = max(4, round(.36 * width))
    region = ((xx >= x0 - pad) & (xx < x1 + pad) & (yy >= y0 - pad) & (yy < y1 + pad))
    ripe = (chroma >= max(18, .22 * np.median(chroma[deep])))
    ripe &= (hue <= np.quantile(hue[deep], .90) + .14) & region
    labels, count = ndimage.label(ripe, structure=neighbors)
    weights = np.bincount(labels[deep], weights=depth[deep]**2, minlength=count + 1)
    weights[0] = 0
    if weights.max() <= 0:
        return foreign
    body = labels == weights.argmax()
    outside = (xx < x0) | (xx >= x1) | (yy < y0) | (yy >= y1)
    external = outside & body & (excess > max(3, .14 * width))
    if ndimage.binary_erosion(external).sum() < 8:
        return foreign
    target = deep & body & (excess < 0)
    if not target.any():
        return foreign
    ownership = _color_distance(rgb, body, target, external)
    foreign |= body & ownership & (excess >= -max(2, .06 * width))
    return foreign


def removes_supported_core(seen, rejected):
    """Detect removal of a coherent interior, not a narrow candidate rim."""
    depth = ndimage.distance_transform_edt(seen)
    core = depth > .33 * depth.max()
    return bool(ndimage.binary_erosion(rejected & core).any())
