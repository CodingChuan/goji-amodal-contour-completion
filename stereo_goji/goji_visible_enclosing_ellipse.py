"""A minimum-area ellipse containing every associated visible fruit pixel."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, QhullError


def enclosing_ellipse(seen):
    """Return the rasterized ellipse without filling or filtering input fragments."""
    visible = np.asarray(seen, dtype=bool)
    points = np.argwhere(visible)[:, ::-1].astype(float)
    if len(points) < 6:
        return None, {'reason': 'insufficient_visible_points'}
    try:
        edge = points[ConvexHull(points).vertices]
    except QhullError:
        return None, {'reason': 'collinear_visible_points'}
    origin = edge.mean(axis=0)
    scale = float(np.ptp(edge, axis=0).max())
    xy = (edge - origin) / scale
    n = len(xy)
    design = np.zeros((n, 2, 5))
    design[:, 0, 0] = xy[:, 0]
    design[:, 0, 3] = 1
    design[:, 1, 1] = xy[:, 0]
    design[:, 1, 2] = xy[:, 1]
    design[:, 1, 4] = 1

    def objective(q):
        return -np.log(q[0]) - np.log(q[2]), np.array([-1/q[0], 0, -1/q[2], 0, 0])

    def constraint(q):
        values = design @ q
        return 1 - (values**2).sum(axis=1)

    def derivative(q):
        return -2 * np.einsum('ni,nij->nj', design @ q, design)

    result = minimize(objective, np.array([1., 0, 1., 0, 0]), jac=True,
                      method='SLSQP', bounds=[(.0001,None),(None,None),(.0001,None),(None,None),(None,None)],
                      constraints=[{'type':'ineq','fun':constraint,'jac':derivative}],
                      options={'maxiter':150,'ftol':1e-10})
    if not result.success or np.min(constraint(result.x)) < -1e-7:
        return None, {'reason': 'ellipse_solver_failed'}
    a, b, c, dx, dy = result.x
    transform = np.array([[a,0],[b,c]])
    shift = np.array([dx,dy])
    inverse = np.linalg.inv(transform)
    center = origin - scale * (inverse @ shift)
    extents = scale * np.linalg.norm(inverse,axis=1)
    limit = np.array(visible.shape[::-1]) - .5
    if (center-extents < -.5).any() or (center+extents > limit).any():
        return None, {'reason': 'ellipse_leaves_frame','center':center.tolist(),'extents':extents.tolist()}
    y, x = np.indices(visible.shape)
    p = (np.stack((x,y),axis=-1)-origin)/scale
    mask = np.sum((p @ transform.T + shift)**2,axis=-1) <= 1+1e-7
    assert not (visible & ~mask).any()
    return mask, {'reason': 'enclosing_ellipse','hull_points':n,'source_pixels':len(points),
                  'center':center.tolist(),'extents':extents.tolist()}
