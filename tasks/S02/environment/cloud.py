"""Public rest graph and XPBD internal distance constraints for volumetric points."""
import numpy as np
from numba import njit
from scipy.spatial import cKDTree


def neighborhood(points):
    tree = cKDTree(points)
    pitch = float(np.median(tree.query(points, k=2)[0][:,1]))
    edges = tree.query_pairs(1.82*pitch, output_type="ndarray")
    edges = edges[np.lexsort((edges[:,1],edges[:,0]))]
    if pitch <= 0 or len(edges) == 0:
        raise ValueError("Cloud needs distinct, locally connected volume samples")
    neighbors = [[] for _ in points]
    for i,j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    seen, todo = {0}, [0]
    while todo:
        for j in neighbors[todo.pop()]:
            if j not in seen:
                seen.add(j)
                todo.append(j)
    if len(seen) != len(points):
        raise ValueError("Disconnected cloud; supply a connected volumetric sample")
    lengths = np.linalg.norm(points[edges[:,1]]-points[edges[:,0]],axis=1)
    return edges, lengths, .5*pitch


@njit(cache=True)
def project_edges(x, edges, rest, le, alpha, inv_m, sweep):
    for k in range(len(edges)):
        e = k if sweep % 2 == 0 else len(edges)-1-k
        a,b = edges[e]
        r = x[b]-x[a]
        length = np.sqrt(np.dot(r,r))
        if length < 1.e-12:
            continue
        dl = (rest[e]-length-alpha*le[e])/(2*inv_m+alpha)
        shift = inv_m*dl/length*r
        x[b] += shift
        x[a] -= shift
        le[e] += dl
