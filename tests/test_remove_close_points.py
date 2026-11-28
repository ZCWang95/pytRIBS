import numpy as np
import pytest
from scipy.spatial import distance

from pytRIBS.mesh.mesh import GenerateMesh


def _remove_close_points_matrix(points, threshold):
    """Original implementation, with a full N x N distance matrix."""
    points = np.array(points)
    dist_matrix = distance.cdist(points, points)
    mask = (dist_matrix < threshold) & (dist_matrix > 0)
    to_remove = set()
    for i in range(len(points)):
        if i not in to_remove:
            to_remove.update(np.where(mask[i])[0])
    return [tuple(points[i]) for i in range(len(points)) if i not in to_remove]


def _point_set(seed, spacing):
    """Shuffled UTM-like points: scattered, on a lattice of `spacing`, and duplicated."""
    rng = np.random.default_rng(seed)
    origin = np.array([400000.0, 3890000.0]) + rng.uniform(0, 1, 2)
    scattered = origin + rng.uniform(0, 40 * spacing, (800, 2))
    ij = np.stack(np.meshgrid(np.arange(25), np.arange(25)), axis=-1).reshape(-1, 2)
    lattice = origin + [45 * spacing, 0] + spacing * ij
    # 3-4-5 offsets put diagonal neighbors exactly one spacing apart as well
    diagonal = lattice[::7] + spacing * np.array([0.6, 0.8])
    pts = np.vstack([scattered, lattice, diagonal, scattered[:20], lattice[:20]])
    return rng.permutation(pts)


@pytest.mark.parametrize('seed', range(3))
@pytest.mark.parametrize('spacing', [10.0, 9.7, 1 / 3])
@pytest.mark.parametrize('factor', [0.5, 1.0, 2.0])
def test_matches_distance_matrix(seed, spacing, factor):
    pts = _point_set(seed, spacing)
    threshold = factor * spacing
    expected = _remove_close_points_matrix(pts, threshold)
    assert 0 < len(expected) < len(pts)
    assert GenerateMesh.remove_close_points(pts, threshold) == expected


def test_threshold_is_strict_and_duplicates_kept():
    pts = [(0.0, 0.0), (10.0, 0.0), (0.0, 0.0), (19.9, 0.0), (20.0, 0.0)]
    # exactly 10 apart and coincident points stay; 19.9 is 9.9 from (10, 0)
    assert GenerateMesh.remove_close_points(pts, 10.0) == [
        (0.0, 0.0), (10.0, 0.0), (0.0, 0.0), (20.0, 0.0)]


def test_greedy_order():
    # The middle point goes first or last depending on order, changing the result
    assert GenerateMesh.remove_close_points([(0.0, 0.0), (6.0, 0.0), (12.0, 0.0)], 10.0) == [
        (0.0, 0.0), (12.0, 0.0)]
    assert GenerateMesh.remove_close_points([(6.0, 0.0), (0.0, 0.0), (12.0, 0.0)], 10.0) == [
        (6.0, 0.0)]
