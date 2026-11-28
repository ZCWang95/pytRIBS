import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, box

from pytRIBS.mesh.mesh import MeshFromPSLG

X0, Y0 = 400000.0, 3900000.0
CONFLUENCE = (X0 + 150.0, Y0 + 100.0)
STREAMS = [
    [CONFLUENCE, (X0 + 151.0, Y0 + 5.0)],
    [(X0 + 138.0, Y0 + 290.0), CONFLUENCE],   # two branches running side by side
    [(X0 + 163.0, Y0 + 285.0), CONFLUENCE],
]


def _delaunay_violations(xy, triangles, tol=1e-9):
    """Vertex pairs of interior edges whose opposite vertex is inside the circumcircle."""
    xy = np.asarray(xy)
    opposite = {}
    for t in np.asarray(triangles):
        p = xy[t]
        if ((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1])
                - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0])) < 0:
            t = t[[0, 2, 1]]
        for k in range(3):
            edge = tuple(sorted((int(t[k]), int(t[(k + 1) % 3]))))
            opposite.setdefault(edge, []).append((t, t[(k + 2) % 3]))
    bad = []
    for edge, sides in opposite.items():
        if len(sides) != 2:
            continue
        m = xy[sides[0][0]] - xy[sides[1][1]]
        m = m / np.abs(m).max()
        if np.linalg.det(np.column_stack([m, (m ** 2).sum(axis=1)])) > tol:
            bad.append(edge)
    return bad


@pytest.fixture
def basin(tmp_path):
    """300 m square basin with two close tributaries and interior points near the streams."""
    res, n = 5.0, 80
    left, top = X0 - 50.0, Y0 + 350.0
    gx, gy = np.meshgrid(left + res * (np.arange(n) + 0.5), top - res * (np.arange(n) + 0.5))
    # Bumps along the valley make raw DEM samples on the streams non-monotonic
    dem = 100.0 + 0.05 * np.abs(gx - X0 - 150.0) + 0.02 * (gy - Y0) + 2.0 * np.sin(gy / 12.0)
    dem_path = str(tmp_path / 'dem.tif')
    with rasterio.open(dem_path, 'w', driver='GTiff', height=n, width=n, count=1,
                       dtype='float32', crs='EPSG:26912',
                       transform=from_origin(left, top, res, res)) as dst:
        dst.write(dem.astype('float32'), 1)

    crs = 'EPSG:26912'
    rng = np.random.default_rng(1)
    gxx, gyy = np.meshgrid(X0 + 12.5 + 25.0 * np.arange(12), Y0 + 12.5 + 25.0 * np.arange(12))
    interior = np.column_stack([gxx.ravel(), gyy.ravel()])
    interior = interior + rng.uniform(-1, 1, interior.shape)
    interior = np.vstack([interior, [X0 + 152.0, Y0 + 63.0], [X0 + 147.0, Y0 + 187.0],
                          [X0 - 28.0, Y0 + 150.0]])  # 2 m inside the outer boundary
    return dict(
        interior_points=interior,
        watershed=gpd.GeoDataFrame(geometry=[box(X0, Y0, X0 + 300, Y0 + 300)], crs=crs),
        stream_network=gpd.GeoDataFrame(geometry=[LineString(s) for s in STREAMS], crs=crs),
        dem_file=dem_path,
        outlet=gpd.GeoDataFrame(geometry=[Point(STREAMS[0][-1])], crs=crs),
        boundary_spacing=40.0, stream_point_spacing=30.0, stream_clearance_radius=0.0,
    )


class _RecordingPSLG(MeshFromPSLG):
    """Keeps the PSLG handed to Triangle so tests can compare the mesh against it."""

    def _triangulate(self, all_xy, segments):
        self.pslg_xy, self.pslg_segments = np.asarray(all_xy), segments
        return super()._triangulate(all_xy, segments)


def _mesh(basin, **kwargs):
    pslg = _RecordingPSLG(**basin, **kwargs)
    pslg.generate()
    return pslg


def _stream_violations(pslg):
    on_stream = np.isin(pslg.node_codes, (2, 3))
    return [e for e in _delaunay_violations(pslg.vertices[:, :2], pslg.triangles)
            if on_stream[list(e)].all()]


def _stream_pslg(pslg):
    """PSLG segments along the streams and outlet reach, as mesh vertex indices."""
    _, idx = cKDTree(pslg.vertices[:, :2]).query(pslg.pslg_xy)
    segs = [(idx[a], idx[b]) for a, b in pslg.pslg_segments]
    return idx, [s for s in segs if np.isin(pslg.node_codes[list(s)], (2, 3)).all()]


def test_conforming_mesh_has_no_non_delaunay_stream_edges(basin):
    assert len(_stream_violations(_mesh(basin, conforming_streams=False))) > 0
    assert _stream_violations(_mesh(basin, conforming_streams=True)) == []


def test_conforming_is_the_default(basin):
    assert MeshFromPSLG(**basin).conforming_streams is True


def test_added_stream_nodes_are_interpolated_along_segments(basin):
    pslg = _mesh(basin)
    xyz = pslg.vertices
    orig, segs = _stream_pslg(pslg)
    added = np.setdiff1d(np.where(pslg.node_codes == 3)[0], orig)
    assert len(added) > 0

    n_on_segment = np.zeros(len(added), int)
    for a, b in segs:
        ab = xyz[b, :2] - xyz[a, :2]
        length = np.hypot(*ab)
        t = (xyz[added, :2] - xyz[a, :2]) @ ab / length ** 2
        off = np.linalg.norm(xyz[a, :2] + t[:, None] * ab - xyz[added, :2], axis=1)
        on = (off < 1e-6) & (t > 0) & (t < 1)
        n_on_segment += on
        np.testing.assert_allclose(xyz[added[on], 2], xyz[a, 2] + t[on] * (xyz[b, 2] - xyz[a, 2]),
                                   atol=1e-6)
    assert (n_on_segment == 1).all()


def test_split_streams_descend_to_the_confluence(basin):
    pslg = _mesh(basin)
    xyz = pslg.vertices
    stream = xyz[pslg.node_codes == 3]
    for line in STREAMS[1:]:
        head, foot = np.array(line[0]), np.array(line[1])
        ab = foot - head
        t = (stream[:, :2] - head) @ ab / (ab @ ab)
        off = np.linalg.norm(head + t[:, None] * ab - stream[:, :2], axis=1)
        on = (off < 0.01) & (t > -1e-6) & (t < 1 + 1e-6)
        z = stream[on][np.argsort(t[on]), 2]
        assert len(z) > 5
        assert (np.diff(z) < 0).all()


def test_input_nodes_and_outer_boundary_are_unchanged(basin):
    conf, raw = _mesh(basin), _mesh(basin, conforming_streams=False)
    for code in (1, 2):
        np.testing.assert_allclose(conf.vertices[conf.node_codes == code],
                                   raw.vertices[raw.node_codes == code])
    # Without splitting, every stream node is an input node; they survive splitting in place
    raw_stream = raw.vertices[raw.node_codes == 3]
    d, k = cKDTree(conf.vertices[:, :2]).query(raw_stream[:, :2])
    assert d.max() < 1e-6
    assert (conf.node_codes[k] == 3).all()
    np.testing.assert_allclose(conf.vertices[k, 2], raw_stream[:, 2])
    assert (conf.node_codes == 3).sum() > len(raw_stream)
