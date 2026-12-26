import numpy as np
import pytest

from components.geometry import shapes
from components.geometry.export import read_ply, write_ply
from components.geometry.materials import PATTERNS, Material, surface_color
from components.geometry.mesh import Mesh, merge, subdivide
from components.geometry.render import Camera, Light, render, save_png
from components.geometry.validate import check_mesh, is_watertight

L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]


def volume(mesh: Mesh) -> float:
    a, b, c = (mesh.vertices[mesh.faces[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


@pytest.mark.parametrize(
    "mesh, expected",
    [
        (shapes.box((1, 2, 3)), 6),
        (shapes.box((1, 1, 1), bevel=0.1), 0.95),
        (shapes.cylinder(1, 2, segments=64), 2 * np.pi),
        (shapes.cylinder(1, 3, top_radius=0, segments=64), np.pi),
        (shapes.ellipsoid((2, 2, 2), 48, 24), 4 * np.pi / 3),
        (shapes.torus(1, 0.2, 64, 32), 2 * np.pi**2 * 0.04),
        (shapes.prism(L_SHAPE, 1), 3),
        (shapes.prism(L_SHAPE[::-1], 1), 3),
        (shapes.panel(4, 3, 0.2, [(0, 0, 1, 1), (1.5, 0, 0.5, 2)]), (12 - 1 - 1) * 0.2),
    ],
)
def test_solids_are_closed_outward_and_have_the_right_volume(mesh, expected):
    assert is_watertight(mesh)
    assert volume(mesh) == pytest.approx(expected, rel=0.03)


def test_mirroring_keeps_faces_outward():
    assert volume(shapes.box((1, 1, 1)).transformed(scale=(-1, 1, 1))) == pytest.approx(1)


def test_tube_revolve_branching_and_foliage():
    assert volume(shapes.tube([(0, 0, 0), (0, 0, 2)], 0.5, sides=64, smooth=False)) == pytest.approx(np.pi / 2, 0.01)
    assert is_watertight(shapes.revolve([(1, 0), (0.5, 1), (0, 1.5)]))
    wood, tips = shapes.branching(4, 0.2, np.random.default_rng(0), levels=2)
    assert len(tips) > 20 and wood.size()[2] == pytest.approx(4, abs=0.8)
    cards = shapes.foliage((2, 2, 2), 100, 0.1, "disc", np.random.default_rng(0))
    assert len(cards.faces) == 400 and np.all(cards.size() < 2.2)


def test_self_crossing_outline_is_rejected():
    with pytest.raises(ValueError):
        shapes.prism([(0, 0), (1, 1), (1, 0), (0, 1)], 1)


def test_boolean_difference():
    csg = pytest.importorskip("manifold3d") and __import__("components.geometry.csg", fromlist=["x"])
    holed = csg.difference(shapes.box((2, 2, 2)), [shapes.box((1, 1, 4))])
    assert volume(holed) == pytest.approx(6, abs=1e-4)


def test_subdivide_stays_watertight_and_respects_the_budget():
    mesh = subdivide(shapes.box((2, 2, 2)), 0.5, 10_000)
    assert is_watertight(mesh) and volume(mesh) == pytest.approx(8) and len(mesh.faces) > 100
    assert len(subdivide(shapes.box((2, 2, 2)), 0.01, 500).faces) <= 500


def test_invalid_meshes_are_detected():
    assert check_mesh(Mesh())[0]["code"] == "empty_mesh"
    assert check_mesh(Mesh([[np.nan, 0, 0]] * 3, [[0, 1, 2]]))[0]["code"] == "invalid_coordinates"
    assert check_mesh(Mesh([[0, 0, 0]] * 3, [[0, 1, 7]]))[0]["code"] == "invalid_indices"
    assert check_mesh(Mesh([[0, 0, 0]] * 3, [[0, 1, 2]]))[0]["code"] == "degenerate_faces"
    assert check_mesh(shapes.box((1, 1, 1)), max_faces=4)[0]["code"] == "too_many_faces"


def test_ply_round_trip_colors_and_render(tmp_path):
    mesh = merge([shapes.box((1, 1, 1)), shapes.ellipsoid((1, 1, 1)).transformed(translation=(2, 0, 0))])
    for pattern in PATTERNS:
        colors = surface_color(mesh.vertices, Material("m", pattern=pattern))
        assert colors.shape == (len(mesh.vertices), 3) and colors.min() >= 0 and colors.max() <= 1
    write_ply(tmp_path / "a.ply", mesh, colors)
    back, read = read_ply(tmp_path / "a.ply")
    assert np.array_equal(back.faces, mesh.faces) and np.allclose(back.vertices, mesh.vertices, atol=1e-6)
    assert np.allclose(read, colors, atol=1 / 255)
    coverage = {}
    image = render([(mesh, Material("m"))], Camera((1, -6, 3), (1, 0, 0)), Light(), 120, 80, coverage=coverage)
    assert image.shape == (80, 120, 3) and 0.01 < coverage[0] < 0.6
    save_png(tmp_path / "a.png", image)
    assert (tmp_path / "a.png").read_bytes().startswith(b"\x89PNG")
