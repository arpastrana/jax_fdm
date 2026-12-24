"""
Tests of reusing one viewer across several show cycles.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

compas_viewer = pytest.importorskip("compas_viewer")

from compas.geometry import Sphere  # noqa: E402
from jax_fdm.datastructures import FDNetwork  # noqa: E402
from jax_fdm.visualization import Viewer  # noqa: E402

# ==========================================================================
# Fixtures
# ==========================================================================


@pytest.fixture(scope="module")
def viewer():
    """
    The viewer of the module, since compas_viewer keeps one per process.
    """
    return Viewer(width=400, height=300)


@pytest.fixture
def network():
    """
    A single edge between two supports.
    """
    network = FDNetwork()
    a = network.add_node(x=0.0, y=0.0, z=0.0)
    b = network.add_node(x=1.0, y=0.0, z=0.0)
    network.add_edge(a, b)
    network.node_support(a)
    network.node_support(b)
    network.edge_forcedensity((a, b), -1.0)

    return network


# ==========================================================================
# Clear
# ==========================================================================


def test_clear_empties_scene_and_picking_colors(viewer, network):
    obj = viewer.add(network)
    viewer.add(Sphere(radius=1.0))
    assert obj in viewer.scene.objects

    viewer.clear()

    assert not list(viewer.scene.objects)
    assert not viewer.scene.instance_colors


def test_clear_then_add_repopulates(viewer, network):
    viewer.clear()

    obj = viewer.add(network)

    assert obj in viewer.scene.objects
    assert {child.name for child in obj.children} == {"Edges", "Reactions", "Loads"}

    viewer.clear()


# ==========================================================================
# Show
# ==========================================================================


def test_show_resets_running(viewer, monkeypatch):
    def fake_show(self):
        self.running = True

    monkeypatch.setattr(compas_viewer.Viewer, "show", fake_show)

    viewer.show()

    assert viewer.running is False


def test_show_resets_running_when_show_raises(viewer, monkeypatch):
    def broken_show(self):
        self.running = True
        raise RuntimeError("boom")

    monkeypatch.setattr(compas_viewer.Viewer, "show", broken_show)

    with pytest.raises(RuntimeError):
        viewer.show()

    assert viewer.running is False
