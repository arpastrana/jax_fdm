"""
Tests of the force density scene objects of the 3D viewer.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("compas_viewer")

from compas.colors import Color  # noqa: E402
from jax_fdm.datastructures import FDMesh  # noqa: E402
from jax_fdm.datastructures import FDNetwork  # noqa: E402
from jax_fdm.visualization import Viewer  # noqa: E402
from jax_fdm.visualization.viewers.scene_objects import FDGroupObject  # noqa: E402
from jax_fdm.visualization.viewers.scene_objects import FDMeshObject  # noqa: E402
from jax_fdm.visualization.viewers.scene_objects import FDNetworkObject  # noqa: E402
from jax_fdm.visualization.viewers.sidebar import FDObjectSetting  # noqa: E402

# Created first, so later test files find the jax_fdm wrapper as the viewer singleton
VIEWER = Viewer(width=400, height=300)

STYLE_KWARGS = {
    "edgecolor": "force",
    "edgewidth": (0.05, 0.25),
    "show_loads": True,
    "show_reactions": True,
}
NETWORK_KWARGS = {"show_nodes": True, **STYLE_KWARGS}
MESH_KWARGS = {"show_vertices": True, **STYLE_KWARGS}

# ==========================================================================
# Fixtures
# ==========================================================================


@pytest.fixture
def network():
    """
    A chain of three edges with a load on node 1 and a reaction on node 0.
    """
    network = FDNetwork()
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 1.0), (3.0, 0.0, 0.0)]
    for key, (x, y, z) in enumerate(points):
        network.add_node(key=key, x=x, y=y, z=z)
    for u, v in [(0, 1), (1, 2), (2, 3)]:
        network.add_edge(u, v)
        network.edge_forcedensity((u, v), -1.0)
        network.edge_attribute((u, v), "force", 1.0)
    network.node_support(0)
    network.node_support(3)
    network.node_load(1, [0.0, 0.0, -1.0])
    network.node_attributes(0, names=("rx", "ry", "rz"), values=(0.5, 0.0, 0.5))

    return network


@pytest.fixture
def mesh():
    """
    A single quad with a load on vertex 2 and a reaction on vertex 0.
    """
    points = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    mesh = FDMesh.from_vertices_and_faces(points, [[0, 1, 2, 3]])
    mesh.vertex_support(0)
    mesh.vertex_load(2, [0.0, 0.0, -1.0])
    mesh.vertex_attributes(0, names=("rx", "ry", "rz"), values=(0.3, 0.0, 0.4))
    for edge in mesh.edges():
        mesh.edge_forcedensity(edge, -1.0)
        mesh.edge_attribute(edge, "force", -1.0)

    return mesh


# ==========================================================================
# Helpers
# ==========================================================================


def build_object(datastructure, is_fused=False):
    """
    Build the scene object of a datastructure with its points and arrows shown.
    """
    if isinstance(datastructure, FDMesh):
        kwargs = {"item": datastructure, "fuse": is_fused, **MESH_KWARGS}
        return FDMeshObject(context="Viewer", **kwargs)

    kwargs = {"item": datastructure, "fuse": is_fused, **NETWORK_KWARGS}
    return FDNetworkObject(context="Viewer", **kwargs)


def move_network(network):
    for node in network.nodes():
        x, y, z = network.node_coordinates(node)
        network.node_attributes(node, names="xyz", values=(x, y, z + 0.5 * node))
    network.edge_attribute((1, 2), "force", -2.0)


def move_mesh(mesh):
    for vertex in mesh.vertices():
        x, y, z = mesh.vertex_coordinates(vertex)
        mesh.vertex_attributes(vertex, names="xyz", values=(x, y, z + 0.3 * vertex))
    mesh.edge_attribute((0, 1), "force", 2.0)


def category_soups(obj):
    """
    The soup of every fused category child, by name.
    """
    children = [child for child in obj.children if hasattr(child, "build_soup")]
    soups = {child.name: child.build_soup() for child in children}

    return soups


def category_groups(obj):
    """
    The group of every per-element category, by name.
    """
    children = [child for child in obj.children if isinstance(child, FDGroupObject)]
    groups = {child.name: child for child in children}

    return groups


def fused_slots(obj):
    """
    The fused soup of every category, split into one block per element key.
    """
    candidates = {
        "Edges": obj.edges,
        obj.points_name: obj.points,
        "Reactions": obj.reaction_points,
        "Loads": obj.load_points,
    }

    slots = {}
    for name, (positions, colors) in category_soups(obj).items():
        keys = candidates[name]
        blocks = zip(np.split(positions, len(keys)), np.split(colors, len(keys)))
        slots[name] = dict(zip(keys, blocks))

    return slots


def assert_elements_match_slots(unfused, fused):
    """
    Check the soup of every element child against its slot of the fused soup.
    """
    slots = fused_slots(fused)
    groups = category_groups(unfused)
    assert groups.keys() == slots.keys()

    for name, group in groups.items():
        for child in group.children:
            positions, colors = child.build_soup()
            positions_fused, colors_fused = slots[name][child.key]
            np.testing.assert_array_equal(positions, positions_fused, child.name)
            np.testing.assert_array_equal(colors, colors_fused, child.name)


def faces_child(obj):
    return next(child for child in obj.children if child.name == "Faces")


def edge_children(obj):
    return category_groups(obj)["Edges"].children


# ==========================================================================
# Update
# ==========================================================================


def test_fused_update_matches_rebuild(network, mesh):
    """
    After a move and an update, every fused soup equals that of a new object.
    """
    for datastructure, move in ((network, move_network), (mesh, move_mesh)):
        obj = build_object(datastructure, is_fused=True)

        move(datastructure)
        obj.update()
        fresh = build_object(datastructure, is_fused=True)

        updated, rebuilt = category_soups(obj), category_soups(fresh)
        assert updated
        assert updated.keys() == rebuilt.keys()
        for name in rebuilt:
            for got, expected in zip(updated[name], rebuilt[name]):
                np.testing.assert_array_equal(got, expected, err_msg=name)


def test_unfused_elements_match_fused_soups(network, mesh):
    for datastructure in (network, mesh):
        unfused = build_object(datastructure)
        fused = build_object(datastructure, is_fused=True)

        assert_elements_match_slots(unfused, fused)


def test_unfused_update_matches_rebuild(network, mesh):
    """
    After a move and an update, every element soup equals its fused slot anew.
    """
    for datastructure, move in ((network, move_network), (mesh, move_mesh)):
        unfused = build_object(datastructure)

        move(datastructure)
        unfused.update()
        fused = build_object(datastructure, is_fused=True)

        assert_elements_match_slots(unfused, fused)


# ==========================================================================
# Scene tree
# ==========================================================================


def test_unfused_tree_shape(network):
    """
    The object is a tree of one group per category and one child per element.
    """
    obj = build_object(network)
    groups = category_groups(obj)
    assert set(groups) == {"Edges", "Nodes", "Loads", "Reactions"}

    edges = groups["Edges"].children
    nodes = groups["Nodes"].children
    assert [child.key for child in edges] == obj.edges
    assert [child.key for child in nodes] == obj.points
    assert [child.name for child in edges] == [f"Edge {edge}" for edge in obj.edges]
    assert [child.name for child in nodes] == [f"Node {node}" for node in obj.points]

    # arrows below tolerance at add time are pruned
    assert [child.name for child in groups["Loads"].children] == ["Load 1"]
    assert [child.name for child in groups["Reactions"].children] == ["Reaction 0"]

    for group in groups.values():
        assert all(child.fd_parent is obj for child in group.children)


def test_sidebar_readout_installed_and_populates(network):
    """
    Selecting an element child fills the sidebar with its attributes.
    """
    setting = VIEWER.ui.sidebar.object_setting
    assert isinstance(setting, FDObjectSetting)

    obj = VIEWER.add(network, **NETWORK_KWARGS)
    edge_child = edge_children(obj)[0]
    edge_child.is_selected = True
    try:
        setting.update()
        form = setting.children[0]
        nodes = [node for node in form.tree.traverse() if not node.is_root]
        attributes = {node.name: node.attributes.get("value") for node in nodes[1:]}

        assert nodes[0].name == "Edge"
        assert set(attributes) == {"key", "q", "force", "length"}
        assert attributes["key"] == "(0, 1)"
        assert attributes["q"] == "-1"
    finally:
        edge_child.is_selected = False
        VIEWER.clear()


# ==========================================================================
# Points
# ==========================================================================


def test_point_kwargs_speak_the_datastructure_vocabulary(network, mesh):
    obj = FDNetworkObject(item=network, context="Viewer", show_nodes=True, nodesize=0.4)
    assert all(size == 0.4 for size in obj.point_size.values())
    assert "Nodes" in {child.name for child in obj.children}

    obj = FDMeshObject(item=mesh, context="Viewer", show_vertices=True, vertexsize=0.4)
    assert all(size == 0.4 for size in obj.point_size.values())
    assert "Vertices" in {child.name for child in obj.children}


def test_point_filter_selects_the_arrows(network, mesh):
    obj = FDNetworkObject(item=network, context="Viewer", nodes=[0, 1])
    assert obj.points == [0, 1]
    assert obj.load_points == [0, 1]
    assert obj.reaction_points == [0, 1]

    obj = FDMeshObject(item=mesh, context="Viewer", vertices=[0])
    assert obj.points == [0]
    assert obj.load_points == [0]
    assert obj.reaction_points == [0]


def test_adjacency_is_frozen_and_complete(network, mesh):
    for datastructure in (network, mesh):
        obj = build_object(datastructure)

        assert set(obj.adjacency) == set(obj.points)
        for point, edges in obj.adjacency.items():
            assert sorted(edges) == sorted(obj.point_edges(point))


# ==========================================================================
# Faces
# ==========================================================================


def test_facecolor_reaches_the_faces_surface(mesh):
    facecolor = {face: Color.red() for face in mesh.faces()}
    obj = FDMeshObject(item=mesh, context="Viewer", facecolor=facecolor)

    colors = faces_child(obj).facecolor
    assert {int(key) for key in colors} == set(mesh.faces())
    assert all(color.rgb == Color.red().rgb for color in colors.values())


def test_facecolor_defaults_to_no_override(mesh):
    obj = FDMeshObject(item=mesh, context="Viewer")

    assert len(faces_child(obj).facecolor) == 0


# ==========================================================================
# Edge opacity
# ==========================================================================


def test_edgeopacity_reaches_the_edges(network, mesh):
    for item, cls in ((network, FDNetworkObject), (mesh, FDMeshObject)):
        obj = cls(item=item, context="Viewer", edgeopacity=1.0)

        assert obj.edge_opacity == 1.0
        assert all(child.opacity == 1.0 for child in edge_children(obj))


def test_edgeopacity_leaves_the_other_categories(network, mesh):
    for item, cls in ((network, FDNetworkObject), (mesh, FDMeshObject)):
        obj = cls(item=item, context="Viewer", show_points=True, edgeopacity=0.3)
        assert obj.edge_opacity == 0.3

        for name, group in category_groups(obj).items():
            if name != "Edges":
                opacities = [child.opacity for child in group.children]
                assert all(opacity == obj.default_opacity for opacity in opacities)


def test_edgeopacity_defaults_to_the_shared_opacity(network, mesh):
    for item, cls in ((network, FDNetworkObject), (mesh, FDMeshObject)):
        obj = cls(item=item, context="Viewer")

        assert obj.edge_opacity == obj.default_opacity
        assert all(child.opacity == 0.75 for child in edge_children(obj))
