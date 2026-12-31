"""
Tests of the force density scene objects of the 2D plotter.
"""

from math import dist

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("compas_plotter")

from compas_plotter.scene import GraphObject  # noqa: E402
from compas_plotter.scene import MeshObject  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.colors import to_rgba_array  # noqa: E402

from compas.colors import Color  # noqa: E402
from compas.datastructures import Graph  # noqa: E402
from compas.datastructures import Mesh  # noqa: E402
from compas.geometry import add_vectors  # noqa: E402
from jax_fdm.datastructures import FDMesh  # noqa: E402
from jax_fdm.datastructures import FDNetwork  # noqa: E402
from jax_fdm.equilibrium import fdm  # noqa: E402
from jax_fdm.visualization import Plotter  # noqa: E402
from jax_fdm.visualization import PlotterCamera  # noqa: E402
from jax_fdm.visualization.plotters import FDMeshPlotterObject  # noqa: E402
from jax_fdm.visualization.plotters import FDNetworkPlotterObject  # noqa: E402
from jax_fdm.visualization.plotters import FDPlotterObject  # noqa: E402
from jax_fdm.visualization.style import COLOR_COMPRESSION  # noqa: E402
from jax_fdm.visualization.style import COLOR_POINT  # noqa: E402
from jax_fdm.visualization.style import COLOR_SUPPORT  # noqa: E402
from jax_fdm.visualization.style import point_colors  # noqa: E402
from jax_fdm.visualization.style import reaction_arrows  # noqa: E402
from jax_fdm.visualization.style import reaction_color_default  # noqa: E402

# ==========================================================================
# Fixtures
# ==========================================================================


@pytest.fixture
def network():
    """
    A solved arch of six nodes along the x axis, loaded in the plane of the plot.
    """
    network = FDNetwork()

    num_nodes = 6
    for i in range(num_nodes):
        network.add_node(x=float(i), y=0.0, z=0.0)
    for i in range(num_nodes - 1):
        network.add_edge(i, i + 1)

    network.node_support(0)
    network.node_support(num_nodes - 1)
    network.edges_forcedensities(-1.0, keys=list(network.edges()))
    network.nodes_loads([0.0, -0.2, 0.0], keys=list(range(1, num_nodes - 1)))

    return fdm(network)


@pytest.fixture
def mesh():
    """
    A solved meshgrid supported on its boundary and loaded out of plane.
    """
    mesh = FDMesh.from_meshgrid(dx=3, nx=3)

    for vertex in mesh.vertices_on_boundary():
        mesh.vertex_support(vertex)
    mesh.edges_forcedensities(-2.0, keys=list(mesh.edges()))
    mesh.vertices_loads([0.0, 0.0, -0.5], keys=list(mesh.vertices_free()))

    return fdm(mesh)


@pytest.fixture
def plotter():
    plotter = Plotter()
    yield plotter
    # pyplot keeps every figure open until it is closed
    if plotter._axes is not None:
        plt.close(plotter.figure)


# ==========================================================================
# Helpers
# ==========================================================================


def edge_collection(obj: FDPlotterObject) -> LineCollection:
    """
    The collection that holds the drawn edges.
    """
    return next(o for o in obj._mpl_objects if isinstance(o, LineCollection))


def patch_collections(obj: FDPlotterObject) -> list[PatchCollection]:
    """
    The collections of the faces, the markers and the arrows, in drawing order.
    """
    return [o for o in obj._mpl_objects if isinstance(o, PatchCollection)]


def load_tips(obj: FDPlotterObject) -> list[list[float]]:
    """
    The tip of every load arrow.
    """
    anchors, vectors = obj._load_arrow_data(obj.view_xyz())
    tips = [add_vectors(anchor, vector) for anchor, vector in zip(anchors, vectors)]

    return tips


# ==========================================================================
# Dispatch
# ==========================================================================


def test_fd_datastructures_dispatch_to_fd_objects(plotter, network, mesh):
    assert type(plotter.add(network)) is FDNetworkPlotterObject
    assert type(plotter.add(mesh)) is FDMeshPlotterObject


def test_plain_compas_types_dispatch_upstream(plotter):
    graph = Graph()
    a = graph.add_node(x=0.0, y=0.0, z=0.0)
    b = graph.add_node(x=1.0, y=1.0, z=0.0)
    graph.add_edge(a, b)

    assert type(plotter.add(graph)) is GraphObject
    assert type(plotter.add(Mesh.from_meshgrid(dx=1, nx=1))) is MeshObject


# ==========================================================================
# Edges
# ==========================================================================


def test_edge_colors_by_force(plotter, network):
    obj = plotter.add(network, edgecolor="force")

    colors = to_rgba_array(edge_collection(obj).get_color())
    # the arch is fully compressive
    assert np.allclose(colors[:, :3], COLOR_COMPRESSION.rgb)


def test_edge_widths_remap_forces(plotter, network):
    obj = plotter.add(network, edgewidth=(1.0, 3.0))

    widths = np.atleast_1d(edge_collection(obj).get_linewidth())
    assert len(widths) == network.number_of_edges()
    # the outermost edges carry more force than the crown
    assert 1.0 <= widths.min() < widths.max() <= 3.0


def test_edge_width_scalar_broadcasts(plotter, network):
    obj = plotter.add(network, edgewidth=2.5)

    widths = np.atleast_1d(edge_collection(obj).get_linewidth())
    assert np.allclose(widths, 2.5)
    # a solid line has no dash pattern
    assert edge_collection(obj).get_linestyle()[0][1] is None


def test_edge_style_dashes_the_edges(plotter, network):
    obj = plotter.add(network, edgestyle="dashed")

    assert edge_collection(obj).get_linestyle()[0][1] is not None


def test_edge_width_dict_passes_through(plotter, network):
    thick, *thin = network.edges()
    edgewidth = {edge: 1.0 for edge in thin}
    edgewidth[thick] = 4.0
    obj = plotter.add(network, edgewidth=edgewidth)

    widths = np.atleast_1d(edge_collection(obj).get_linewidth())
    assert sorted(set(widths.tolist())) == [1.0, 4.0]


# ==========================================================================
# Arrows
# ==========================================================================


def test_arrow_counts(plotter, network):
    obj = plotter.add(network)

    loads, reactions = patch_collections(obj)
    # the four loaded free nodes and the two supports
    assert len(loads.get_paths()) == 4
    assert len(reactions.get_paths()) == 2


def test_arrow_visibility_flags(plotter, network):
    obj = plotter.add(network, show_loads=False, show_reactions=False)

    assert not patch_collections(obj)


def test_arrows_below_tolerance_are_skipped(plotter, network):
    obj = plotter.add(network, loadtol=1e6, show_reactions=False)

    assert not patch_collections(obj)


def test_point_filter_selects_the_markers_and_arrows(plotter, network, mesh):
    obj = plotter.add(network, show_loads=False, show_nodes=True, nodes=[0])
    assert obj.points == [0]
    # one support selected, of two
    markers, reactions = patch_collections(obj)
    assert len(markers.get_paths()) == 1
    assert len(reactions.get_paths()) == 1

    corner = next(iter(mesh.vertices_where(vertex_degree=2)))
    obj = plotter.add(mesh, show_loads=False, show_vertices=True, vertices=[corner])
    assert obj.points == [corner]
    # the faces come first, then the markers and the reactions last
    _, markers, reactions = patch_collections(obj)
    assert len(markers.get_paths()) == 1
    assert len(reactions.get_paths()) == 1


def test_reaction_color_follows_force_coloring(plotter, network):
    obj = plotter.add(network, edgecolor="force")

    assert obj.reaction_color == reaction_color_default("force")


def test_reaction_arrows_default_clearance_is_zero():
    """
    Without clearances the anchors are not shifted, in tension or in compression.
    """
    origins = [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    reactions = [[1.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]
    # one point in tension, one in compression
    forces = [[1.0], [-1.0]]

    anchors, vectors = reaction_arrows(origins, reactions, forces, scale=1.0, tol=1e-3)

    # tension stays at the point, compression backs off by its own vector
    assert np.allclose(anchors, [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert np.allclose(vectors, [[-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])


# ==========================================================================
# Arrow clearance
# ==========================================================================


def test_load_arrows_clear_the_node_markers(plotter, network):
    obj = plotter.add(network, show_nodes=True)
    radius = obj.point_marker_radius()
    assert radius > 0.0

    node = 1
    gap = dist(load_tips(obj)[node], network.node_coordinates(node))
    assert gap == pytest.approx(radius)


def test_load_arrows_touch_hidden_nodes(plotter, network):
    obj = plotter.add(network)
    assert obj.point_marker_radius() == 0.0

    node = 1
    assert load_tips(obj)[node] == pytest.approx(network.node_coordinates(node))


def test_reaction_arrows_clear_the_node_markers(plotter, network):
    obj = plotter.add(network, show_nodes=True)

    # the arch is compressive, so the reaction arrow points at its support
    anchors, vectors = obj._reaction_arrow_data(obj.view_xyz())
    tip = add_vectors(anchors[0], vectors[0])
    gap = dist(tip, network.node_coordinates(0))
    assert gap == pytest.approx(obj.point_marker_radius())


# ==========================================================================
# Point colors
# ==========================================================================


def test_point_colors_mark_the_supports(plotter, network):
    obj = plotter.add(network, show_nodes=True)

    assert obj.nodecolor[0] == COLOR_SUPPORT
    assert obj.nodecolor[1] == Color.white()


def test_point_colors_default_to_grey():
    """
    The 3D backends pass no default color, so their free points stay grey.
    """
    colors = point_colors([0, 1], supports=[])

    assert colors == {0: COLOR_POINT, 1: COLOR_POINT}


# ==========================================================================
# Redraw and zoom
# ==========================================================================


def test_redraw_replaces_artists(plotter, network):
    obj = plotter.add(network, show_nodes=True)
    before = list(obj._mpl_objects)

    network.edges_forcedensities(-5.0, keys=list(network.edges()))
    obj.redraw()

    assert len(obj._mpl_objects) == len(before)
    assert not set(obj._mpl_objects) & set(before)
    # the old artists are off the canvas
    assert all(artist.axes is None for artist in before)


def test_viewdata_covers_arrows(plotter, network):
    obj = plotter.add(network, reactionscale=10.0)

    xs = [x for x, _ in obj.viewdata()]
    node_xs = [network.node_coordinates(node)[0] for node in network.nodes()]
    # the scaled reaction arrows reach beyond the nodes
    assert min(xs) < min(node_xs) or max(xs) > max(node_xs)


# ==========================================================================
# Mesh faces
# ==========================================================================


def test_mesh_draws_faces_by_default(plotter, mesh):
    obj = plotter.add(mesh, show_loads=False, show_reactions=False)

    assert len(patch_collections(obj)) == 1


def test_mesh_faces_can_be_hidden(plotter, mesh):
    obj = plotter.add(mesh, show_faces=False, show_loads=False, show_reactions=False)

    assert not patch_collections(obj)


def test_mesh_facecolor_paints_the_faces(plotter, mesh):
    facecolor = {face: Color.red() for face in mesh.faces()}
    obj = plotter.add(
        mesh,
        facecolor=facecolor,
        show_loads=False,
        show_reactions=False,
    )

    (faces,) = patch_collections(obj)
    colors = to_rgba_array(faces.get_facecolor())
    assert np.allclose(colors[:, :3], Color.red().rgb)


def test_mesh_facecolor_defaults_to_no_override(plotter, mesh):
    obj = plotter.add(mesh, show_loads=False, show_reactions=False)

    assert len(obj.facecolor) == 0


# ==========================================================================
# Camera
# ==========================================================================


def test_no_camera_draws_in_datastructure_order(plotter, mesh):
    """
    Without a camera nothing is sorted, although the mesh is not flat.
    """
    obj = plotter.add(mesh)

    expected = [
        [mesh.vertex_coordinates(u)[:2], mesh.vertex_coordinates(v)[:2]]
        for u, v in mesh.edges()
    ]
    assert np.allclose(edge_collection(obj).get_segments(), expected)


def test_camera_angles_aim_the_view():
    # the default camera looks straight down, so its view is the plan
    plan = PlotterCamera().viewworld()
    assert np.allclose(plan.matrix, np.eye(4))

    # from the front, world x runs across the screen, world z up it and world y away
    front = np.asarray(PlotterCamera(0.0, 0.0).viewworld().matrix)[:3, :3]
    assert np.allclose(front @ [1.0, 2.0, 3.0], [1.0, 3.0, -2.0])

    # the depth effects are given by name
    with pytest.raises(TypeError):
        PlotterCamera(0.0, 0.0, 0.5)  # pyright: ignore[reportCallIssue]


def test_camera_fades_and_shrinks_the_far_markers(plotter, network):
    # a camera looking down the x axis, so node 0 of the arch is the nearest
    plotter.camera = PlotterCamera(-90.0, 0.0, depth_fade=1.0, depth_thin=0.5)
    obj = plotter.add(network, show_nodes=True, show_loads=False, show_reactions=False)
    plotter.redraw()

    (markers,) = patch_collections(obj)
    colors = to_rgba_array(markers.get_facecolor())[:, :3]
    widths = [path.get_extents().width for path in markers.get_paths()]

    # the farthest support is drawn first, faded into the white background
    assert colors[0] == pytest.approx((1.0, 1.0, 1.0))
    assert colors[-1] == pytest.approx(COLOR_SUPPORT.rgb)
    assert widths[0] == pytest.approx(0.5 * widths[-1])
