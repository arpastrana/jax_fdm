"""
Form-find a cablenet draped over two arches, after Boulic and Schwartz (2018).

The net pulls on every arch only within the plane of that arch, so a planar arch
is never bent sideways. The scene follows Figure 6 of the paper, and the condition
on the reactions is the in-plane condition of its second design approach.
"""

import os
from math import radians
from typing import NamedTuple

import numpy as np

# compas
from compas.colors import Color
from compas.geometry import Plane
from compas.geometry import Polygon
from compas.geometry import Polyline
from compas.geometry import Rotation
from compas.geometry import Translation
from compas.geometry import dot_vectors
from compas.geometry import transform_points
from compas.itertools import pairwise

# jax fdm
from jax_fdm.datastructures import FDMesh
from jax_fdm.datastructures import FDNetwork
from jax_fdm.equilibrium import constrained_fdm
from jax_fdm.equilibrium import fdm
from jax_fdm.goals import VertexResidualPlaneGoal
from jax_fdm.losses import Loss
from jax_fdm.losses import MeanSquaredError
from jax_fdm.optimization import LBFGSB
from jax_fdm.parameters import EdgeForceDensityParameter
from jax_fdm.parameters import EdgeGroupForceDensityParameter
from jax_fdm.visualization import Plotter
from jax_fdm.visualization import PlotterCamera
from jax_fdm.visualization import Viewer

# ==============================================================================
# Helper functions
# ==============================================================================


class ArchCurve(NamedTuple):
    """
    A parabolic arch with both feet on the ground, spanning along y before it turns.
    """

    center: list[float]  # point on the ground midway between the feet
    span: float  # distance between the feet
    rise: float  # height of the apex before the arch leans
    angle_plan: float  # rotation about the vertical axis, in degrees
    angle_lean: float  # rotation about the line between the feet, in degrees


def sample_arch(arch, share, num):
    """
    Sample points along the middle share of an arch, evenly spaced along its span.
    """
    points = []
    for step in np.linspace(-share, share, num).tolist():
        x, y, z = arch.center
        y += 0.5 * arch.span * step
        z += arch.rise * (1.0 - step**2)
        points.append([x, y, z])

    # lean the arch about the line between its feet, then turn it in plan
    lean = Rotation.from_axis_and_angle(
        [0.0, 1.0, 0.0],
        radians(arch.angle_lean),
        arch.center,
    )
    turn = Rotation.from_axis_and_angle(
        [0.0, 0.0, 1.0],
        radians(arch.angle_plan),
        arch.center,
    )

    return transform_points(points, turn * lean)


def measure_imbalance_forces(net):
    """
    Measure the force that the net exerts on every arch vertex, across its arch plane.
    """
    forces = []
    for vertices, normal in zip(arch_vertices, arch_normals):
        for vertex in vertices:
            force = dot_vectors(net.vertex_reaction(vertex), normal)
            forces.append(abs(force))

    return forces


def aim_camera(azimuth, elevation):
    """
    Aim a plotter camera around the vertical axis and above the ground, in degrees.
    """
    tilt = Rotation.from_axis_and_angle([1.0, 0.0, 0.0], radians(elevation - 90.0))
    spin = Rotation.from_axis_and_angle([0.0, 0.0, 1.0], radians(-azimuth))

    return PlotterCamera(tilt * spin, depth_fade=0.3, depth_thin=0.3)


def plot_cablenet(net, net_before, camera, file):
    """
    Plot a cablenet and the arches with some funky style.
    """
    plotter = Plotter(figsize=(8, 6), dpi=150, camera=camera)

    # trace the net to compare against with thin dashed lines
    if net_before is not None:
        plotter.add(
            net_before,
            edges=edges_cable,
            show_faces=False,
            show_vertices=False,
            show_loads=False,
            show_reactions=False,
            edgecolor=color_trace,
            edgewidth=0.5,
            edgestyle="dashed",
        )

    for network in arch_networks:
        plotter.add(
            network,
            show_nodes=False,
            show_loads=False,
            show_reactions=False,
            edgecolor=color_arch,
            edgewidth=3.0,
        )

    plotter.add(
        net,
        vertices=vertices_shown,
        edges=edges_cable,
        show_faces=False,
        show_vertices=True,
        vertexsize=12.0,
        show_loads=False,
        show_reactions=True,
        reactionscale=0.75,
        edgecolor="force",
        edgewidth=(0.5, 4.0),
    )

    plotter.zoom_extents()
    plotter.save(file)


# ==============================================================================
# Parameters
# ==============================================================================

length_x = 20.0  # long side of the net
length_y = 10.0  # short side of the net
nx = 20  # faces along the long side
ny = 10  # faces along the short side

q_interior = 1.0  # initial force density for the inner cables
q_boundary = 3.0  # initial force density for the boundary cables
q_bounds = (0.1, 50.0)  # force density bounds for optimization

share_net = 0.7  # share of the span of every arch that the net is attached to
shift_left = 0.25  # share of the short side that each left anchor moves inward
shift_right = (0.25, -0.1)  # shares of the short side the top right anchor moves

azimuth = 35.0  # camera angle around the vertical axis, in degrees
elevation = 25.0  # camera angle above the ground, in degrees

save = False
HERE = os.path.dirname(__file__)

# ==============================================================================
# Build the cablenet mesh
# ==============================================================================

mesh = FDMesh.from_meshgrid(dx=length_x, nx=nx, dy=length_y, ny=ny)
mesh.transform(Translation.from_vector([-length_x / 2.0, -length_y / 2.0, 0.0]))

# ==============================================================================
# Create arche curves
# ==============================================================================

arch_left = ArchCurve(
    center=[-5.0, 0.0, 0.0],
    span=12.0,
    rise=6.0,
    angle_plan=10.0,
    angle_lean=-15.0,
)
arch_right = ArchCurve(
    center=[5.0, 0.0, 0.0],
    span=10.0,
    rise=4.0,
    angle_plan=-15.0,
    angle_lean=0.0,
)

arches = [arch_left, arch_right]

# ==============================================================================
# Pin one line of vertices onto each arch
# ==============================================================================

arch_vertices = []
arch_normals = []
for arch in arches:
    vertices = [
        v
        for v in mesh.vertices()
        if abs(mesh.vertex_attribute(v, "x") - arch.center[0]) < 1e-6
    ]
    vertices = sorted(vertices, key=lambda v: mesh.vertex_attribute(v, "y"))
    points = sample_arch(arch, share_net, len(vertices))
    for vertex, point in zip(vertices, points):
        mesh.vertex_attributes(vertex, "xyz", point)

    # the two ends and the middle of an arch define its plane
    plane = Plane.from_three_points(points[0], points[len(points) // 2], points[-1])
    arch_vertices.append(vertices)
    arch_normals.append(list(plane.normal))

# ==============================================================================
# Assemble the structural system
# ==============================================================================

# the net is anchored to the ground at its corners and at the middle of its long sides
supports = list(mesh.vertices_where(vertex_degree=2))
for vertex in mesh.vertices_on_boundary():
    x, y, _ = mesh.vertex_coordinates(vertex)
    if abs(x) < 1e-6 and vertex not in supports:
        supports.append(vertex)

# jitter the corner supports for effect
for vertex in supports:
    x, y, _ = mesh.vertex_coordinates(vertex)
    if x < -0.5 * length_x + 1e-6:
        mesh.vertex_attribute(vertex, "y", y * (1.0 - 2.0 * shift_left))
    elif x > 0.5 * length_x - 1e-6 and y > 0.0:
        mesh.vertex_attribute(vertex, "x", x + shift_right[0] * length_y)
        mesh.vertex_attribute(vertex, "y", y + shift_right[1] * length_y)

# set supports
supports = supports + [vertex for vertices in arch_vertices for vertex in vertices]
for vertex in supports:
    mesh.vertex_support(vertex)

# find the edges representing cables, all but those along the arches
edges_cable = [edge for edge in mesh.edges() if not mesh.is_edge_fully_supported(edge)]

# assign force density values
for edge in mesh.edges():
    q = q_interior
    if mesh.is_edge_fully_supported(edge):
        q = 1.0e-6
    elif mesh.is_edge_on_boundary(edge):
        q = q_boundary
    mesh.edge_forcedensity(edge, q)

# ==============================================================================
# Define the optimization goals
# ==============================================================================

goals = []
for vertices, normal in zip(arch_vertices, arch_normals):
    goals += [VertexResidualPlaneGoal(vertex, target=normal) for vertex in vertices]

loss = Loss(MeanSquaredError(goals, name="ReactionInPlane"))

# ==============================================================================
# Parametrize the optimization problem by cables
# ==============================================================================

# walk the boundary from a corner support and cut a cable at every support
cables = []
cable = []
for u, v in pairwise(mesh.vertices_on_boundary()):
    edge = (u, v) if (u, v) in edges_cable else (v, u)
    cable.append(edge)
    if v in supports:
        cables.append(cable)
        cable = []

edges_boundary = [edge for cable in cables for edge in cable]
edges_inner = [edge for edge in edges_cable if edge not in edges_boundary]

# every boundary cable shares one force density, every inner edge has its own
parameters = [EdgeGroupForceDensityParameter(cable, *q_bounds) for cable in cables]
parameters += [EdgeForceDensityParameter(edge, *q_bounds) for edge in edges_inner]

# ==============================================================================
# Form-finding
# ==============================================================================

cablenet = fdm(mesh)

# ==============================================================================
# Constrained form-finding
# ==============================================================================

cablenet_opt = constrained_fdm(
    mesh,
    optimizer=LBFGSB(),
    loss=loss,
    parameters=parameters,
    maxiter=5000,
    tol=1e-12,
)

# ==============================================================================
# Report statistics
# ==============================================================================

cablenet.print_stats({"Imbalance forces": measure_imbalance_forces(cablenet)})
cablenet_opt.print_stats({"Imbalance forces": measure_imbalance_forces(cablenet_opt)})

# ==============================================================================
# Plotter
# ==============================================================================

color_arch = Color.from_rgb255(120, 120, 120)
color_trace = Color.from_rgb255(40, 40, 40)
cablenets = {"found": cablenet, "optimized": cablenet_opt}

# skip the supports on the ground, their reactions dwarf those on the arches
supports_arch = [vertex for vertices in arch_vertices for vertex in vertices]
vertices_shown = [v for v in mesh.vertices() if v not in supports or v in supports_arch]

# convert arches to networks so the plotter camera gives them a depth value
arch_networks = []
for arch in arches:
    network = FDNetwork()
    nodes = [network.add_node(x=x, y=y, z=z) for x, y, z in sample_arch(arch, 1.0, 61)]
    for u, v in pairwise(nodes):
        network.add_edge(u, v)
    arch_networks.append(network)

# ==============================================================================
# Save figures
# ==============================================================================

# seen along an arch, its plane is a line that the reactions should not leave
cameras = {
    "plan": None,
    "view": aim_camera(azimuth, elevation),
    "edge_left": aim_camera(arch_left.angle_plan, 0.0),
    "edge_right": aim_camera(arch_right.angle_plan, 0.0),
}

if save:
    for label, net in cablenets.items():
        for name, camera in cameras.items():
            # the plan and the view of the optimized net also trace the found net
            net_before = None
            if net is cablenet_opt and name in ("plan", "view"):
                net_before = cablenet

            file = os.path.join(HERE, f"cablenet_arches_{label}_{name}.png")
            plot_cablenet(net, net_before, camera, file)
            print("Figure saved to", file)

# ==============================================================================
# Viewer
# ==============================================================================

viewer = Viewer(width=1200, height=800, show_grid=True)

# adjust camera view to match the plotter camera
viewer.renderer.camera.target = cablenet_opt.centroid()
viewer.renderer.camera.rotation.x = radians(90.0 - elevation)
viewer.renderer.camera.rotation.z = radians(azimuth)
viewer.renderer.camera.distance = 35.0

viewer.add(
    cablenet,
    vertices=vertices_shown,
    edges=edges_cable,
    edgecolor="force",
    show_vertices=True,
    show_loads=False,
    reactionscale=0.75,
    faceopacity=0.5,
)

for arch in arches:
    polyline = Polyline(sample_arch(arch, 1.0, 61))
    viewer.add(polyline, linecolor=color_arch, linewidth=4, show_points=False)

# show the plane of every arch as a rectangle through its feet and its apex
color_plane = Color.from_rgb255(150, 210, 255)
for arch in arches:
    foot_start, apex, foot_end = np.array(sample_arch(arch, 1.0, 3))
    height = apex - np.array(arch.center)
    corners = np.array([foot_start, foot_end, foot_end + height, foot_start + height])

    # enlarge the rectangle about its middle to leave a margin around the arch
    middle = corners.mean(axis=0)
    corners = middle + 1.25 * (corners - middle)
    rectangle = Polygon(corners.tolist())
    viewer.add(rectangle, facecolor=color_plane, linecolor=color_arch, opacity=0.25)

viewer.show()
