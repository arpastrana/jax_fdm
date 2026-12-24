from math import radians

# compas
from compas.colors import ColorMap
from compas.geometry import Rotation
from compas.geometry import Translation

# jax_fdm
from jax_fdm.datastructures import FDNetwork
from jax_fdm.equilibrium import constrained_fdm
from jax_fdm.goals import NodeResidualDirectionGoal
from jax_fdm.losses import Loss
from jax_fdm.losses import SquaredError
from jax_fdm.optimization import SLSQP
from jax_fdm.parameters import EdgeForceDensityParameter
from jax_fdm.visualization import Plotter
from jax_fdm.visualization import PlotterCamera

# ==============================================================================
# Initial parameters
# ==============================================================================

length_arch = 5.0
num_segments = 10
q_init = -1
pz = -0.3

# ==============================================================================
# Create the base geometry of the arch
# ==============================================================================

length_segment = length_arch / num_segments

xs = [-length_arch / 2.0 + i * length_segment for i in range(num_segments + 1)]
nodes = [[x, 0.0, 0.0] for x in xs]
edges = [(i, i + 1) for i in range(num_segments)]

# ==============================================================================
# Create arch network
# ==============================================================================

network = FDNetwork.from_nodes_and_edges(nodes, edges)

# ==============================================================================
# Define structural system
# ==============================================================================

# define supports
network.node_support(0)
network.node_support(num_segments)

# apply loads to unsupported nodes
for node in network.nodes_free():
    network.node_load(node, load=[0.0, 0.0, pz])

# set initial q to all nodes
for edge in network.edges():
    network.edge_forcedensity(edge, q_init)

# ==============================================================================
# Define parameters
# ==============================================================================

parameters = []
for edge in network.edges():
    parameter = EdgeForceDensityParameter(edge)
    parameters.append(parameter)

# ==============================================================================
# Define goals
# ==============================================================================

constrained_networks = []
vertical_comps = [0.1, 0.2, 0.4, 0.8, 1.6, 3.2]

for vertical_comp in vertical_comps:
    goals = []
    goals.append(NodeResidualDirectionGoal(0, target=[-1.0, 0.0, -vertical_comp]))
    goals.append(
        NodeResidualDirectionGoal(num_segments, target=[1.0, 0.0, -vertical_comp]),
    )

    # ==============================================================================
    # Optimization
    # =============================================================================

    constrained_network = constrained_fdm(
        network,
        optimizer=SLSQP(),
        parameters=parameters,
        loss=Loss(SquaredError(goals)),
        maxiter=200,
        tol=1e-9,
    )

    constrained_networks.append(constrained_network)

# ==============================================================================
# Define the view
# ==============================================================================

# the camera looks from the side and slightly from above
azimuth = 35.0
elevation = 20.0

tilt = Rotation.from_axis_and_angle([1.0, 0.0, 0.0], radians(elevation - 90.0))
spin = Rotation.from_axis_and_angle([0.0, 0.0, 1.0], radians(-azimuth))
view = tilt * spin

# the far arches fade into the background and thin out
camera = PlotterCamera(view, depth_fade=0.25, depth_thin=0.7)

# ==============================================================================
# Instantiate plotter
# ==============================================================================

plotter = Plotter(figsize=(8, 5), camera=camera)

# color map
cmap = ColorMap.from_mpl("viridis")

# ==============================================================================
# Visualization
# ==============================================================================

for idx, c_network in enumerate(constrained_networks):
    color = cmap(1.0 - idx / len(constrained_networks))
    T = Translation.from_vector([0.0, -idx, 0.0])
    c_network = c_network.transformed(T)

    plotter.add(
        c_network,
        show_nodes=True,
        edgewidth=(0.5, 5),
        edgecolor=color,
        reactionscale=0.3,
    )

# show le crème
plotter.zoom_extents()
plotter.show()
