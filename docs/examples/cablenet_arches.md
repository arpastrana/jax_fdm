# Cable-net Reactions

Arches can lift a cable-net off the ground and articulate its shape gracefully.
The interaction between the net and the arches, however, requires a delicate balance.
That is because the net's prestress can pull the arches sideways and overturn them if the net forces are not properly calibrated.
The arches would then work as beams and need beefy sections and bulky rigid foundations that counteract the lateral drift.
Not quite the lightweight design we envision.
<!-- It would be structurally more efficient to tune the net's prestress so that it only pulls "downward", in the plane of every supporting arch. -->

In this example, we will optimize the forces in a rectangular cable-net stretched over two planar, tilted arches.
We will first simulate the net with the FDM and identify that the net's reactions push both arches laterally, causing out-of-plane bending and torsion.
Then we will formulate the in-plane reaction force condition as a goal, and let a gradient-based optimizer find the force densities that match it so that the net reactions finally lie in the arches' planes.

This [script][script] has the geometry helpers and the drawing code in full.

!!! note

    This example is inspired by the work of Boulic and Schwartz (2018), who introduced a variant of the constrained force density method to restrain a net's reaction forces to curve planes in the context of bending-active structures.[^boulic]

## The net

This time we start from a rectangular mesh grid, 20 meters by 10, cut into one-meter cells.
The cable-net is centered on the origin.

```python
from compas.geometry import Translation

from jax_fdm.datastructures import FDMesh


length_x = 20.0  # long side of the net in m
length_y = 10.0  # short side of the net in m
nx = 20  # faces along the long side
ny = 10  # faces along the short side

mesh = FDMesh.from_meshgrid(dx=length_x, nx=nx, dy=length_y, ny=ny)
mesh.transform(Translation.from_vector([-length_x / 2.0, -length_y / 2.0, 0.0]))
```

![Flat mesh grid of the cable-net](../assets/images/cablenet_arches_net.png)

## Two arches

For simplicity, we model both arches as parabolas with their endpoints anchored to the ground.
An `ArchCurve` container defines an arch based on the ground point midway between its endpoints, its span and rise, and its orientation.

```python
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
```

![Two arches standing over the flat mesh grid, each in its plane](../assets/images/cablenet_arches_net_arches.png)

The left arch is the taller and the longer of the two.
It is tilted 10 degrees counterclockwise in plan and then slanted 15 degrees westward, away from the middle of the net.
The right one is shallower and stands upright after a single tilt of 15 degrees clockwise.
The blue rectangle around each curve marks the plane it lives in.

The function `sample_arch(arch, share, num)` is a helper that samples points along an arch, evenly spaced along its span.
The `share` argument picks how much of the span we sample: 1.0 runs from foot to foot, and a smaller value keeps to the middle of the arch.

Neither arch sits square to the grid, and that is on purpose.
An arch aligned with the mesh on a symmetric net would meet the in-plane condition by symmetry alone, and we would have nothing to solve.

## Stretching the net over the arches

Next, we translate one row of mesh vertices onto each arch.
This row is the one that passes through the arch's center, and we sort its vertices along the short side of the net.

```python
from compas.geometry import Plane


share_net = 0.7  # share of the span of every arch that the net is attached to

arch_vertices = []
arch_normals = []

for arch in arches:
    vertices = []
    for vertex in mesh.vertices():
        x = mesh.vertex_attribute(vertex, "x")
        if abs(x - arch.center[0]) < 1e-6:
            vertices.append(vertex)
    vertices = sorted(vertices, key=lambda v: mesh.vertex_attribute(v, "y"))

    points = sample_arch(arch, share_net, len(vertices))
    for vertex, point in zip(vertices, points):
        mesh.vertex_attributes(vertex, "xyz", point)

    # the two ends and the middle of an arch define its plane
    plane = Plane.from_three_points(points[0], points[len(points) // 2], points[-1])
    arch_vertices.append(vertices)
    arch_normals.append(list(plane.normal))
```

The net only holds on to the middle 70% of each span, which is mostly for the looks.
The rest of the arch carries on past the edge of the net and down to its feet.
We additionally compute the plane of each arch from three of its points (first, middle, and last), and keep the plane's normal vector.

## Supports and cables

The net is anchored at six supports on the ground: the four corners of the grid and the middle of its two long sides.
We can find the corners topologically without having to bookkeep vertex indices or keys since they are the only vertices with two neighbors.

```python
supports = list(mesh.vertices_where(vertex_degree=2))
for vertex in mesh.vertices_on_boundary():
    x, y, _ = mesh.vertex_coordinates(vertex)
    if abs(x) < 1e-6 and vertex not in supports:
        supports.append(vertex)
```

The script also nudges three of these anchors out of a perfect rectangle, which makes the net less regular.

The net's vertices previously snapped to the arches are supports too.
The shape of the arches is an architectural design input here, so the net is not allowed to move them, and the reaction at each of these vertices is the force that the net and the arch trade with each other.
The orientation of the 22 reactions on the arches is what we will optimize.

```python
supports = supports + [vertex for vertices in arch_vertices for vertex in vertices]
for vertex in supports:
    mesh.vertex_support(vertex)
```

!!! note

    A cool extension of this example would be to optimize the arch shape and the cable-net simultaneously.
    Give it a try!

The mesh edges that run *along* an arch are fully fixed and therefore they do not represent cables in a strict sense.
They are a mesh modeling convenience.
We set these edges aside to avoid biasing the directions of the reaction forces at the supports they connect.
Otherwise, the optimizer could cheat its way to the in-plane condition by artificially blowing up the force densities of these edges.

```python
edges_cable = [edge for edge in mesh.edges() if not mesh.is_edge_fully_supported(edge)]
```

Finally the starting force densities: 3.0 kN/m on the boundary cables, so the edge of the net stays taut, and 1.0 kN/m everywhere inside.
The edges along the arches get a tiny force density, because a value of zero is not allowed, and will be skipped during optimization.

```python
q_interior = 1.0  # initial force density for the inner cables in kN/m
q_boundary = 3.0  # initial force density for the boundary cables in kN/m

for edge in mesh.edges():
    q = q_interior
    if mesh.is_edge_fully_supported(edge):
        q = 1.0e-6
    elif mesh.is_edge_on_boundary(edge):
        q = q_boundary
    mesh.edge_forcedensity(edge, q)
```

## Before: pushing sideways

One `fdm` call provides us with the equilibrium configuration of the cable-net for the prescribed force densities.

```python
from jax_fdm.equilibrium import fdm


cablenet = fdm(mesh)
```

![Cable-net over arches, form-found from the starting force densities](../assets/images/cablenet_arches_found.png)

It looks alright.
The net rides over both arches, dips into a saddle between them, and sweeps down to its anchors in scalloped edges.
The green arrows are the reactions on the arches.

Do the arrows lie in the planes of the arches?
To find out, we project the reaction at every arch vertex onto the normal of its arch, which leaves the part of the force that acts *across* the plane.

```python
from compas.geometry import dot_vectors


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


cablenet.print_stats({"Imbalance forces": measure_imbalance_forces(cablenet)})
```

`print_stats` reports the usual force densities, forces and lengths, and appends our extra row:

| Quantity | Smallest | Largest | Mean |
| --- | --- | --- | --- |
| Imbalance force (kN) | 0.009 | 0.949 | 0.281 |

The reactions on the arches are a few kilonewtons at most, so an imbalance of almost one is no rounding error.
Our net is in perfect equilibrium, but it is also bending both arches the wrong way.

Looking at the structure along each arch further confirms the issue.
From this view, the plane of an arch collapses into a single line, and a reaction either sits on that line or it does not.

![Form-found net seen along the left arch](../assets/images/cablenet_arches_found_edge_left.png)

![Form-found net seen along the right arch](../assets/images/cablenet_arches_found_edge_right.png)

The largest out-of-plane forces occur where the arches meet the net's boundary cables.
On the left arch the arrows splay around the line instead of stacking on it.
On the right arch most of them cluster near the top, but the one at the low end kicks out to the side.

## The in-plane condition as a goal

Let's tweak the cable-net prestress to arrive at a lighter arch design.
A [`VertexResidualPlaneGoal`](../api/jax_fdm.goals.md) drives the reaction at a vertex into a plane.
Supplying a normal vector is sufficient to define the target plane, since the goal makes the reaction vector as perpendicular to that normal as possible.

```python
from jax_fdm.goals import VertexResidualPlaneGoal
from jax_fdm.losses import Loss
from jax_fdm.losses import MeanSquaredError


goals = []
for vertices, normal in zip(arch_vertices, arch_normals):
    goals += [VertexResidualPlaneGoal(vertex, target=normal) for vertex in vertices]

loss = Loss(MeanSquaredError(goals, name="ReactionInPlane"))
```

The goal compares directions and ignores magnitudes.
This is important because the lazy way to remove a sideways reaction force is to drive the net prestress to zero.
With a direction-only goal, the optimizer has to *rotate* each reaction into the plane instead of letting the net go slack over the arches.
We say nothing about which way a reaction points within its plane, nor about how large it is, which leaves the net plenty of room to find its own shape.

## One force density per boundary cable

We extract the boundary cables from the structure by walking around the boundary of the mesh and finding the edges that form a continuous cable between two supports.

```python
from compas.itertools import pairwise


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
```

Every boundary cable then shares a *single* force density through an `EdgeGroupForceDensityParameter`, whereas each inner edge is parametrized individually.
Tying a boundary cable to one force density keeps the edge of the net a smooth curve, without a kink where it meets an arch.
We bound all the force densities between 0.1 and 50 kN/m so that every cable stays in tension.

```python
from jax_fdm.parameters import EdgeForceDensityParameter
from jax_fdm.parameters import EdgeGroupForceDensityParameter


q_bounds = (0.1, 50.0)  # force density bounds for optimization in kN/m

parameters = [EdgeGroupForceDensityParameter(cable, *q_bounds) for cable in cables]
parameters += [EdgeForceDensityParameter(edge, *q_bounds) for edge in edges_inner]
```

## After: every reaction in its right plane

We hand the loss, the parameters and an optimizer that supports box constraints on the parameters to `constrained_fdm`.
Then, we let it rip.

```python
from jax_fdm.equilibrium import constrained_fdm
from jax_fdm.optimization import LBFGSB


cablenet_opt = constrained_fdm(
    mesh,
    optimizer=LBFGSB(),
    loss=loss,
    parameters=parameters,
    maxiter=5000,
    tol=1e-12,
)

cablenet_opt.print_stats({"Imbalance forces": measure_imbalance_forces(cablenet_opt)})
```

The optimizer stops after 31 iterations with a loss of about 2e-13.

| Quantity | Form-found | Optimized |
| --- | --- | --- |
| Largest imbalance force (kN) | 0.949 | 0.000 |
| Mean imbalance force (kN) | 0.281 | 0.000 |

Every one of the 22 reactions now lies in the plane of its arch.
The arrows depicting the reaction forces are all nicely aligned with the arches.

![Optimized net seen along the left arch](../assets/images/cablenet_arches_optimized_edge_left.png)

![Optimized net seen along the right arch](../assets/images/cablenet_arches_optimized_edge_right.png)

How much did the cable-net shape change relative to the starting configuration?
Very little.
The thin dashed lines portray the net we started from.

![Cable-net over arches, optimized, over the form-found net in dashed lines](../assets/images/cablenet_arches_optimized.png)

![Plan of the optimized net over the form-found net in dashed lines](../assets/images/cablenet_arches_optimized_plan.png)

No vertex moved more than half a meter on a net that is 20 meters long.
Note that this was an underconstrained optimization problem because we asked for 22 conditions and gave the optimizer 360 force densities to meet them with.
Therefore, the optimizer simply settles on a solution near its starting point.
With that much freedom to spare, there is room to stack more goals into the same loss, such as the target cable forces or cable lengths of the [cable-net prestress](cablenet.md) example.

## Next steps

- Curious how goals, losses, parameters and optimizers fit together?
  Read [constrained form-finding](../howto/constrained_form_finding.md).
- Looking for the full catalog of goals you can target?
  See the [goals guide](../howto/goals.md).
- Want the cables to reach a target force as well?
  The [cable-net prestress](cablenet.md) example shows how.
- The runnable script for this example lives in [`examples/cablenet/cablenet_arches.py`][script].
  It also opens the result in a 3D viewer, with the plane of each arch drawn in.

[script]: https://github.com/arpastrana/jax_fdm/blob/main/examples/cablenet/cablenet_arches.py

[^boulic]:
    Boulic and Schwartz, *Design strategies of hybrid bending-active systems based on graphic statics and a constrained force density method*, Journal of the International Association for Shell and Spatial Structures 59(4), 2018, [doi:10.20898/j.iass.2018.198.038](https://doi.org/10.20898/j.iass.2018.198.038).
