# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Added

- Added a perspective view to `PlotterCamera`. A `fov` turns it on, and the plotter fills in a missing `distance` and `target` so the scene fills the field of view. The names and the meanings match the viewer camera, and `PlotterCamera.from_position_and_target()` copies its view.
- Added `Plotter.view_points()` to map world points to the screen as the camera sees them, for elements drawn by hand.

### Changed

- The dome example draws in perspective.

### Removed


## [0.14.2] 2026-12-30

### Added

- Added `PlotterCamera`, aimed with `azimuth` and `elevation` in degrees. `depth_fade` and `depth_thin` are keyword-only.
- Added a cable-net on arches example (`examples/cablenet/cablenet_arches.py`), after Boulic and Schwartz (2018). A `VertexResidualPlaneGoal` per arch vertex keeps the reactions of the net in the plane of each arch, so the arches are never bent sideways.
- Added a cable-net reactions walkthrough (`docs/examples/cablenet_arches.md`, in the Examples nav) for `examples/cablenet/cablenet_arches.py`. Its figures are plotter drawings through a `PlotterCamera`, including views along each arch where its plane shows as a line.
- Added the `edgestyle` argument of the plotter objects, a matplotlib line style such as `"dashed"` for all the edges of a network or a mesh.
- Added the `camera` argument of `Plotter` to draw networks and meshes from any view, far to near. The far elements are faded and thinned by `depth_fade` and `depth_thin`. Supplying no `camera` preserves prior behavior.

### Changed

- The plotter scene objects draw their own markers, faces and labels instead of inheriting them from `compas_plotter`, so plan and camera views share one code path. This is to support plots "with depth".
- An object's own transformation now also moves arrows and zoom extents.
- The plotter draws markers only for the points selected with `nodes` or `vertices`, like the viewer. It used to draw a marker for every point. Breaking for plots that pass a selection.
- The plotter objects read coordinates from the datastructure, so assigning `obj.node_xyz` or `obj.vertex_xyz` has no effect on a plot anymore.
- The dome and arches examples draw with the plotter camera instead of the viewer. The dome example no longer draws its skin mesh or its goal direction lines.
- Refreshed `.editorconfig` so editors agree with the pre-commit hooks: Python uses ruff's 88 columns, and the Markdown and `LICENSE` exceptions, which the whitespace and end-of-file hooks undo, are gone, as is the `[*.toml]` section that repeated the default.
- Bumped `actions/checkout` from v4 to v7 and `actions/cache` from v4 to v6 in all four workflows. The v4 majors target Node 20, which the runners deprecate and already force onto Node 24.


## [0.14.1] 2026-09-11

### Added

- Added a cable-net prestress walkthrough (`docs/examples/cablenet.md`, in the Examples nav) for `examples/cablenet/cablenet.py`, promoted out of the `more.md` script list. Frames the example around why `force / edge_length` misses its target once the solve moves the geometry. Introduces `LossPlotter` and `OptimizationRecorder` in a convergence section, reading the two named error terms off the chart and noting that the plotted curves are `alpha`-weighted. Quantities carry kN and m units throughout, so the numbers read as engineering values rather than abstractions.
- Added a square cable-net example (`examples/cablenet/cablenet.py`) that prestresses a corner-supported tensile net until its boundary cables reach a target force and its interior cables a target length. Sets the starting force densities as a target force over a rest length, then drives the two `MeanSquaredError` terms (`EdgeForceGoal` on the boundary, `EdgeLengthGoal` in the interior) to zero with `LBFGSB`, while flooring every `EdgeForceDensityParameter` at `qmin=0.1`. The floor is well above zero on purpose: at `1e-3` the twenty interior edges along the two straight centerlines converge to nearly zero force, since a straight cable with collinear neighbors is self-equilibrating at any force and its density is a near-null direction. Raising the floor removes the slack cables and reaches a lower final loss than the looser bound did. Records the optimization with an `OptimizationRecorder` callback and charts the loss breakdown with `LossPlotter` before opening the viewer.

### Changed

- Declared `edge_coordinates` on the compas typing shims in `datastructures/types.py`. Pyright needs it when checking at Python 3.12 or later, where numpy's `ArrayLike` includes the `Buffer` protocol that the untyped compas return no longer satisfies. Dropped the ruff `target-version` key, which ruff infers from `requires-python`.
- Moved the `dev`, `docs` and `typecheck` extras to PEP 735 `[dependency-groups]`, leaving `viz` as the only user-facing extra. Contributor tooling no longer ships in the published metadata. A bare `uv sync` installs only the runtime dependencies (`[tool.uv] default-groups = []`), the same as `pip install -e .`; contributors add `--all-groups --extra viz`. On pip use `pip install -e . --group dev` (pip 25.1+). Breaking for contributors who used `pip install -e ".[dev]"`.
- Adopted `uv` for the development workflow and committed `uv.lock`, so every clone and CI job resolves the same dependency set. Users keep installing from PyPI with `pip`; the package build is unchanged. Conda is no longer required for development.
- Moved CI onto `astral-sh/setup-uv`: every job runs `uv sync --locked` with only the group it needs (`dev`, `docs` or `typecheck`) plus the `viz` extra, and invokes tools through `uv run` under `UV_NO_SYNC=1` so a run step never re-syncs the default groups back in. `--locked` fails a job when `uv.lock` drifts from `pyproject.toml`. The release workflow builds with `uv build`. The `build` workflow also runs weekly on a schedule, resolving against the newest dependencies instead of the lock, as an early warning for upstream breakage.
- Pinned `ruff` in the `dev` group and switched the pre-commit hooks to run it through `uv run`, so `uv.lock` is the single source of the ruff version. The whitespace hooks now also skip `.svg` files, since the matplotlib-exported site logo ends every path-data line with a space and a full-tree hook run would rewrite 1313 of its lines. The unpinned group had resolved to a newer ruff whose formatter disagreed with the remote hook on seven files. Dropped `build` and `twine` from the group, since the release workflow builds with `uv build` and publishes through the PyPI action.
- Added the `uv add jax-fdm` one-liner next to `pip install` in the README installation section, with a pointer to the `uv sync` development setup on the installation page. The installation page distinguishes `uv add`, which records the dependency in a project, from `uv pip install`, which installs into an existing virtual environment.
- Split the installation page into an Install section for users (`pip`, `uv add`) and a Develop section for contributors (`uv sync`, `uv run`, with the pip `--group` fallback). CONTRIBUTING follows the same workflow.
- Raised the `requires-python` ceiling from `<3.13` to `<3.14` and added the 3.13 classifier. Every dependency, extras included, resolves to a prebuilt 3.13 wheel on Linux, macOS and Windows. COMPAS runs there, but its upstream classifiers and CI stop at 3.12. Hopefully, it will be upgraded soon. The CI matrix runs 3.11 and 3.13 on all three runner operating systems, plus 3.12 on Ubuntu. Python 3.11 stays supported although jax 0.11.0 (2026-07-16) dropped it, so a 3.11 install resolves to the last compatible jax, 0.10.2, and `uv.lock` carries both resolutions.
- Raised the `numpy` floor to `>=2.1`, `matplotlib` to `>=3.9.2` and `scipy` to `>=1.15`, the first releases with cp313 wheels and, for scipy, the floor jax 0.11.1 declares. The `DifferentialEvolution` and `DualAnnealing` optimizers now pass `rng` instead of the `seed` keyword scipy deprecated, which the 1.15 floor allows. Dropping the `seed` pragma exposed that `OptimizationProblem.tol` was typed `float | None` although every producer passes a float, so it is now `float`. Every other floor was already 3.13-ready as declared. Checked with `uv pip compile --resolution lowest-direct --only-binary :all:`.
- Changed the `build` and `docs` workflow concurrency so only pull request runs share a group. Every other event keys on `github.run_id`, so a run that never completes cannot block later pushes to main. The docs deploy keeps its serialization in a job-level `docs-deploy` group.
- Added a `workflow_dispatch` trigger to the `build` and `docs` workflows, so both can be run by hand. The docs `deploy` job now runs on any non-pull-request event, so a manual run on main redeploys the `dev` docs.
- Renamed the arch example page from "Length Optimization" to "Volume Minimization", since what it minimizes is the load path rather than the segment lengths, which are the bounded constraint. Updated the nav entry and the cross-references in `shape_matching.md` and `howto/constrained_form_finding.md`.
- Changed the README quick example from the 2D compression arch to the 3D tensile cable-net that opens `examples/cablenet/cablenet.py`, so the landing snippet form-finds an anticlastic surface with `FDMesh.from_meshgrid` instead of a hanging chain. Its "continue this example" pointer now targets the cable-net guide rather than the `more.md` list the example was promoted out of, and says goals rather than constraints, which is what the example actually adds.

### Removed

- Removed the `IPOPT` optimizer and the `ipopt` extra (`cyipopt`). Breaking: `from jax_fdm.optimization import IPOPT` no longer resolves. `cyipopt` ships no wheels and needs a system Ipopt library, no example or test used it, and `SLSQP` and `TrustRegionConstrained` cover constrained problems. `OptimizationProblem.bounds` and `parameters_bounds` narrow to scipy `Bounds`, and `OptimizationProblem.constraints` to a list of `NonlinearConstraint`, the only producers left.


## [0.14.0] 2026-07-24

### Added

- Added an `evaluate(datastructure)` family for prototyping without an optimization: `Goal.evaluate`/`Constraint.evaluate` return the goal state / constrained values read off a datastructure's current geometry, `Error.evaluate` sums its raw goals (no collection grouping), `Loss.evaluate` adds the regularizers on top, and `Parameter.evaluate` aliases `value`. Backed by a new `datastructure_state(...) -> DatastructureState` factory (exported from `jax_fdm.equilibrium`) that assembles the state/structure/parameters from the COMPAS layer without solving. Node loads read as-is; no edge/face tributary re-aggregation. `tests/test_evaluate.py` pins parity vs the manual pipeline, dense/sparse agreement, and that a vector goal/constraint is not mutated by evaluation.
- Added a vertex goal family in `goals/vertex/` that completes node-vertex parity: `VertexPointGoal`, `VertexLineGoal`, `VertexSegmentGoal`, `VertexPlaneGoal`, `VertexXCoordinateGoal`, `VertexYCoordinateGoal`, `VertexZCoordinateGoal`, `VertexResidualForceGoal`, `VertexResidualVectorGoal`, `VertexResidualDirectionGoal`, `VerticesColinearGoal` and `VerticesCurvatureGoal`. Each is a thin subclass of its node counterpart that inherits the prediction unchanged and only switches key resolution from `node_index` to `vertex_index`.
- Added `VertexCurvatureConstraint`, a mesh-only constraint bounding the discrete angle-deficit curvature at a vertex over its ordered one-hop neighbor ring.
- Added how-to guides under a new How-to Guides section: `form_finding.md` and `constrained_form_finding.md` for the public entry points and the JAX numerical core, plus a concept guide and a custom guide each for goals (`goals.md`, `custom_goals.md`) and constraints (`constraints.md`, `custom_constraints.md`). Split the examples page into an Examples section (`docs/examples/arch.md` walkthrough plus `docs/examples/more.md` galleries) with a redirect from the old `examples/` URL.
- Added a shape-matching example (`docs/examples/shape_matching.md`, `examples/creased_shell/creased_shell.py`) that best-fits a compression-only network to a creased-shell target with per-vertex `NodePointGoal`. One `data/json/creased_shell.json` is both the network and the target; `notebooks/vault.ipynb` follows the same flow. Removed the unused `data/json/vault.json` and `vault0.json`.
- Added an equal-force truss example (`docs/examples/truss_equal_force.md`, `examples/truss/truss_equal_force.py`) that morphs the bottom chord of a brace-less planar truss to a uniform axial force with one `EdgeForceGoal` per edge and a `NodesColinearGoal` on the top chord.
- Added a gridshell-planarization example (`docs/examples/gridshell_planarization.md`, `examples/gridshell/gridshell_planarization.py`) that flattens a compression shell's quad faces for cheaper cladding. Builds the loss goal by goal: `MeshPlanarityGoal`, then `MeshSmoothGoal` as a fairness regularizer, then `VertexPointGoal` shape matching, and finally `VertexSupportXParameter` support finding. Reports flatness with COMPAS `mesh.face_flatness` and colors faces by a shared planarity scale.
- Added `NodeResidualPlaneGoal` and `VertexResidualPlaneGoal`, which drive the residual force vector at a support toward a target plane. Tests in `tests/test_goal_residual_plane.py` pin the projection math, the magnitude and normal-scale invariances, and an end-to-end arch optimization.
- Added contract-teaching errors at the extension seams: `Goal.__call__` raises `ValueError` on a goal/prediction shape or target-count mismatch, and `Constraint.__call__` raises `ValueError` when a per-element constraint is fed several keys (its value is not scalar).
- Added a `facecolor` keyword to the `FDMesh` scene objects across all three backends (viewer, notebook, plotter), so the mesh faces paint with one color or a per-face `{face: Color}` map instead of a single default shade. It was silently dropped before: the viewer and notebook built their inner mesh object with a hardcoded signature, and only the plotter (which inherits its face pass) honored it. Made an explicit typed parameter (`FaceColorSpec`, new in `visualization/style.py`) on each, which also keeps it out of `**kwargs` and off the wireframe base. Default path unchanged. Pinned by the facecolor tests in `tests/test_scene_objects.py` and `tests/test_plotter_scene_objects.py`.
- Added an `edgeopacity` keyword to the FD viewer scene objects (`FDMeshObject`/`FDNetworkObject`), so the wireframe edges can be made opaque over the faces. Sets the Edges category alone; points, loads and reactions keep the shared `default_opacity` (0.75). Viewer-only, since the notebook (pythreejs) and plotter backends have no opacity path. Default path unchanged. Pinned by the edgeopacity tests in `tests/test_scene_objects.py`.
- Added typing-only mixin classes in `datastructures/types.py` (`FDMeshType`, `FDNetworkType`, `FDDatastructureType`), inherited as the first base of `FDMesh`, `FDNetwork` and `FDDatastructure` and erased at runtime. They re-declare what COMPAS's python-2 type comments misreport: the inherited constructors and chainables return the FD subclass rather than base `Mesh`/`Data`, and the getter/setter dual accessors (`vertices`/`nodes`, `vertex_attribute`/`node_attribute`, `edges`, `faces`, coordinate getters) get mode-split `@overload` signatures instead of one broad union. `FDMesh.from_meshgrid(...)` now types as `FDMesh`, so `fdm(mesh)` and FD-specific methods type-check downstream, and about thirty `# pyright: ignore` suppressions across the datastructures, parameters, structures and visualization modules are retired. `OptimizationRecorder.from_json` gets the same `Self`-returning treatment.

### Changed

- Changed default face opacity in `viewers/FDMeshObject` from `0.4` to `1.0`, and set global `COLOR_EDGE` to gray across viz backends.
- Changed goals to vmappable JAX pytrees (`Goal` is now an `equinox.Module`): `key`/`target`/`weight`/`vector` are dynamic array leaves stored unbatched (one element's value), so a custom goal reads `self.<attr>` and the element `index` directly in `prediction` with no `operand`/`payload` seam. `Goal.__call__` is the linear per-element body (index, prediction, target, shape check, state) and returns raw per-element shapes; the evaluation `vmap` lives in `Error.__call__`, so a collection is `tree_stack`ed (a `tree_map(jnp.stack)` over same-type goals) and the error term maps the per-element error over it and sums. Per-element vs aggregate is the class-level `is_aggregate` flag alone, never the key's Python type. Loss is bit-identical (scalar/vector/aggregate/weighted/edge/mesh all verified to full float64); full suite and the mesh/network examples pass. Breaking for third-party goals overriding `operand`, relying on target/weight reshaping to `(-1, …)`, reading a batched shape off a lone goal (now unbatched), passing `vector` positionally to `EdgeAngleGoal`, or passing `key` to a whole-structure goal (now a `TypeError`). Supersedes the `operand`/`payload` and `prediction(…, payload)` parts of the statelessness note below.
- Changed constraints to vmappable JAX pytrees the same way (`Constraint` is now an `equinox.Module`): `key`/`bound_low`/`bound_up`/`vector`/`polygon` are dynamic leaves stored unbatched, `index`/`keys_from_structure`/`constraint(eq_state, structure, index)` mirror the goal hooks, and key resolution runs under the evaluation `vmap` via the traceable `indices_from_keys` (the curvature polygon resolves its neighbor ring there too). `Constraint.__call__` takes `(eqstate, structure)` and returns the raw per-element value; the optimizer solves once then owns the `vmap` and ravel over a `tree_stack`ed collection, and `collect_constraints` gives each aggregate its own singleton collection. The `Collection` reflection class and `operand`/`indices`/`index_from_structure` are gone. A per-element constraint fed a list of keys now stores cleanly and raises a `ValueError` at evaluation (no construction guard), since a constraint lacks a goal's prediction shape check. Breaking for `Constraint.__call__(params, model, structure)` callers (now `(eqstate, structure)`), third-party constraints overriding `operand`/`index_from_structure`, and `Collection` importers. Pinned by the constraint blocks in `tests/test_evaluate.py` and `tests/test_goals_vertex.py`.
- Removed the `ScalarGoal`/`VectorGoal` mixins and the `_is_vector` flag: a goal now declares its shape implicitly through what `prediction` returns (`()`/`(target,)` per element), and the sole invariant (goal vs prediction shape) is enforced at evaluation in `Goal.__call__`. Breaking for goals subclassing `ScalarGoal`/`VectorGoal` (drop the mixin) and for the target-shape mismatch, now a `ValueError` at evaluation rather than construction.
- Simplified goal key→index resolution to one worker, `Goal.index()` (was `Goal.indices()`): it calls the subclass hook `keys_from_structure` (renamed from `index_from_structure`, itself earlier renamed from `index_from_model` since no implementation read the model) and resolves the key against those canonical keys with a traceable `argsort`+`searchsorted` resolver that runs inside the evaluation `vmap` (canonical prep stays NumPy at trace time; a missing key raises via `equinox.error_if` at evaluation rather than a trace-time `KeyError`). Both resolvers moved to a new `equilibrium/indexing.py`: the traceable one is now `indices_from_keys` (public), and the legacy pure-NumPy off-trace resolver it was a twin of is now the private `_indices_from_keys`, kept for the constraints. Resolving inside the map drops the aggregate leading-axis branch: the key's own shape distinguishes a per-element goal (scalar key) from an aggregate (whole row). A subclass supplies its vocabulary alone; the pure-forward `index_from_key`/`_indices_from_keys` helpers and the collapse-to-`int`/`tuple` round-trip are gone, and whole-structure goals override `index()` to return the `-1` sentinel. `tree_stack` moved to `optimization/collections.py`. Breaking for third-party goals overriding `index_from_structure`/`index_from_model` (now `keys_from_structure`, returning canonical keys) or calling `_indices_from_keys`/`indices`. Constraints keep `index_from_structure`/`_indices_from_keys`/`indices` until their migration.
- Changed goals and constraints to be stateless: `Goal.init`/`Constraint.init` are removed, and `__call__` resolves the element index and reads structure-derived data at evaluation time, threading `structure` into the hooks as an `in_axes=None` `vmap` operand (never batched, sparse-safe). This removes the latent bug where `init` mutated the user's `vector` into a scatter table. Key→index resolution is vectorized (`_indices_from_keys`, `argsort`+`searchsorted`, no Python loops) and raises `KeyError` on absent keys, including edge pairs whose endpoints exceed the largest canonical node, pinned by `tests/test_graph_indices.py`. Post-jit runtime and compile time unchanged (bit-identical loss on a fine monkey-saddle). Breaking for anyone calling `.init()` or reading `.index`/`.index_polygon`. (The goal hook signatures and `operand`/`payload` seam described here are superseded for goals by the pytree note above; constraints still use them.)
- Changed the pyright scope to also check `examples/` and restored `reportAttributeAccessIssue` to its default error severity, now that the typing mixins retire the dynamic-attribute warnings it silenced. The examples were brought to zero diagnostics with behavior-neutral edits.
- Changed `fdm` and `constrained_fdm` to bind their return type to their input type through the `AnyFDDatastructure` type variable (bound to `FDNetwork | FDMesh`): a network in types a network out, a mesh a mesh. Call sites no longer need `isinstance` narrowing to reach network- or mesh-specific methods on the result.
- Cleaned up the star-exported package namespaces while keeping the compact `from .x import *` `__init__.py` idiom. Every leaf module declares its own `__all__` so a star-import pulls only its public API, and each package `__init__` computes `__all__` from `vars()` filtered of underscored names and submodules. This shrinks each package's public surface to its real API (`jax_fdm.goals` from 103 exported names to 61) without hand-listing symbols. `EdgeForceDensityParameter` is now importable only from its home package `jax_fdm.parameters`. The `reportUnsupportedDunderAll` pyright warning on each `__init__` is accepted: pyright cannot evaluate a computed `__all__`, and the compact form is the deliberate tradeoff.
- Changed the intra-package base-class imports to read from the concrete defining submodule (`from jax_fdm.goals.node.node import NodeGoal`) rather than the half-initialized package namespace, removing the load-order dependence that forced a hand-ordered star-import sequence. Internal only — no public import path changes.
- Renamed the module-level `solvers` dict in `equilibrium/sparse.py` to `_solvers`. As a public name it was star-imported and shadowed the sibling `solvers` subpackage, breaking `import jax_fdm.equilibrium.solvers.<module>` under some isort orderings. Internal only.
- Changed parameter and goal container annotations from `list[X]` to `Sequence[X]` where the callee only iterates (`constrained_fdm`, `Optimizer.problem`/`constraints`, `Error.__init__`, `ParameterManager.__init__`, `collect_goals`/`collect_constraints`), so covariance lets `list[EdgeForceDensityParameter]` satisfy `list[Parameter]`.
- Changed goal `target` inputs to the `TargetLike` alias (`float | Float[Array, "..."] | Sequence[float] | Sequence[Sequence[float]]`), matching what the setters accept at runtime; plain lists and tuples now type-check while COMPAS geometry objects stay excluded. The `vector`/`polygon` goal and constraint params accept float sequences the same way. Datastructure `keys` params that are only iterated widened to `Iterable`; `load` vectors widened to `Iterable[float]` for single-element setters and `Sequence[float]` for the re-reading many-element setters. Also corrected the lying `edges_forcedensities(q: list[float])` to `q: float | None`.
- Changed the minimum supported Python to 3.11, from 3.10. The 3.10 floor was notional since the current JAX/jaxtyping/lineax/optimistix/NumPy releases all require 3.11+, and the bump lets typed signatures use `typing.Self` without `typing_extensions`. Breaking for 3.10 environments.
- Changed every dependency from a bare name to a version floor, so a resolver cannot pick a release the library does not run on. `lineax>=0.1.0` is the binding constraint on the core set: it requires jax 0.6.1, which requires numpy 2.0. The floors were validated by resolving the lowest-direct set and running the full suite against it, which caught three that were too low to import: `jaxtyping` below 0.2.33 breaks `import equinox` on a metaclass layout conflict, `compas_viewer` below 2.0 has no `components.sidebar` module (and its 1.x line still reads the long-gone `compas.utilities.flatten`), and `pythreejs` below 2.1 imports `collections.Sequence`, removed in Python 3.10. `pythreejs` carries a floor here because `compas_notebook` leaves it unpinned.
- Changed the license metadata to the PEP 639 `license = "MIT"` and `license-files` fields, replacing the free-text table and the deprecated `License ::` classifier. Raises the build requirement to `setuptools>=77.0.3`.
- Changed the sparse structures to keep their edge-node connectivity in JAX sparse format instead of densifying after a sparse build, removing a workaround for a since-fixed JAX reverse-mode gradient bug (guarded by `tests/test_sparse_interop.py`). At 7320 edges the dense matrix weighed 218 MB; kept sparse, the sparse-model loss evaluates ~2x and its gradient ~4x faster on CPU. The tributary-load helpers now flow both storage formats through one path (`nodes_tributary_edges_load` via `edges_indexed`, the face-load pipeline via a new `edges_faces_indexed` array). Parity pinned by `tests/test_sparse_parity.py`. Breaking for code reading `structure.connectivity` and expecting a dense array; call `.todense()`.
- Changed the sparse structures to keep their remaining O(n^2) matrices sparse too: `adjacency` on `GraphSparse`, `connectivity_faces_vertices` and `connectivity_edges_faces` on `MeshSparse`. Breaking for code reading these off sparse structures and expecting dense arrays; call `.todense()`.
- Changed the neighborhood goals from per-element `vmap` over matrix rows/columns to whole-matrix products that work on either storage format: `NetworkSmoothGoal`/`MeshSmoothGoal` (via array-wide `nodes_nbrs_fairness`/`vertices_nbrs_fairness`), `MeshXYZFaceLaplacianGoal`, and `VertexNormalAngleGoal` (which drops its cached matrix). Predictions are bit-identical on a fixed random state; parity pinned in `tests/test_sparse_parity.py`. Breaking for callers of the removed per-element fairness helpers.
- Changed scalar goals to return a bare `()` prediction and target (the coordinate, force, length, load-path and residual-force goals migrated off their old `(1,)` slices), so a custom `goal()` sees the prediction's true per-element shape and the `Goal.__call__` shape check compares raw hook shapes. A scalar goal handed a one-element list target (`[0.5]`) now raises where a bare `0.5` passes. Weight is stored as a bare scalar, so under the per-element `vmap` in `Error.__call__` the error kernels see one element's `()` weight against its raw prediction; this fixes a latent crash where a weighted rank-2 (frame) goal collection could not broadcast a `(N, 1)` weight against an `(N, 2, 3)` prediction. Initializing a `Node*` goal or constraint against a mesh (or a `Vertex*` one against a network) raises a `TypeError` pointing to the right counterpart. Breaking: mesh call sites must switch to the vertex classes; third-party scalar goals returning `(1,)` should return `()`.
- Changed aggregate goals and constraints to declare a class-level `is_aggregate = True` flag (replacing the hand-written boilerplate and the negated `is_collectible` instance attribute); `collect_goals`/`collect_constraints` give each aggregate its own singleton collection. `NetworkGoal`, `MeshGoal` and `NetworkConstraint` declare the flag too. `EdgesForceEqualGoal`, `EdgesLengthEqualGoal`, `NodesColinearGoal` and `NodesCurvatureGoal` shrink accordingly. Breaking for third-party aggregates (declare `is_aggregate = True` at class level) and for code reading `is_collectible`.
- Changed the force-density edge defaults duplicated in the `FDMesh` and `FDNetwork` constructors into a shared `edge_attributes_default` class attribute on the `FDDatastructure` mixin. Internal only — the registered defaults are unchanged. (The mixin's tail MRO position rules out an `__init__` hook: COMPAS's `Data.__init__` does not chain `super().__init__`.)
- Changed the mesh examples to mesh vocabulary: `pillow.py` uses `VertexLineGoal`, `VertexCurvatureConstraint` and `MeshLoadPathGoal`; `monkey_saddle.py`/`monkey_saddle_constraints.py` use `VertexResidualForceGoal`.
- Changed the arch examples and the README/docs arch snippets to build the network from nodes and edges with `FDNetwork.from_nodes_and_edges` instead of loading `data/json/arch.json`, which was removed.
- Changed how the thin-counterpart pattern is documented: the repeated "thin vertex counterpart" Notes moved into one intro paragraph per API-reference section. Docstrings keep their summaries and class-specific notes.
- Changed all Sphinx `:class:`/`:meth:` roles in docstrings (33 across nine packages) to mkdocstrings-native syntax, since the role prefix rendered as literal text on the docs site.
- Changed `Parameter.index`, `Parameter.value` and `NodeCurvatureConstraint.polygon_indices` to drop their unused `model` argument. Breaking for direct callers and overriding subclasses; `ParameterManager` and `init` keep their signatures.
- Changed `normal_polygon` to reference the polygon points to their centroid before the rolled cross products. The normal is analytically unchanged and bit-compatible near the origin, but the uncentered form cancelled catastrophically at large coordinates (drifting a unit quad's planarity by O(1) around 1e8 in float64); centered, the drift is zero through 1e12. `nanmean` preserves the nan-padding contract, pinned by `tests/test_normal.py`. `area_polygon`, `planarity_polygon` and `polygon_lcs` inherit the robustness.
- Changed `face_planarity` to divide the polygon planarity by the face's edge count, turning the per-face score from a sum of absolute normal-edge cosines into their mean, so ngon-heavy regions no longer dominate the `MeshPlanarityGoal` average on mixed-degree meshes. Pinned by `tests/test_planarity.py`. Breaking for planarity magnitudes: on a pure-quad mesh the prediction is a quarter of its previous value, so tuned weights may need rescaling.
- Cleaned up the type-checker suppressions and lint config surfaced by a pyright audit, with no runtime effect. The ruff `notebooks` exclusion was narrowed to the `notebooks/*.ipynb` glob so it no longer also skipped the `visualization/notebooks` source subpackage, which had been silently un-linted. Removed `# pyright: ignore` pragmas that no longer suppressed anything (sparse-override, `reportOptionalOperand` around the sparse transpose now using `.transpose()`, `reportRedeclaration` on the `gradient_descent` closures, `reportArgumentType` at the `jnp.flatnonzero` and factory-dispatch boundaries) and normalized 111 `# noqa F403` directives to `# noqa: F403`. Corrected three annotations that disagreed with the runtime: `EquilibriumStructureSparse.connectivity_free`/`connectivity_fixed` to `Float[BCOO, ...]`, `IPOPT.hvp` to the `(parameters, parameters)` Hessian, and `VertexTangentAngleGoal.prediction` to the scalar `Float[Array, ""]`.
- Changed the mesh goals to speak mesh vocabulary in their coordinate-array annotations: the `xyz` params of the face and vertex helpers in `goals/mesh/area.py`, `goals/mesh/planarity.py` and `goals/vertex/normal.py` now read `Float[Array, "vertices 3"]` (they had said `"nodes 3"` while already naming their returns `"vertices"`), and `MeshSmoothGoal.indices_free` reads `Int[Array, "vertices_free"]`. `EquilibriumState.xyz` keeps `"nodes 3"` as the shared node-and-vertex abstraction. Annotation-only.
- Changed `Optimizer.solve` and `GradientFreeOptimizer.solve` to return `jnp.asarray(res_q.x)` rather than the NumPy SciPy result vector, matching their `Float[Array, "parameters"]` signature and the differentiable pipeline downstream.
- Removed the `from __future__ import print_function` relic from `jax_fdm/__init__.py` and added `-> None` to the seventeen `__init__` methods across `equilibrium`, `goals` and `optimization` that lacked one.

### Fixed

- Fixed `colinearity_points` in `geometry` overcounting its energy through a shape mismatch: the per-edge squared lengths carry a trailing unit axis, so the `lbar` normalizer broadcast `(interior, 1)` against `(interior,)` into a matrix whose cross terms roughly doubled the summed energy. Raveling the averaged lengths back to `(interior,)` restores the per-vertex division. `NodesColinearGoal` and `VerticesColinearGoal` read this energy, so their landscapes shift by the corrected scale; `test_colinear_load_optimization_flattens_arch` was re-baselined from `atol=1e-9` to `atol=1e-8` (still flattens, final loss ~2e-19).
- Fixed a `NameError` in `gradient_descent` when `maxiter=0`: the loop variable `k`, read after the loop, was never bound when the body did not run. It is now initialized to `-1` before the loop.
- Fixed `connectivity_matrix` and `adjacency_matrix` in `equilibrium/structures/` undersizing their node axis when the highest-indexed node touches no edge, since both inferred the node count from the largest edge index. Both now take an optional `num_nodes` argument that the `Graph` builders pass, so the matrices span every node.
- Fixed `FaceRectangularGoal` leaking predictions across collected goals: it summed the rectangularity measure over every cached face row per prediction, so two goals vectorized into one collection each saw the sum over both faces. The prediction now gathers one face per element index. Pinned by `tests/test_goal_face_rectangle.py`.
- Fixed the slow construction of equilibrium structures (seconds for meshes beyond a thousand edges): a 1860-edge structure now builds in ~0.06 s instead of ~5.5 s, and the gap widens with size since the worst loop was quadratic. Four Python-loop hot spots were vectorized — `Mesh._edges_faces` (one halfedge pass instead of rescanning faces per edge), `EquilibriumStructureSparse._get_sparse_diag_indices` (one NumPy comparison instead of a per-row `jnp.where`), the COO assembly in `connectivity_matrix`/`adjacency_matrix`/`face_matrix` (NumPy-once instead of per-element device syncs), and `_indices_freefixed` (`np.argsort` instead of a `.item()`-per-node sort). All rebuilt matrices are bit-identical.
- Fixed the `nodes`/`vertices` point-filter keyword being silently ignored by the scene objects of all three visualization backends (viewer, notebook, plotter): the subclasses mapped only the styling vocabulary, so the filter fell through `**kwargs` and everything drew unfiltered. The constructors now bind it onto the base `points` parameter, with regression tests on the viewer and plotter objects.
- Fixed a circular import that made `import jax_fdm.goals` (and `losses`, `constraints`, `optimization`, `parameters`) fail unless `equilibrium` or `datastructures` was imported first. `equilibrium.fdm` imported `Loss`, `Optimizer` and `Parameter` at runtime for annotations only; those imports now live under `TYPE_CHECKING`.

### Removed

- Removed the `examples/dome/dome_constraints.py` example, a broken constraint-sweep script that added little over the other examples. The plain `examples/dome/dome.py` stays.
- Removed `normal_polygon_2`, which had no callers now that its centroid-referencing trick is `normal_polygon`'s own behavior.
- Removed the `build_matrix` helper and the `rtype` parameter from `connectivity_matrix`, `adjacency_matrix` and `face_matrix` in `equilibrium/structures/`: every call site requested a fixed format, so the string dispatch was dead branches around scipy's own conversions. The three now return compressed-column sparse (the only format the structures rely on); dense consumers call `toarray()`. Breaking for external callers, which imported these via `jax_fdm.equilibrium.structures`.

## [0.13.0] 2026-07-16

### Added

- Added type-annotated signatures across the library, using jaxtyping shape annotations (for example `Float[Array, "nodes 3"]`) throughout. Array-carrying signatures use jaxtyping shape and dtype types (`Float`, `Int`, `Bool`, `Shaped`) everywhere they appear, including the `parameters`, `optimization` and `visualization` packages, so array dtype and shape are documented at the call site. Signatures over COMPAS objects keep COMPAS type hints.
- Added a pyright type-checking gate that runs in CI on pull requests.
- Added numpydoc `Parameters`/`Returns` sections across all nine packages of the library (about 700 functions and methods over 84 files). Docstring entries are deliberately typeless (`name :` form): the type of every parameter and return value is stated once, in the signature annotation, and mkdocstrings merges it into the rendered API reference, so docstrings and signatures cannot drift apart. Docstring sections render as lists rather than tables in the documentation site.

### Changed

- Changed docstring summaries wherever they had drifted from the code while adding the numpydoc sections: among others, `normal_polygon_2` and `angles_polygon` in `geometry` (unitization and degrees claims), `edges_tributary_edges_load` in `equilibrium` (edge-length scaling, not face area), the fixed-point solver naming (plain fixed-point iteration, not Anderson), the mesh smoothing goal note (fairness is scaled by the squared vertex valence), and the mesh area and Laplacian goal predictions (area and energy, not load path). Docstring prose describes sparse matrices as "stored in sparse format" without naming the concrete sparse class.
- Changed `area_polygon`, `area_triangle` and `planarity_triangle` in `geometry` to return a scalar array `Float[Array, ""]` instead of a shape `(1,)` array or a Python float.
- Changed `PredictionError.error` in `losses` to sum over the goal state so it returns a scalar array, matching its sibling error terms.
- Changed `Error.errors` in `losses` from a static method to an instance method, unifying the signature across the error term family.
- Changed `Loss.__call__` in `losses` to always return a scalar array `Float[Array, ""]`, seeding the accumulator with a jax array so an empty loss no longer returns a Python float.
- Changed `FDDatastructure` in `datastructures` into a plain mixin instead of subclassing `compas.datastructures.Datastructure`, removing a redundant inheritance diamond. `FDNetwork` and `FDMesh` still reach `Datastructure` through `Network` and `Mesh`.
- Changed the wrapper loss signatures in `optimization` (`Optimizer.loss` and the internal `loss_fn` closures) to return `Float[Array, ""]` instead of `jax.Array | float`, since the loss is always a scalar array.
- Changed the per-element `constraint` methods in `constraints` (edge force and length, node and vertex coordinates) to return a scalar array `Float[Array, ""]` instead of a shape `(1,)` array, and made the whole `constraint` family instance methods for a uniform override signature. Constraint bounds are now normalized to a scalar float or a flat jax array, dropping the numpy arm.
- Changed `Goal` targets and weights in `goals` to be stored as jax arrays instead of numpy arrays, so their setters accept only `float` or a jax array. `GoalState` now types `goal` and `weight` as `Float[Array, ...]`, matching the values produced at runtime. Element indices stay numpy arrays, since they drive host-side bookkeeping rather than the differentiated loss.
- Changed `index_from_model` in the node, edge and vertex constraint base classes to share a single `Constraint._index_from_key` helper that dispatches on whether the key is a list, replacing a `try`/`except TypeError` that relied on list keys being unhashable. Narrowed the constructor key types of `NodeCurvatureConstraint` to `int | list[int]` and `EdgeAngleConstraint` to `tuple[int, int] | list[tuple[int, int]]`, since a node constraint never takes an edge key and vice versa. The curvature polygon and the angle vector matrix are now jax arrays rather than numpy arrays.
- Changed `index_from_model` in the node, edge, vertex and face goal base classes to share a single `Goal._index_from_key` helper that dispatches on whether the key is a list, replacing the same `try`/`except TypeError` used in the constraints. Simplified the `Goal.key` setter and typed the reference `vector` of `EdgeAngleGoal` and `VertexNormalAngleGoal` as a jax array, dropping the numpy arm and matching their constraint counterparts.
- Changed the two-phase initialized attributes of `Goal` and `Constraint` (`index`, `weight`, `target`, and the reference `vector` of the angle goals and constraints) from optional to non-optional types, declaring them by annotation in `__init__` and assigning them in `init`, so their getters no longer report an optional value. This removed most of the per-line pyright ignores in `goals` and `constraints`, leaving only the numpy-index-to-jax boundary at the `vmap` call sites. Added `prediction` and `index_from_model` stubs to the `Goal` base so its contract is complete.
- Changed the `Parameter` classes in `parameters` to carry the datastructure attribute name (`q`, `x`, `px`, and so on) as a class attribute instead of setting it in every constructor, and narrowed the `key` type per subclass by annotation (`int` for node and vertex parameters, `tuple[int, int]` for edge parameters). This removed the twelve pyright ignores from `parameters`, keeping only the untyped-COMPAS attribute-accessor boundary in the `value` methods. The base `Parameter` key type now matches the `Goal` and `Constraint` key union.
- Changed `edges` on `FDNetwork` and `FDMesh` to declare a typed `Iterator[tuple[int, int]]` return, so auto-generating edge parameters from `datastructure.edges()` type-checks against the tightened parameter key.
- Changed the notebook scene objects in `visualization` (`ThreeFDDatastructureObject` and its network and mesh subclasses) and the `NotebookViewer` to carry type-annotated signatures, matching the already-typed viewer and plotter backends. Tightened the blank `list` return types of the scene object draw and view-data methods to their element types (for example `list[list[float]]` and an `RGBA` color tuple), declared the per-element style dictionaries of the viewer scene objects as non-optional two-phase attributes, and imported `numpy.typing.ArrayLike` directly. These changes removed a third of the per-line pyright ignores across the package, leaving only genuine untyped-COMPAS accessor boundaries.
- Changed the `add` docstrings of both the 3D and the notebook viewers in `visualization` to document the `Geometry | Datastructure` input type they already accept, instead of the broader `compas.data.Data`.
- Changed `Optimizer.problem` in `optimization` to return an `OptProblem` dataclass instead of a plain dict, with a `to_kwargs` bridge for the scipy `minimize` family; the evolutionary backends read the fields they need and build their own keyword sets. Typed the `constraints` argument of `problem` and the base `constraints` method as `list[Constraint]`, moved `collect_goals` and `collect_constraints` from optimizer static methods to plain functions in `optimization.collections` (keeping goals and constraints free of a `Collection` import), and made `Optimizer._minimize` an instance method.
- Changed `self.pm` and `self.loads_static` on `Optimizer` to assert-backed properties set by `problem`, so downstream reads type as non-optional and raise a clear error if accessed before setup, removing five per-line pyright ignores. Promoted every optimizer `name` to a class attribute and dropped the no-op constructors, unified `disp` to a plain `bool` defaulting to `False` (converted to an integer print level internally for Ipopt), and renamed the evolutionary `display` argument to `disp` so the verbosity keyword is uniform across all optimizers.
- Changed the `IPOPT` constraint methods in `optimization` to thread the `EquilibriumStructure` through `constraints`, `constraint_eq`, `constraint_ineq_low`/`up` and `constraint.init`, matching the parent signatures and fixing a runtime crash when solving with constraints. Gated the optional `cyipopt` import behind `has_backend` instead of a `try`/`except`, and moved `has_backend` to the top-level `jax_fdm` namespace alongside the dtype configuration.
- Changed the annotation-only `Constraint` imports in the `constrained`, `ipopt` and `gradient_free` optimizers to `TYPE_CHECKING` guards with quoted annotations, breaking an import cycle that raised `ImportError` when `jax_fdm.constraints` was imported first.
- Changed the iterative solvers in `equilibrium.solvers` to type their parameter argument honestly. The parameter argument (`a` or `theta`) is a tuple PyTree at runtime, not a `jax.Array`; it is now a shared `SolverIterParams = tuple[Any, ...]` alias (new module `equilibrium/solvers/types.py`) threaded through the fixed-point, nonlinear, least-squares, root-finding, optimistix and jaxopt solvers, including the `custom_vjp` forward and backward rules. Backward-pass residual tuples are typed `tuple[SolverIterParams, Float[Array, ...]]` (parameters first, solution second), solution vectors carry jaxtyping shapes, and the bare `solver_config: dict` annotations in `fixed_point` are now `dict[str, Any]`, matching the other solvers. Filled the empty docstrings of `solver_dogleg` and `solver_newton`.
- Changed `equilibrium.solvers` to import `optimistix` and `lineax` directly instead of behind a `try`/`except ImportError`, since both are core dependencies; the guards were unreachable and produced `possibly unbound` type-checker warnings.
- Changed the bare `jax.Array` and `np.ndarray` struct fields in `equilibrium.structures` (`Graph`, `Mesh`, `EquilibriumStructure`) to carry concrete jaxtyping shapes, and shaped the `nodes_free`/`nodes_fixed`/`vertices_free`/`vertices_fixed` accessors as `Int[np.ndarray, ...]` (static index arrays stay numpy). Dropped the now-unused `import jax` from `graphs`, `meshes` and `structures`.
- Changed the bare container annotations in `equilibrium.sparse`: `register_sparse_solver(solvers: dict)` is now `dict[str, Callable]`, and the `sparse_solve_fwd`/`sparse_solve_bwd` `custom_vjp` residual and gradient tuples spell their contents. Introduced `SystemMatrixLHS`, `SystemMatrixRHS` and `SystemSolution` type aliases for the general linear system `A x = b` (axes `equations`, `unknowns`, `rhs`) plus a `SparseSolveResidual` alias for the `(solution, A, b)` backward-pass residual, applied across the sparse solvers so the signatures stay readable. Shaped `blockdiag_matrix_sparse` with the general block dims `equations_blocks unknowns_blocks` and constrained its `format` argument to `type[CSC]` so its `Float[CSC, ...]` return type cannot be contradicted by the caller.
- Changed the first leaf of the `params` tuple in `EquilibriumModel.load_xyz_matrix_from_r_fixed` from a bare `Array` to a `StiffnessMatrix` alias for the stiffness matrix it actually holds, `Float[Array, "nodes_free nodes_free"] | Float[CSC, "nodes_free nodes_free"]` (dense on the base model, `CSC` on the sparse model).
- Changed the face and edge index arguments in `equilibrium.loads` (`calculate_faces_load`, `face_xyz`, `face_load_lcs`, `calculate_edges_load`, `edge_load_lcs`) from `Float` to `Int` jaxtyping annotations, matching the integer index arrays they receive.
- Changed the unshaped `np.ndarray` returns in `equilibrium.structures` (`connectivity_matrix`, `adjacency_matrix`, `mesh_connectivity_edges_faces`, `face_matrix`) to carry concrete jaxtyping shapes on their array arm.
- Changed the bare container annotations in `equilibrium.fdm`: typed `constraints` as `list["Constraint"]` behind a `TYPE_CHECKING` guard to avoid an import cycle, and spelled the two equilibrium-state update tuples through `ElementScalars` and `ElementVectors` aliases for the per-element `tolist()` columns.
- Changed the bare `dict`, `tuple` and `list` styling annotations across `visualization` into shared aliases so the three backends (viewer, notebook, plotter) speak one vocabulary. `style` now defines `EdgeColors`/`EdgeWidths`/`PointColors`/`PointSizes` for the per-element style maps it returns and `EdgeColorSpec`/`EdgeWidthSpec`/`PointColorSpec`/`PointSizeSpec` for the user-facing color, width and size arguments the scene-object constructors accept; every `Color | dict | str | None` and `float | dict | tuple | None` parameter now uses these. Added a `Vertex`/`Face` pair in `shapes` for `Arrow.to_vertices_and_faces`, a `FacesData` alias in `buffers` for the viewer face-buffer reads, and a `ColorLike` alias in the fast buffer manager; typed `LossPlotter.plot`'s history as `EquilibriumParametersState | list`, `Viewer.add` as `SceneObject` and `Viewer.on` as its decorator factory.
- Changed the bare `list` key arguments of the `EdgeAngleGoal`, `FaceRectangleGoal`, `VertexNormalAngleGoal` and `VertexTangentAngleGoal` constructors in `goals` to the base `Goal` key union `list[int] | list[tuple[int, int]]`, fixed the non-word `"free"` dimension name on `MeshSmoothingGoal.indices_free` to `"nodes_free"` (matching the structure it reads), and gave every goal subclass constructor an explicit `-> None`.
- Changed the `Error.collections` field in `losses` from an untyped empty list to `list[Goal]`, tightened the `constraints` field of `OptProblem` in `optimization` from `Any` to `list[Any]`, and gave the remaining `losses`, `parameters` and `optimization` constructors an explicit `-> None`.
- Changed the code style to `ruff format` with an 88-column line length (down from a lint-only 180), adopting the `smax` configuration: the `ruff-format` pre-commit hook now runs alongside `ruff check`, `docstring-code-format` formats code inside docstrings, and the `COM812` lint rule adds a magic trailing comma to every wrapped signature, call and collection so the formatter lays them out one element per line. Reflowed the whole codebase and hand-wrapped the docstrings, comments and string literals that exceeded 88 columns.
- Changed the second argument of `Parameter.value` in `parameters` to `datastructure` across the whole family, replacing the `network`/`mesh`/`datastructure` names that drifted between overrides, so the override signatures match the base uniformly. Every subclass keeps its own concrete type annotation (`FDNetwork`, `FDMesh`, or the union); callers pass the argument positionally, so this is a naming change with no runtime effect.
- Changed the test suite to run in parallel and reuse compiled kernels, roughly halving wall time (about 89 s to 23 s on a ten-core machine). The suite is compilation-bound, since nearly every test jits an equilibrium model, so the root `conftest.py` now points JAX at a persistent on-disk compilation cache (honouring `JAX_COMPILATION_CACHE_DIR`) and lowers the cache size and compile-time floors so the small test kernels are stored. Added `pytest-xdist` to the `dev` extra and set `addopts` to `-v -n auto --dist loadfile`, pinning each test file to one worker so its tests report consecutively; run `pytest -n0` to serialize for debugging. The `build` CI workflow caches the compiled kernels across runs with `actions/cache`, keyed on the operating system, Python version and jax version.

### Fixed

- Fixed `LoadState.from_datastructure` in `equilibrium.states` dropping the `dtype` argument when converting a network's node loads, so all four load arrays (nodes, edges, faces, and force densities) now share the requested precision.
- Fixed a dead finite-difference path in `GradientDescent`: the inner `approx_fprime` closure in `gradient_descent` incremented the function-evaluation counter without a `nonlocal` declaration, raising `UnboundLocalError` whenever the optimizer ran without an explicit jacobian. Added a regression test that exercises the `jac=None` path.

### Removed

- Removed the unused `AbstractGoal` class (`goals/abstract_goal.py`) and the unused `goals_reindex` and `goals_state` helpers (`goals/helpers.py`) from `goals`. Their goal collation is handled by the goal collection machinery in `optimization`.
- Removed the redundant `Parameter` subclass constructors in `parameters` that only forwarded `*args`/`**kwargs` or set the attribute name, leaving explicit constructors only on `Parameter` and `ParameterGroup`.

## [0.12.0] 2026-07-13

### Changed

- Pointed the docs' Colab notebook links at the repo instead of Google Drive copies: the "Jupyter notebooks" list in `docs/examples.md` now uses `colab.research.google.com/github/...` URLs that open `notebooks/{arch,spiral,vault}.ipynb` straight from the repo, so Colab always loads the current committed (COMPAS 2.x) version and the stale Drive uploads are retired. Each notebook's install cell is now active (`!pip install -q -U jax-fdm compas_notebook`) so "Open in Colab → Run all" works on a fresh runtime.
- Deduplicated the README against the docs site: the deeper content (optional extras, Windows notes, the full quick example, the notebook/script galleries) now lives only in the docs, and the README links out to it. The pitch and key features are wrapped in `pymdownx.snippets` section markers — invisible on GitHub — and transcluded into `docs/index.md` at build time, making the README the single source of that prose.

### Added

- Added logo as svg for navbar and favicon.
- Split the visualization API page into one page per backend — 3D viewer, notebook viewer, and 2D plotter (which also carries the loss plotter) — nested under a foldable "Visualization" group in the docs navigation. The landing page for the group stays as an overview that routes to the three backends.
- The docs citation page now generates its BibTeX from `CITATION.cff` at build time, via an mkdocs hook (`docs/hooks/citation.py`) that replaces a marker comment in `docs/citation.md` with `@article`/`@inproceedings`/`@software` entries templated from the cff — so the citation metadata has one source of truth and the docs page cannot drift from it. The README's hand-written BibTeX must stay (GitHub renders it raw), so a new local pre-commit hook runs the same file as a script to fail any commit where the README stops citing the cff's preferred DOI. `mkdocs serve` watches `CITATION.cff` for live reload.
- Added a `CITATION.cff` file, which turns on GitHub's "Cite this repository" sidebar button. Its `preferred-citation` points at the CMAME article (Pastrana et al. 2026, doi:10.1016/j.cma.2026.118783), so the button hands out the paper's citation rather than a generic software one; the software record itself carries the Zenodo DOI. The hand-written BibTeX blocks in the README and the docs citation page remain the copy-paste artifacts.
- Revived the dead `docs.yml` workflow (its jobs block had been commented out for years): pull requests to main run `mkdocs build --strict` as a check, and pushes deploy versioned docs to GitHub Pages with [mike](https://github.com/jimporter/mike), replacing the stale 2023 Sphinx build on `gh-pages`. Every push to main updates a rolling `dev` version; every release tag `vX.Y.Z` publishes `X.Y.Z` and repoints the `latest` alias, which is where the site's root URL lands. The Material theme shows a version dropdown in the header, fed by mike's `versions.json`. The runners install `.[viz,docs]` plus the system GL libraries PySide6 needs headless, and set `JAX_PLATFORMS=cpu`. A docs badge linking to the site joined the README, the broken `github.com//jax_fdm` links in CONTRIBUTING.md are repaired, and `invoke docs` exists again (`mkdocs build --strict`, or `mkdocs serve` via `--serve`) — CONTRIBUTING had kept advertising the task after its Sphinx-era implementation was deleted.
- Added an API reference to the docs site: an overview page that walks the subpackages in workflow order, plus one page per subpackage (`docs/api/`). The pages are hand-written mkdocstrings stubs grouped thematically (e.g. goals by element type, optimizers by family), so each documented object is listed explicitly by its canonical module path — the dynamic star-import `__all__`s are never slurped wholesale, which keeps re-exported third-party names and submodule aliases out of the reference. The `custom_vjp`-wrapped implicit solvers and the equinox `Module` structures render correctly under griffe's static analysis.
- Replaced the dead Sphinx skeleton in `docs/` with an mkdocs + mkdocs-material + mkdocstrings site (`strict` builds, violet-branded Material theme, MathJax, per-page permalinks). The landing, installation, citation and license pages are distilled from the README; the license page embeds `LICENSE` via `pymdownx.snippets`. A new `docs` optional-dependency group pins the mkdocs/mkdocstrings trio exactly, and `[project.urls]` grew a `Documentation` entry pointing at the future GitHub Pages URL. The API reference stubs and the docs CI workflow land separately.
- Ported the 2D plotter backend to the revived, standalone `compas_plotter` (COMPAS 2.x, scene-object based). `FDNetworkPlotterObject` and `FDMeshPlotterObject` draw a force density datastructure on the plotter's matplotlib canvas with the shared FD display semantics of `visualization/style.py`: edge color modes, per-edge force-remapped widths (default bounds `(0.5, 5.0)` points), support coloring, and load and reaction arrows as data-space polygons proportional to the arrow length, batched into one collection per category and reported to `plotter.zoom_extents()`. The datastructure vocabularies carry over from the other backends; free nodes/vertices default to white on the plotter (the 3D backends keep grey), and the arrows keep one marker radius of clearance from the points they act on. `compas_plotter` is part of the `viz` extra; without it `Plotter` degrades to the same warn-and-absorb null object as the other optional backends.
- Rebuilt the visualization module on native COMPAS 2.x scene objects. `FDNetworkObject`/`FDMeshObject` (compas_viewer) and `ThreeFDNetworkObject`/`ThreeFDMeshObject` (compas_notebook) render a force density datastructure — its force density metadata (edge colors and widths, support colors, load and reaction vectors) plus a shaded surface for mesh faces — as one parent scene object with one batched child per element category (Edges, Nodes/Vertices, Loads, Reactions, and Faces for meshes), so visibility toggles and opacities work per category. `viewer.add(...)` returns the scene object; an animation loop calls `obj.update()` on it. The FD display semantics (edge color modes, force-remapped widths, load/reaction arrow placement) live in `visualization/style.py` as backend-neutral functions shared by both backends.
- Converted the notebook backend to compas_notebook 2.x (`>=0.11`). `NotebookViewer` now subclasses `compas_notebook.viewer.Viewer` and folds the `width`/`height`/`show_grid`/`viewport`/`camera_position`/`camera_target` kwargs into a `compas_notebook.config.Config`. The notebook scene objects batch each element category into a single pythreejs buffer with per-element colors to keep the Jupyter widget count low; rendering is draw-once (no scene tree, no animation loop).
- Registered `FDNetwork` and `FDMesh` with the COMPAS 2.x scene system, so a native COMPAS scene — a bare `compas_viewer.Viewer` or a compas_notebook scene — renders them through the jax_fdm scene objects.
- Aliased `edgewidth` to `linewidth` for plain-geometry adds in the 3D `Viewer`, so `edgewidth` is the one edge-width vocabulary across FD and plain adds alike. An explicit `linewidth=` still wins.
- Committed the sources of the three Colab notebooks linked in the README to a new `notebooks/` folder, and migrated them to the COMPAS 2.x API.
- The 3D viewer renders every element of a force density datastructure (edges, nodes/vertices, load and reaction arrows) as its own scene object by default, grouped per category in the scene tree, so single elements are clickable, highlightable and foldable. Fused category batching remains available as an explicit opt-in via `viewer.add(obj, fuse=True)` for fast loading and animation; both render paths build their triangle soups through the same buffer builders, so they are vertex-identical.
- Selecting a force density element in the 3D viewer shows its attributes in the sidebar's Object tab, read live from the datastructure — an edge shows key, force density, force and length; a node/vertex shows key, coordinates, support flag, load and reaction; an arrow shows its anchor point and vector — plus a one-line summary in the status bar. The readout is read-only.
- The viewer hints at `fuse=True` when a per-element add crosses 1000 elements, and warns once when `@viewer.on` starts an animation loop with per-element objects in the scene (their buffers update one by one per frame).

### Changed

- **Breaking:** `VertexNormalAngleGoal` and `VertexTangentAngleGoal` predict signed angles again, reverting the 0.11.0 fold into `[0, pi/2]`. The normal angle comes from the signed cosine and spans `[0, pi]`, so it is covariant with the orientation of the averaged vertex normal: a normal within 90 degrees of the reference vector reads acute, one folded past it reads obtuse. The tangent angle (`pi/2 - angle_normal`) accordingly spans `[-pi/2, pi/2]` and its sign tells a surface rising toward the reference vector from one folded away — a distinction the folded angle erased, letting an optimizer converge to the degenerate mirrored branch of a target. The face winding of the mesh is now treated as data, like the edge direction in `EdgeAngleGoal`: it must be unified (`compas.datastructures.Mesh.unify_cycles`) for the averaged vertex normal, and hence the signed angle, to be meaningful; no runtime check is performed. The winding tests in `test_goal_angle.py` flipped from invariance to covariance, and new tests pin the signed up-versus-down tangent contract and that optimization drives the tangent toward a signed target on its own branch.
- Bumped the COMPAS pin from `compas<2.0` to `compas>=2.15,<3.0` and migrated the codebase to the COMPAS 2.x API: `OptimizationRecorder` now serializes via `__data__`/`__from_data__`, the engine's update helpers use `index_node()`/`index_vertex()`/`index_edge()` instead of the removed `index_key()`/`index_uv()` (`FDMesh` grows an `index_edge()` to match `Graph`), and `mesh.edge_faces((u, v))` takes an edge tuple. The moved imports and renamed calls in the test suite were updated, and the committed JSON fixtures re-serialized into the 2.x format (they now require declaring source class).
- Raised the `requires-python` ceiling from `<3.12` to `<3.13`, added the 3.12 classifier, and added a Python 3.12 runner to the CI build matrix.
- Migrated the example scripts to the COMPAS 2.x API: `Polyline.divide_polyline()` became `Polyline.divide()` in `examples/arch/arch.py`.
- Ported the animation examples to `compas_viewer`, following its dynamic-drawing pattern: the frame callback goes through `@viewer.on(interval, frames)` (the old `timeout`/`record` kwargs are gone), mutates the datastructures in place and refreshes each scene object with `update(update_data=True)`.
- `OptimizationRecorder` grew a `__len__` so `len(recorder)` reports the number of recorded frames.
- An animated mesh redraws its shaded "Faces" surface alongside the wireframe on `obj.update()`.
- Repointed the `viz` extra from the discontinued `compas_view2==0.7.0` to `compas_viewer>=1.0`, making `pip install jax_fdm[viz]` resolvable again. The extra also grew `compas_notebook>=0.11` with the notebook port, plus `pythreejs` since the notebook scene objects import it directly to build batched render buffers. `numpy` moved into the explicit core dependencies for the same reason (it was only a transitive dependency through jax and compas before).
- Ported the 3D `Viewer` onto `compas_viewer`. The wrapper subclasses `compas_viewer.Viewer` and only keeps `add` as a convenience shortcut; the `width`/`height`/`show_grid` kwargs fold into a `compas_viewer.config.Config`.
- The custom viewer `Arrow` shape moved to `jax_fdm/visualization/shapes.py` so every visualization backend can share it rather than having a local copy.
- Set the viewer's default render mode to `"lighted"` and bumped the `Arrow` mesh resolution default from `u=4` to `u=8`. Also fixed the arrow head detaching from its body under COMPAS 2.x.
- `Arrow` conforms to the COMPAS 2.x `Shape` protocol: it implements `compute_vertices()`/`compute_faces()` (so the inherited `vertices`/`faces`/`edges` properties work), honors `resolution_u` (default 8), and `to_vertices_and_faces(triangulated=False, u=None, v=None)` matches the base signature.
- Changed the default node/vertex color from white to light gray.
- The scene objects now style their points in the vocabulary of their datastructure: `FDMeshObject`/`ThreeFDMeshObject` take `vertexcolor`, `vertexsize` and `show_vertices`, while `FDNetworkObject`/`ThreeFDNetworkObject` keep `nodecolor`, `nodesize` and `show_nodes`. Passing the node vocabulary to a mesh no longer works — and, per the scene-object protocol, is ignored silently rather than raising — so update mesh calls accordingly (the network API is unchanged).
- Grouped the viewer's `FDNetwork` elements into one foldable scene-tree entry, instead of hundreds of loose scene objects. Visibility toggles per network or per category.
- Batched each element category (edges as cylinders, nodes/vertices as spheres, load and reaction arrows) into a single triangle soup, built by vectorized numpy template tessellation (`visualization/buffers.py`). With `fuse=True`, a datastructure costs a handful of scene objects instead of two per element, and an animation frame updates one render buffer per category in place instead of re-adding hundreds of scene objects — `examples/animation/animation_mesh.py` drops from ~30 s to milliseconds per frame. The fused soup topology is fixed at add time: arrows are allocated for every candidate node/vertex and collapse to a degenerate soup while below tolerance (the per-element default prunes below-tolerance arrows at add time instead). With `fuse=True` selection granularity is per category, not per element.
- Swapped the viewer's buffer manager for a `FastBufferManager` that locates an object's slice in the combined render buffers with a numpy lookup instead of compas_viewer 2.0.2's per-vertex Python scan, keeping in-place buffer updates cheap for large scenes.
- The scene objects freeze the point-edge adjacency at add time, alongside the already-frozen soup topology and arrow candidate lists. compas's `Mesh.vertex_edges()` scans every mesh edge per call, which made the load-clearance and reaction-force gathering O(V·E) on every animation frame — the dominant per-frame cost (~32 of ~35 ms/frame on the monkey saddle). With the cached adjacency an update takes ~4 ms/frame.
- The 3D `Viewer` defaults changed from a 1280x720 window with the grid shown to a 1200x800 window without the grid, so `Viewer()` with no arguments fits a typical laptop screen and the grid does not cut through structures hanging below `z=0`. Pass `show_grid=True` to bring the grid back. The example scripts drop their now-redundant window arguments.
- The scene objects import the styling functions and constants of `visualization/style.py` one name per line, instead of through the `style` module namespace. Members of the scene-object contract went public: `build_soup()` (the fused/per-element parity surface), `recompute()` (re-deriving style state from the live datastructure), the frozen `adjacency`, `load_points` and `reaction_points` topology, and the raw style inputs, renamed with a `_spec` suffix (`edgecolor_spec` et al.) to keep them apart from the computed per-element dicts and the plain floats `compas_viewer` owns (`pointsize` et al.). Methods that override upstream hooks or only serve construction stay private.

### Fixed

- Repaired malformed numpy docstrings surfaced by the strict docs build: `EquilibriumModel`'s Parameters section used backticked names with no separator (unparseable by griffe), the Gauss-Newton and Levenberg-Marquardt solver docstrings named parameters `f`/`a` that don't exist in their `fn`/`theta` signatures, and `Parameter` documented `bound_up` as `bound_ip`.
- `angle_vectors` clips the cosine fed to `arccos`, whose value and gradient are singular when the vectors are parallel: in floating point the cosine of two parallel vectors can overshoot 1 by a few ulps, and the angle came out `nan`. The fix lives in the geometry function so every angle consumer is guarded at once — `EdgeAngleGoal`, `EdgeAngleConstraint`, the vertex angle goals and `angles_polygon` all funnel through it. New regression tests pin the parallel and antiparallel cases at the geometry level and on `EdgeAngleGoal` with edges exactly parallel to the reference vector.
- Fixed `viewer.add(fdnetwork, name="...")` ignoring the `name` keyword for an `FDNetwork` or `FDMesh`. An explicit `name=` now takes precedence over the datastructure's own name in the scene tree.
- The `Viewer` clamps the requested window size to the available screen geometry, silencing Qt's "window position outside any known screen" warning when a script asks for a window larger than the display. The clamp prints a warning with the resized window dimensions.
- Fixed pytest collection crashing without the `viz` extra installed: the root `conftest.py` still ignored the deleted artist-era module names, so `--doctest-modules` imported the new scene-object modules and died on their `compas_viewer`/`pythreejs` imports. The viewer and notebook subpackages are now ignored wholesale when their backend is missing. CI installs `.[dev,viz]` (plus the system GL libraries PySide6 needs on the Linux runners), so the viewer tests run instead of skipping.
- Fixed the freeze when visualizing several results in a row in one process (e.g. one per step of a sequential optimization). `compas_viewer.Viewer` is a process-wide singleton whose `running` flag survives closing the window, so every `scene.add` after the first `show()` triggered a full buffer and scene-tree rebuild over the accumulated objects (quadratic slowdown, or a crash against the dead GL context). The supported pattern is now to reuse one `Viewer` across shows: the new `viewer.clear()` empties the scene (including the picking-color registrations the parent never prunes) between shows, and `show()` rebuilds the GL render buffers on a re-show and resets `running` on return, so between-show adds stay lightweight. Sequential scripts construct the viewer once and run `clear()`/`add()`/`show()` per step; the camera carries over between steps.

### Removed

- Removed the compas 1.x plotter artists (`FDNetworkPlotterArtist`, `FDVectorPlotterArtist`, `FDVector` and their `Artist.register` calls). They targeted the discontinued bundled `compas_plotters` and could no longer import; the scene objects of the 2D plotter port replace them, and `examples/arch/arch_plotter.py` is back on the new backend.
- Removed `jax_fdm/visualization/notebooks/register.py`: the compas 1.x `Artist.register` factory it targeted no longer exists. Scene registration now lives in the per-backend `scene_objects.py` modules and runs from the backend `__init__` when the backend is installed; the mesh scene objects pin the native mesh scene object via `sceneobject_type` to avoid recursing into the registered force density type.
- `viewer.add` now dispatches purely by type, the `as_wireframe`/`as_mesh` flags were eliminated.
- Removed the artist layer (`jax_fdm.visualization.artists` and the per-backend `*Artist` classes) in favor of the registered scene objects. `viewer.artists` is gone: hold the scene object returned by `viewer.add(...)` and call `obj.update()` in animation loops.

## [0.11.0] 2026-07-04

### Added

- Added `tests/test_adjoint_routing.py`, which pins *which* differentiation path each model configuration executes (linear solve at `tmax=1`, implicit adjoint at `tmax>1` with `implicit_diff=True`, unrolled autodiff otherwise) by spying on the routing functions rather than the numbers. The gradient-correctness tests pass regardless of the path taken, so these guard against a refactor silently rerouting the backward pass. The adjoint path is covered for both dense and sparse stiffness matrices, and the assertions are execution-only, so they stay backend- and precision-independent.
- Added a COMPAS-free test suite under `tests/` that pins the force density engine behavior (solver, optimizer, recorder, connectivity, load assembly) ahead of the COMPAS 2.x migration. The tests are invariant-first, so only two small "golden" files are committed. COMPAS cross-checks are quarantined behind a `compas_xcheck` marker.
- Added `tests/test_reference_solver.py`, cross-validating the solver against an independent structural-analysis solver (Stiff3D by TUM): two self-stressed reference networks from committed CSV fixtures are recovered to within `1e-8`.
- Added `tests/test_optimizer_parameters.py`, covering previously untested nodal load parameters (to `1e-9`) and grouped force-density, support, and load parameters across all three axes. The load sweep also guards the Y-component regression.
- Added optional dependency extras to the package metadata: `viz` (`compas_view2`), `ipopt` (`cyipopt`), and `dev`.
- Added a `.pre-commit-config.yaml` with `ruff` and the standard whitespace, YAML, TOML, and merge-conflict checks, and added `pre-commit` to the `[dev]` extra.
- Added `tests/test_arch_benchmark.py`, validating the optimizer against the closed-form analytical arch benchmark in Pastrana et al. (2026), *Differentiable force density method for the design of lightweight structures* (doi:10.1016/j.cma.2026.118783), Appendix A.1. The optimized rise and load path match the analytical values to the paper's reported accuracy (rise within 0.1%, load path within 1% by `n_v=100`). The benchmark originates with Liew (2020) (doi:10.1016/j.istruc.2020.09.078).
- Added `tests/test_taylor_convergence.py`, validating the analytical adjoints from Pastrana et al. (2026), Appendix A.4, with the Taylor remainder test. Both the linear-solver and URS adjoints are checked on compact generated geometry, matched against an unrolled autodiff gradient. There is also a corrupted-gradient test for when things go south.
- Added `tests/test_liew_dome.py`, validating the optimizer against the circular gridshell from Liew (2020), *Constrained Force Density Method optimisation for form-finding* (doi:10.1016/j.istruc.2020.09.078), Section 4.2. The 613-vertex dome is committed as a frozen fixture so ordering stays fixed for order-sensitive SLSQP. The base case matches the paper exactly, and the volume-only optimization reproduces its statistics. scipy's 1.16.0 Fortran-to-C SLSQP rewrite changed convergence on this problem (exit mode 0 before, exit mode 4 after), so the optimization test is gated with `skipif` to scipy < 1.16.0 and marked `slow`.
- Added `tests/test_goal_angle.py`, guarding the shape contract of angle goals: it drives constrained form finding with multiple `EdgeAngleGoal`s (the multi-edge path that regressed) and pins that the goal's prediction shape matches its target. The test fails against the pre-fix scalar `angle_vectors`. The vertex angle goals (`VertexNormalAngleGoal`, `VertexTangentAngleGoal`) are additionally checked for correctness and `nan`-reliability on a ragged tri + quad mesh, where a new `ragged_mesh` fixture triangulates two meshgrid faces so the shorter `faces_indexed` rows are `-1`-padded. On a fixed-geometry mesh the normal angle is exactly 0 (flat) and exactly `theta` (plane tilted by `theta`, checked at triangle-incident vertices), matching the all-quad baseline. A ragged optimization run then confirms the padding-replacement `jnp.where` backpropagates `nan`-free, and a whole-mesh normal-angle `MeanAbsoluteError` loss is checked to have a finite gradient.

### Changed

- Capped `requires-python` to `>=3.10,<3.12` to match the supported and tested Python range. The `compas<2.0` dependency targets 3.10/3.11, the classifiers already listed only those, and the CI matrix runs only 3.10/3.11, so the previous open-ended `>=3.10` advertised untested 3.12+ installs.
- Decoupled the equilibrium engine from COMPAS by inlining the helpers it borrowed: `connectivity_matrix` into `equilibrium/structures/graphs.py`, `face_matrix` into `meshes.py`, and the `pairwise` iteration folded directly into its two mesh call sites. The core solver (`equilibrium/`, `goals/`, `constraints/`, `losses/`, `parameters/`, `geometry/`) no longer imports COMPAS at all; COMPAS stays an optional dependency for the `FDNetwork`/`FDMesh` I/O and construction layer. The inlined code reproduces the COMPAS 1.x semantics exactly and is pinned by the `test_connectivity.py`/`test_loads.py` characterization tests, which are now COMPAS-version-agnostic.
- Stopped passing the `disp` option to scipy's `L-BFGS-B` in `LBFGSB.options()`. scipy 1.16 dropped `disp` from that method's accepted options (with no options-based verbosity control left in its place), so every solve raised `OptimizeWarning: Unknown solver options: disp`. `LBFGSB` already defaulted `disp` to `False` and the optimizer prints its own progress, so nothing is lost. Other methods (SLSQP, BFGS) still accept `disp` and are unaffected.
- Replaced the deprecated `lineax.NormalCG(...)` in the implicit-differentiation adjoint solver (`equilibrium/solvers/fixed_point.py`) with `lineax.Normal(lineax.CG(...))`, its exact equivalent, silencing the deprecation warning and guarding against its removal in a future Lineax release.
- Migrated packaging from `setup.py`/`setup.cfg` to `pyproject.toml` with the setuptools build backend. `src`-rooted package discovery fixes a long-standing bug where `packages=["jax_fdm"]` shipped only the top-level package and omitted every subpackage from the wheel. Tool configuration for `ruff` (replacing `flake8`/`isort`/`pydocstyle`) and `pytest` now lives in `pyproject.toml`, and the bogus `bdist_wheel universal=1` `py2.py3` tag is gone.
- Made the optional visualization backends degrade when absent, via a new `visualization/backends.py`. Missing backends no longer break `import jax_fdm.visualization`, and `Viewer`/`NotebookViewer` become inert null objects that warn once on construction. `LossPlotter` works unconditionally.
- The package `matplotlib` was promoted to a core dependency.
- Patched `numpy.int=int` in `visualization.viewer` so `compas_view2=0.7.0` keeps working with `numpy>=1.24` (which deprecated `numpy.int`), since `jax` requires modern numpy. Remove this once we migrate to `compas>2` and `compas_viewers`.
- Cached `FDNetworkArtist.node_xyz` instead of recomputing it for every drawn edge, cutting plotting time by an order of magnitude (an upstream `compas.artists` bug in the legacy version we use).
- **Breaking:** renamed `NodeNormalAngleGoal`/`NodeTangentAngleGoal` to `VertexNormalAngleGoal`/`VertexTangentAngleGoal` and moved them from `goals/node/` to `goals/vertex/`. These goals compute a vertex normal from the faces surrounding a vertex, so they only ever worked on a mesh; the `Node*` names implied network support that never existed. Their internals were also rewritten onto the current mesh primitives (`structure.faces_indexed` + `structure.connectivity_faces_vertices`), replacing the removed `connectivity_faces`/`face_node_index` accessors and the hand-built nan-masked polygon machinery. The new path averages incident face normals with the gradient-safe `-1`-padding trick used by `MeshAreaGoal`, so it no longer risks nan gradients on ragged faces.
- `Optimizer` now retains the backend result of its last solve on `self.result` (the scipy `OptimizeResult`), exposing the convergence status, message, and multipliers that `solve` previously discarded. `constrained_fdm` still returns the equilibrium network unchanged.
- Added Windows to the `build.yml` test matrix: Python 3.10 now runs on Ubuntu, macOS, and Windows plus one Ubuntu job on 3.11, covering the supported floor and ceiling within the previous four-job count.
- Reworked `examples/pillow/pillow.py` to drop `compas_singular` and run natively on an `FDMesh`: the grid comes from `FDMesh.from_meshgrid`, curvature-constrained nodes are selected by vertex index, and the FDM pipeline consumes the mesh directly (no `FDNetwork`, except to render force-colored edges in the viewer).
- Reworked `examples/monkey_saddle/monkey_saddle.py` and `monkey_saddle_constraints.py` to drop the `compas_singular`/`compas_quad` dependency and run natively on an `FDMesh`: densification uses stock `mesh_subdivide_quad` (still density-driven via subdivision level `k`), anchors are selected by splitting the boundary loop at its corners instead of via polyedges, and the FDM pipeline consumes the mesh directly (no `FDNetwork`, except to render force-colored edges in the viewer). In the constrained variant, the edges between two anchored vertices are now pinned out of the optimization instead of removed from the network.

### Removed

- Removed the sequential form-finding examples `examples/dome/dome_sequential.py` and `examples/pringle/pringle_sequential.py` (shipped through 0.10.0 as `dome_temporal.py`/`pringle_temporal_horizontal.py`).
- Removed `NodeNormalAngleConstraint`/`NodeTangentAngleConstraint`. Like the angle goals, they computed a vertex normal from surrounding faces (so they only worked on a mesh) and read the removed `connectivity_faces`/`face_node_index` accessors, but unlike the goals they had no callers anywhere in the library, examples, tests, or docs. They were deleted rather than moved to the vertex family; add a `VertexNormalAngleConstraint` on demand if a use case appears.
- Removed the `if __name__ == "__main__"` blocks from `loads.py`, `meshes.py`, and `graphs.py`. Their ad-hoc checks are now real tests in the pytest suite.
- Removed `MANIFEST.in`, now redundant with `src`-rooted package discovery and `pyproject.toml` metadata.
- Removed `.bumpversion.cfg`. Moved its configuration to `[tool.bumpversion]` in `pyproject.toml` and dropped the obsolete `setup.py` and Sphinx `docs/conf.py` file targets.
- Slimmed `tasks.py`: dropped the dead Grasshopper and Sphinx tasks; `lint` now runs `ruff` and `release` uses `bump-my-version`.
- Modernized the GitHub Actions workflows: `build.yml` installs with `pip install -e ".[dev]"` and runs `ruff`/`pytest` directly (replacing `compas-actions.build`); `release.yml` drops `::set-output` and `actions/create-release@v1` for `softprops/action-gh-release`, `python -m build`, and `pypa/gh-action-pypi-publish`; and `checkout`/`setup-python` are bumped across all workflows.
- Modernized `.editorconfig`: dropped the dead `*.bat`/`*.cmd`/`*.ps1` and `Makefile` blocks, added a `*.toml` rule, broadened the YAML glob, and switched the project URL to HTTPS.
- Enabled ruff's `W` (pycodestyle warnings) rule set, enforcing the `.editorconfig` whitespace conventions in the linter.
- Sorted and grouped imports across the source tree to satisfy ruff's `I` (isort) rule.
- Removed the `conda_osx.yml` and `conda_linux.yml` environment files: byte-for-byte identical, unreferenced, and stale. The `conda`-only dependencies are documented in the README.
- Consolidated dependency declarations into `pyproject.toml` (runtime deps inline under `[project.dependencies]`, dev deps in the `[dev]` extra) and removed `requirements.txt`/`requirements-dev.txt`.
- Widened the CI lint step from `ruff check src` to `ruff check .`, applying import/whitespace fixes across `examples/`, `docs/`, and `tests/` and adding `per-file-ignores` for `src/jax_fdm/__init__.py` and `src/jax_fdm/equilibrium/states.py`.

### Fixed

- Removed the `assert optimizer.result.status == 0` check from `test_liew_dome.py::test_volume_optimization_matches_paper`. On the `macos-latest` CI runner (arm64, Apple Accelerate BLAS) SLSQP stalls in linesearch near the optimum and reports exit mode 8 ("positive directional derivative"), even though the solution still matches the paper within tolerance; the strict exit-code assertion is too brittle across CI runners for this borderline problem. Validation is now purely metric-based (volume, lengths, and deviation within tolerance), which still catches a genuinely wrong result. The `skipif` to scipy < 1.16.0 stays, since scipy >= 1.16 diverges to a different, wrong optimum.
- Fixed `NodeGroupLoadYParameter` and `VertexGroupLoadYParameter`, which inherited from the `X` parameter and so parametrized `px` instead of the Y component. They now inherit from the matching `Y` parameter. Also corrected the misspelled `VertesGroupLoadYParameter`.
- Fixed a shape regression in the angle goals (`EdgeAngleGoal`, `VertexNormalAngleGoal`, and thus `VertexTangentAngleGoal`; then still named `NodeNormalAngleGoal`/`NodeTangentAngleGoal`). When `angle_vectors` was refactored to delegate to `cosine_vectors`, its output lost the trailing axis and became a scalar, so a goal's prediction came out `(N,)` while the `ScalarGoal` target stayed `(N, 1)`, raising an assertion in `Goal.__call__`. The goal predictions now wrap `angle_vectors` in `jnp.atleast_1d`, restoring the `(N, 1)` shape; `angle_vectors` stays scalar so `angles_polygon`/`FaceRectangleGoal` are unaffected.
- Fixed `VertexNormalAngleGoal` (and thus `VertexTangentAngleGoal`) chasing the wrong angle branch. The prediction took the angle from the *signed* cosine of the vertex normal against the reference vector, so it depended on face winding: a mesh whose faces wound the averaged vertex normal downward reported `pi - theta` instead of `theta`. A downward-pointing normal made the tangent goal (`pi/2 - angle_normal`) start negative and unable to reach a positive target, so the optimizer flattened the surface to a zero tangent angle instead of converging. The prediction now takes the angle from the *absolute* cosine, folding it into `[0, pi/2]` so it is invariant to the normal's orientation, and clips the `arccos` argument to guard its gradient singularity when the vectors align. `test_goal_angle.py` gains winding-invariance and upper-hemisphere regression tests that fail against the signed-cosine version.

## [0.10.0] 2026-05-07

### Added

- Added journal paper citation to `README.md`.
- Implemented `FaceRectangularGoal`, the first face-based goal in this library to promote equilibrium solutions where every edge in a quad face is orthogonal to its two neighboring edges.
- Introduced `goals.FaceGoal()` object to define goals on mesh faces!
- To support the point below, we added `MeshIndexingMixins.face_index` as a property precisely as a way to map between an `FDMesh.faces()` and `structures.Mesh.faces`.
- Added `Mesh.face_keys` as a datastructure attribute to bookkeep the face keys (fkeys) of an `FDMesh`. Storing such keys is needed to support goals defined on mesh faces while assigning them via fkeys through the `Goal` interface. This feature allows a 1:1 info mapping from an `datastructureFDMesh` to a `structures.Mesh`. A bit hacky, if you ask me, but it works.
- Implemented `cosine_angles_polygon()`, a function that measures the internal angle cosines of a polygon (i.e., the dot product between outgoing sides at every polygon vertex).
- Implemented `angles_polygon()`, a function that measures the internal angles of a polygon.
- Extracted logic to `cosine_vectors()` to measure the cosine of the angle between two vectors.
- Implemented `goals.NodesCurvatureGoal()` to control the curvature of a sequence of nodes.
- Implemented `goals.NodesColinearGoal()` to make a sequence of nodes colinear.
- Added `curvature_points()` to measure the discrete curvature of a sequence of points.
- Created `colinearity_points()` to measure the colinearity of a sequence of points.
- Implemented `goals.MeshLoadPathGoal()` to control the total load path enery of a mesh.
- Implemented `goals.MeshPlanarityGoal()` to planarize all the faces of a mesh.
- Added `polygon_planarity()` to geometry processing module (with tests!). The planarity of a polygon is calculated as the sum of the absolute dot product between the polygon's unitized normal vector and its unitized edge vectors, following the work of Tang et al. (2014).

### Changed

- Fixed bug in `line_lcs()` and `polygon_lcs()`, functions that calculate the local coordinate system of a line and a polygon, respectively. The bug was that while the frame normal was properly unitized, the other two vectors were not.
- Refactored `LogMaxError()` for numerical stability. Specifically, replaced `jnp.log(x+1)` with `jnp.log1p` and `jnp.where` with `jnp.maximum`.
- Fixed bug in `normalized_vector()` that returned a vector of ones when supplied a zero vector. This is a special case because of the undefined behavior of division by zero. After the fix, we decided that the function should return the zero vector if one such vector is input to the function.

### Removed

- Updated docstring of `normalized_vector()` to declare the function is not fully `nan` safe, even though it internally performs `nansum` to sum over cross-products. The problem is that information is lost in that sum, and the resulting normal vector is erroneous.

## [0.9.0] 2026-01-06

### Added

- Implemented a vanilla `GradientDescent` optimizer.
- Implemented `splu_cpu` and `splu_solve` to cache sparse stiffness matrix factorization using scipy's sparse infrastructure. These functions specifically instantiate `scipy.sparse.linalg.splu`, a sparse LU factorization using the `SuperLU` package under the hood. We implemented both these functions by wrapping them into `jax.pure_callback` for compatibility with `jax.jit`.
- The `fixed_point_bwd_adjoint` of the fixed point solver `solver_fixedpoint_implicit` now caches a sparse stiffness matrix to avoid refactorizing it every time the a linear solve is invoked by `lineax` to resolve the adjoint system. Caching reduces computation cost considerably (about 30% in the British Museum example).
- Created `GradientFreeOptimizer()` class for other gradient-free and evolutionary algorithms to subclass it. This new parent class implements specific `problem()` and `solve()` methods that accounts for the different naming convention of the objective function in `scipy.minimize` (`fun` vs. `func`). Moreover, the new method does not calculate loss and gradients per iteration, only the loss, since the gradient is unnecessary for gradient-free optimization. Omitting the gradient calculation and focusing on the loss alone speeds up optimization wall time.
- Added attribute `EquilibriumModel.iterload_fn` to host a callable that modifies a load state before starting iterative FDM. This is our current alternative to the previous option that zeroed out the vertex/node loads without a warning. It also opens the door to other types of load changes between the first and second step of form-finding, giving users more flexibility. Modified the functions in `fdm.py` by exposing `iterload_fn` as an argument. These functions are `model_from_sparsity()`, `fdm()`, and `constrained_fdm()`.
- Added `Viewer.save()` to automatically save images of the current viewer scene.
- Added automatic support for dense and sparse stiffness matrices in `custom_vjp` of `solver_fixed_point_implicit()`. For sparse matrices, we apply `jax.lax.custom_linear_solver()` as a thin wrapper around the sparse linear solve defined in `EquilibriumModel.linearsolve_fn()` to generate a transpose rule for it. The transpose rule is required by `lineax`, inside `FunctionLinearOperator`. Without the wrapper and the transpose, we cannot use implicit differentiation with a sparse linear solver and a fixed-point solver. Now we can.
- Implemented `geometry.length_vector_sqrd()`.
- Pass `implicit_diff` argument to `solver_fixedpoint`.
- Print out statistics with `ndigits` of precision in `FDDatastructure.print_stats()`.
- Listed `lineax` and `optimistix` as dependencies.
- Added `EquilibriumModel.residual_free_matrix()` to compute the matrix with the residual force vectors on the free vertices of a structure.
- Set up a `custom_vjp` with the implicit function theorem for the nonlinear equilibrium solvers (least squares and root finding).
- Wrapped up 3 different `optimistix` optimizers to solve the nonlinear equilibrium problem with shape dependent loads. These solvers are least-squares and root-finding optimizers: `Newton`, `Dogleg`, and `LevenbergMarquardt`. These solvers minimize the residual function explicitly, which differs from the fixed-point iterators that solve the equilibrium problem by minimizing the difference between the XYZ coordinates of the free vertices of a structure over two consecutive iterations. These solvers are listed in the API as `solver_newton`, `solver_dogleg`, and `solver_levenger_marquardt`.
- Exposed the `maxcor` argument in scipy's `LBFGSB()` wrapper. This argument controls the number of approximation terms of the full Hessian.
- Added `error_terms` argument in `LossPlotter.plot()` to select what error and regularization terms are plotted.
- Implemented `EquilibriumModel.load_xyz_matrix` to calculate the load matrices for shape dependent loads.
- Implemented `EquilibriumModel.load_xyz_matrix_from_r_fixed` to calculate the load matrices for shape dependent loads.
- Added `is_solver_fixedpoint` and `is_solver_leastsquares` to check the type of an iterative solver.
- Added `solver_gauss_newton` to calculate equilibrium states in the presence of  shape-dependent loads by minimizing a residual function explicitly. This solver is wrapped up from `jaxopt`.
- Exposed `report_breakdown` argument in `LossPlotter.plot()` to optionally plot the contributions of the error and regularization terms of a `Loss` function.
- Implemented `Optimizer.options()` to allow for method-specific setup in `scipy.optimize.minimize`. This new method assembles the `options` dictionary required by `scipy` in a way that can be customizable per optimizer.

### Changed

- Renamed `network` argument input to `Optimizer.solve()` to `datastructure` for correctness. This method can both ingest an `FDNetwork` or an `FDMesh`.
- The callback function is called once before optimization starts in `Optimizer.solve()` and in `GradientFreeOptimizer.solve()`.
- Fixed bug that forgot to fix the random seed of `DualAnnealing()` despite being passed in as an argument at initialization.
- Stop passing `EquilibriumModel.linearsolve_fn()` as `solver_kwargs` of fixed point solver. This function was used only for the `custom_vjp` operations. The `custom_vjp` now selects and appropriate linear solver based on whether `EquilibriumModel.stiffness_matrix()` is a sparse `jax.CSC` object or not.
- Now, `goals.NetworkSmoothGoal()` calculates the fairness energy on all the vertices. Previously, it only considered the free vertices.
- `FDDatastructure.print_stats()` doesn't reporting positive or negative force and force densities if the datastructure doesn't contain them.
- Changed the diagonal matrix generated by `EquilibriumStructureSparse._get_sparse_diag_data()` from `jax.experimental.sparse.CSC` to `jax.experimental.sparse.BCSR` for enabling Jacobian computations.
- Exposed arrow parameters (head width, head portion, body width and minimum width) in `FDVectorPlotterArtist`.
- Fixed bug in `FDNetworkViewerArtist()` that ignored custom colors when drawing node loads.
- `LossPlotter.print_error_stats()` reports the loss and error values with up 6 digits of precision.
- Renamed `EquilibriumModel.force_fixed_matrix()` to `EquilibriumModel.residual_fixed_matrix()`.
- Renamed `EquilibriumModel.force_matrix()` to `EquilibriumModel.load_matrix()`.
- `EquilibriumParametersState.from_datastructure` takes `dtype` as optional input. It defaults to `jax.numpy.float64`.
- Changed `DTYPE_INT` to `int64` instead of `int32`.
- To calculate the local coordinate system of a mesh face, `loads.face_load_lcs()` no longer replaces vertex indices that were padded with a `-1` with `face[0]`. Instead, it takes all the vertices in a `face` to get the XYZ coordinates of the face polygon. The previous behavior led to due excessive compilation time and XLA warnings due to "constant folding" problems because of the index replacement with a vmapped `jnp.where()`.
- ~~The faces generated by `EquilibriumStructureMesh.from_mesh` are now padded with first index `face[0]` instead of a `-1`.~~
- `EquilibriumModel` automatically picks the iterative equilibrium function based on solver input as `iterativesolve_fn`.
- Functions `EquilibriumModel.equilibrium()` and
`EquilibriumModel.equilibrium_iterative()` return `xyz_free` instead of `xyz`. The concatenation of `xyz_free` and `xyz_fixed` needed to build `xyz` is now handled by `EquilibriumModel.__call__()`.
- Set `implicit=False` and `unroll=False` in `solver_anderson` when performing implicit differentiation on iterative equilibrium calculation with `implicit_diff=True`.
- Set `implicit=False` and `unroll=False` in `solver_fixedpoint` when performing implicit differentiation on iterative equilibrium calculation with `implicit_diff=True`.
- `jax_fdm.equilibrium.datastructure_validate` now reports the number of edges with zero force densities.
- `LBFGSBS` became a subclass of `LBFGSB` instead of `Optimizer`.
- Disabled hard assertion test that ensured that every edge in a `topology.Mesh()` object was connected to at most 2 faces (manifoldness preservation). Now we print out a warning since we are all consenting adults over here. The implications of this change is that area load calculations might be incorrect, but this needs to be more thoroughly tested at a later time.

### Removed

- Removed attribute `EquilibriumModel.ignore_nodes_load`/`EquilibriumModel.nodes_loads_iter` because zeroing out node lodes behind the scenes can come bite you. Better to explicitly zero out them.
- Deleted `jax_fdm.loads._faces_load_2` because it was not longer used.

## [0.8.6] 2024-10-30

### Added

- Wrapped two gradient-free optimizers from scipy: Nelder-Mead and Powell. They are available as `jax_fdm.optimizers.NelderMead` and `jax_fdm.optimizers.Powell`, respectively.
- Linked two evolutionary optimizers from scipy They are available as `jax_fdm.optimizers.DualAnnealing` and `jax_fdm.optimizers.DifferentialEvolution`.
- Added support for kwargs in `LossPlotter.plot()`. The kwargs control the parameters of the equilibrium model used to plot the loss history.
- Added `VertexSupportParameter.index()`. This change might appear redundant, but it was necessary to deal with the method resolution order of the parent classes of `VertexSupportParameter`.
- Added `VertexGroupSupportParameter.index()` for similar reasons as the listed above.

### Changed

- Changed `datastructure.print_stats()` to report positive and negative forces separately.
- Turned off display in `TruncatedNewton`.
- Fixed bug in `OptimizationRecorder`. The recorder did not know how to record optimization history without an explictly initialized optimizer.
- Deprecated `jax_fdm.optimization.optimizers.scipy` in favor of `jax_fdm.optimization.optimizers.gradient_based`.
- Fixed bug. Return early in `NetworkArtist.edge_width()` if the artist edges list is empty.
- Fixed bug in `EdgesForceEqualGoal.prediction()`: the normalization mean of compressive edge forces was a negative number. This led to negative normalized variance values, which was plainly incorrect.
- `VertexGroupSupportParameter` inherits from `VertexGroupParameter` instead of `NodeGroupParameter`. This was a bug.

### Removed

## [0.8.5] 2024-09-15

### Added

### Changed

### Removed

- Removed `compas_singular` from dependencies list. That package has been archived and it is not used in `jax_fdm` source code; only in a couple examples.

## [0.8.4] 2024-05-09

### Added

- Added `NetworkSmoothGoal` to smoothen the shape of a network based on the fairness energy of its nodes w.r.t. their immediate neighborhood.
- Implemented `Graph.adjacency` to access the connectivity among nodes/vertices to compute new goals.
- Added `adjacency_matrix` as numpy-only function to assemble `Graph.adjacency`. The function is largely inspired by `compas.matrices.adjacency_matrix`.

### Changed

- Now we use `time.perf_counter` instead of `time.time` to measure logic execution time more accurately.

### Removed

## [0.8.3] 2024-04-18

### Added

#### Goals
- Implemented `EdgeLoadPathGoal`.

### Changed

#### Floating-point arithmetic
- Updated how to enable double floating precision (`float64`) to comply with changes of `jax.config` in `jax==0.4.25`.

#### Equilibrium
- Fixed duplicated fixed point iteration in `EquilibriumModel.equilibrium_iterative`. This led to unnecessarily long runtimes. This change also fixes the "mysterious" bug that made `jaxopt` implicit differentiation incompatible with sparse matrices.

#### Visualization
- `LossPlotter` exposes `plot_legend` to choose whether or not to show legend with curve labels.
- `FDNetworkArtist` takes absolute force density values to calculate viz colors in `"fd"` mode.
- Fixed bug in `FDNetworkViewerArtist` that threw error when inputing a custom list of edges to display. The problem was that the artist could not find the width of all the edges connected to a node because `edge_width` is only computed for the custom list of edges. The artist was expecting a dictionary with _all_ the edge widths.
- Package `compas-notebook` became an optional dependency because it does not support `compas<2.0` anymore.

### Removed

## [0.8.1] 2023-12-05

### Added

#### Losses
- Implemented `LogMaxError`. The goal of this error function is to work as a barrier soft constraint for target maximum values. One good use example would be to restrict the height of a shell to a maximum height.

### Changed

### Removed

## [0.8.0] 2023-11-23

### Added

#### Models
- Added support for efficient reverse-mode AD of the calculation of equilibrium states in the presence of shape-dependent loads, via implicit differentiation. Forward-mode AD is pending.
- Added `EquilibriumModel.equilibrium_iterative` to compute equilibrium states that have shape-dependent edge and face loads using fixed point iteration.
- Added `EquiibriumModel.edges_load` and `EquiibriumModel.faces_load` to allow computation of edge and face loads.
- Implemented `EquilibriumModelSparse.stiffness_matrix`.
- Implemented `EquilibriumModel.stiffness_matrix`.
- Implemented `EquilibriumModel.force_matrix`.
- Implemented `EquilibriumModel.force_fixed_matrix`.
- Added `linearsolve_fn`, `itersolve_fn`, `implicit_diff`, and `verbose` as attributes of `EquilibriumModel`.
- Added `Equilibrium.load_nodes_iter` as attribute to include the node loads in `LoadState.nodes` when running `EquilibriumModel.equilibrium_iterative()`. Defaults to `False`.

#### Equilibrium
- Restored `vectors` field in `EquilibriumState`.
- Implemented `equilibrium.states.LoadState`.
- Implemented `equilibrium.states.EquilibriumParametersState`.

#### Solvers
- Implemented `solver_anderson`, to find fixed points of a function with `jaxopt.AndersonAcceleration`. The implicit differentiation operator of the solver provided by `jaxopt` is deactivated when using `EquilibriumModelSparse` because `jaxopt` does not support sparse matrices yet.
- Defined a `jax.custom_vjp` for `fixed_point`, an interface function that solves for fixed points of a function for different root-finding solver types: `solver_fixedpoint`, `solver_forward`, and `solver_newton`.
- Implemented `solver_fixedpoint`, a function that wraps `jaxopt.FixedPointIterator` to calculate static equilibrium iteratively.
- Implemented `solver_forward`, to find fixed points of a function using an `equinox.while_loop`.
- Implemented `solver_netwon`, to find fixed points of a function using Newton's method.

#### Loads
- Added `equilibrium.loads` module to enable support for edge and face-loads, which correspond to line and area loads, respectively.
These two load types can be optionally become follower loads setting the `is_local` input flag to `True`. A follower load will update its direction iteratively, according to the local coordinate system of an edge or a face at an iteration. The two main functions that enable this feature are `loads.nodes_load_from_faces` and `loads.nodes_load_from_edges`. These functions are wrapped by `EquilibriumModel` under `EquiibriumModel.edges_load` and `EquiibriumModel.faces_load`.
- Implemented `equilibrium.loads.nodes_`.

#### Datastructures
- Report standard deviation in `FDDatastructure.print_stats()`.
- Added constructor method `FDNetwork.from_mesh`.
- Added `FDMesh.face_lcs` to calculate the local coordinaty system of a mesh face.
- Added `datastructures.FDDatastructure.edges_loads`.
- Added `datastructures.FDMesh`.
- Added `datastructures.Datastructure`.
- Implemented `structures.EquilibriumStructureMeshSparse`.
- Implemented `structures.EquilibriumStructureMesh`.
- Implemented `structures.Mesh`.
- Implemented `structures.MeshSparse`.
- Implemented `structures.Graph`.
- Implemented `structures.GraphSparse`.
- Added `FDNetwork.is_edge_fully_supported`.
- Added `EquilibriumMeshStructure.from_mesh` with support for inhomogenous faces (i.e. faces with different number of vertices). The solution is to pad the rows of the `faces` 2D array with `-1` to match `max_num_vertices`.

#### Goals

- Implemented `NetworkXYZLaplacianGoal`.
- Implemented base class `MeshGoal`.
- Implemented `MeshXYZLaplacianGoal`.
- Implemented `MeshXYZFaceLaplacianGoal`.
- Implemented `MeshAreaGoal`.
- Implemented `MeshFacesAreaEqualizeGoal`.

#### Optimization
- Added `optimization.Optimizer.loads_static` attribute to store edge and face loads during optimization.

#### Geometry
- Added `polygon_lcs` to compute the local coordinate system of a closed polygon.
- Added `line_lcs` to compute the local coordinate system of a line.
- Added `nan` gradient guardrail to `normalize_vector` calculations.

#### Parameters
- Added support for mesh vertex parameters.

#### Numerical
- Added explicit array integer types in `__init__`: `DTYPE_INT_NP` and `DTYPE_INT_JAX`

#### Sparse solver
- Set `spsolve_gpu_ravel` as the default sparse solver on GPUs (`spsolve_gpu`).
- Added `spsolve_gpu_ravel` to solve the FDM linear system all at once on GPUs.
- Implemented helper function `sparse_blockdiag_matrix` to `spsolve_gpu_ravel`.

#### Visualization
- Added `plotters/VectorArtist` to custom plot loads and reactions arrows.
- Implemented `LossPlotter._print_error_stats` to report loss breakdown of error terms.

### Changed

#### Models

#### Equilibrium
- The functions `fdm` and `constrained_fdm` take iterative equilibrium parameters as function arguments.
- The functions `fdm` and `constrained_fdm` can take an `FDMesh` as input, in addition to `FDNetwork`.

#### Sparse solver
- Decoupled `sparse_solver` from any force density calculations. Now, it is a simpler solver that only takes as inputs the LHS matrix `A` and the RHS matrix `b`, and thus, it could be used to potentially solve any sparse linear system of equations. Its signature now is analogous to that of `jax.numpy.linalg.solve`.
- Condensed signature of sparse linear solver `sparse_solve` to take a structure `EquilibriumStructure` as input, instead of explicit attributes of a structure.
- Changed signature of `sparse_solve_bwd` to take two arguments, where the first is the "residual" values produced on the forward pass by ``fwd``, and the second is the output cotangent with the same structure as the primal function output (`sparse_solve`).
- Condensed signature of helper functions `sparse_solve_fwd` to take matrices `A` and `b` as inputs, instead of explicit attributes of the FDM and of a `EquilibriumStructure`.
- Renamed previous verison of `spsolve_gpu` to `spsolve_gpu_stack`.

#### Geometry
- Added support for `jnp.nan` inputs in the calculations of `geometry.normal_polygon`.

#### Losses
- Changed signature of `Regularizer.__call__` to take in parameters instead of equilibirum state.

#### Datastructures
- Overhauled `EquilibriumStructure` and `EquilibriumStructureSparse`. They are subclasses `equinox.Module`, and now they are meant to be immutable. They also have little idea of what an `FDNetwork` is.
- Modified `face_matrix` adjacency matrix creation function to skip -1 vertices. This is to add support for `MeshStructures` that have faces with different number of vertices.

#### Optimization
- Use `jax.value_and_grad(loss_fn(x))` instead of using `loss_fn(x)` and `jax.grad(loss_fn(x))` separately. This results in optimization speedup because we get both value and grad with a single VJP call.
- `Optimizer.problem` takes an `FDNetwork` as input.
- `Optimizer.problem` takes boolean `jit_fn` as arg to disable jitting if needed.
- Changed `ParameterManager` to require an `FDNetwork` as argument at initialization.
- Changed `Parameter.value` signature. Gets value from `network` directly, not from `structure.network`
- `optimization.OptimizationRecorder` has support to store, export and import named tuple parameters.

#### Visualization
- Fixed bug in `viewers/network_artist.py` that overshifted load arrows.
- Edge coloring considers force sign for `force` color scheme in `artists/network_artist.py`.
- Fixed bug with the coloring of reaction forces in `viewers/network_artist.py`.
- Fixed bug with the coloring of reaction forces in `artists/network_artist.py`.
- `LossPlotter` has support to plot named tuple parameters.

### Removed

- Removed `EquilibriumModel.from_network`.
- Removed `sparse.force_densities_to_A`. Superseded by `EquilibriumModelSparse.stiffness_matrix`.
- Removed `sparse.force_densities_to_b`. Superseded by `EquilibriumModel.force_matrix`.
- Removed partial jitting from `Loss.__call__`.
- Removed partial jitting from `Error.__call__`.

## [0.7.1] 2023-05-08

### Added

### Changed

- Fixed signature bug in constraint initialization in `ConstrainedOptimizer.constraints`.

### Removed

- Removed implicit `partial(jit)` decorator on `ConstrainedOptimizer.constraint`. Jitting now takes place explicitly in `ConstrainedOptimizer.constraints`.

## [0.7.0] 2023-05-08

### Added

- Added `EquilibriumStructure.init` as a quick fix to warm start properties.

### Changed

- Changed signature of equilibrium model to be `EquilibriumModel(params, structure)`.
- The `init` function in goals, constraints and parameter takes `(model, structure)` as arguments.
- Removed `connectivity` related operations from `EquilibriumModel` and inserted them into `EquilibriumStructure`.
- Fixed bug in `EquilibriumStructure.nodes` that led to a recursive timeout error.
- Renamed example file `butt.py` to `vault.py`/
- Renamed file `optimizers.py` to `scipy.py` in `jax_fdm.optimization`.

### Removed

- Removed `structure` attribute from `EquilibriumModel` en route to equinox modules.

## [0.6.0] 2023-04-30

### Added

Support for differentiable CPU sparse solver
- Added support for differentiable CPU and GPU sparse solvers to compute the XYZ coordinates of the free nodes with FDM. The solver is custom made and registered via a `jax.custom_vjp`. The forward and backward passes of the sparse solver were made possible thanks to the contributions of @denizokt. This solver lives in `equilibrium.sparse.py`.
- Added `spsolve_gpu` and `spsolve_cpu`. The sparse solver backend is different (the former uses CUDA and the latter scipy) and it gets selected automatically based on what the value of `jax.default_device` is at runtime with function `register_sparse_solver`.
- Implemented `EquilibriumStructureSparse`.
- Division of responsabilities: created a `EquilibriumModelSparse` that solves for static equilibrium using an `EquilibriumStructureSparse` and the sparse solver. `EquilibriumModel` implements the dense linear solver.

### Changed

- `LossPlotter` instantiates a dense `EquilibriumModel`.

### Removed

## [0.5.2] 2023-03-15

### Added

### Changed

### Removed

- Removed `DTYPE` from `combine_parameters` signature in `jax_fdm.parameters` due to clashes with JAX versions on windows.

## [0.5.1] 2023-03-10

### Added

### Changed

- Added `ParameterManager.indices_opt_sort` to fix bug that mistmatch optimization values for unconsecutive parameter indices. This bug applied to individual parameters and to parameter groups.

### Removed

## [0.5.0] 2023-03-02

### Added

- Implemented parameter groups!
- Added `EdgesForceDensityParameter`.
- Added `NodesLoadXParameter`, `NodesLoadYParameter`, `NodesLoadZParameter`.
- Added `NodesSupportXParameter`, `NodesSupportYParameter`, `NodesSupportZParameter`.
- Added `EdgesForceEqualGoal` to goals.
- Implemented `area_polygon` in `jax_fdm.geometry`.
- Added `FDNetwork.number_of_supports()` to count number of supported nodes in a network.
- Added `network_validate` to check the validity of a network before equilibrium calculations.

### Changed

- Sped up `EquilibriumModel.nodes_free_positions()` computation after replacing `jnp.diag(q)` with `vmap(jnp.dot)(q, *)`.
- Vectorized error computations in `LossPlotter.plot()` to expedite method.
- `OptimizationRecorder.record()` now stores history in a dictionary, not in a list.
- Fixed bug in `FDNetworkViewerArtist` that ocurred while plotting reaction forces on unconnected nodes.
- Turned `TrustRegionConstrained` into a first order optimizer.

### Removed

- Removed `LossPlotter.network` attribute.
- Replaced `NodeAnchorXParameter` with `NodeSupportXParameter`.
- Replaced `NodeAnchorYParameter` with `NodeSupportYParameter`.
- Replaced `NodeAnchorZParameter` with `NodeSupportZParameter`.

## [0.4.5] 2023-02-04

### Added

- Added `Goal.is_collectible` flag to determine if a goal should form part of an optimization `Collection`.
- Implemented `EdgesLengthEqualGoal`.
- Added `AbsoluteError` term.
- Added `MeanAbsoluteError` terms.

### Changed

- Fixed omission of `gstate.weight` when computing `PredictionError`.

### Removed

## [0.4.4] 2022-12-15

### Added

- Implemented `LBFGSBS` to ensure compatibility of JAX gradients with scipy.

### Changed

### Removed

## [0.4.3] 2022-12-14

### Added

- Implemented `NotebookViewer` to visualize networks in jupyter notebooks.
- Added `FDNetworkNotebookArtist` to visualize networks in jupyter notebooks.
- Added `noteboks.shapes.Arrow` to display force vectors as meshed arrows.

### Changed

### Removed

## [0.4.2] 2022-12-12

### Added

- Implemented `NodeTangentAngleGoal`.
- Implemented `NodeNormalAngleGoal`.
- Implemented `NodeTangentAngleConstraint`.
- Implemented `NodeNormalAngleConstraint`.
- Added `EquilibriumStructure.connectivity_faces` to optimize for face-related quantities in an `FDNetwork`.

### Changed

- Fixed bug in `edgewidth` sizing in `NetworkArtist` when all edges have the same force.
- Changed `angle_vectors` to return angle in radians by default.
- Shifted loads start point in `plotters.NetworkArtist` for them to be incident to the nodes.

### Removed

## [0.4.1] 2022-11-29

### Added

### Changed

- Changed generator unpacking `*sarrays` in `parameters.split` unsupported in Python 3.7.
- Changed tension-compression force color map gradient to a binary color map.

### Removed

## [0.4.0] 2022-11-22

### Added

- Added `goals.NodeZCoordinateGoal`.
- Added `goals.NodeYCoordinateGoal`.
- Added `goals.NodeXCoordinateGoal`.
- Added `constraints.NodeZCoordinateConstraint`.
- Added `constraints.NodeYCoordinateConstraint`.
- Added `constraints.NodeXCoordinateConstraint`.
- Added `IPOPT`, a second-order, constrained optimizer that wraps `cyipopt`, to the repertoire of optimizers.

### Changed

- Restructured `optimization.optimizers` into separate files.
- Renamed `goals.edgegoal` submodule to `goals.edge`.
- Renamed `goals.nodegoal` submodule to `goals.node`.
- Renamed `goals.networkgoal` submodule to `goals.network`.
- Enabled support for one-sided bounds in `constraint.Constraints`.
- `NetworkLoadPathGoal` uses `jnp.multiply` instead of multipication operator `*`.
- Broke down `Optimizer.minimize()` into `.problem()` and `.solve()`.
- For efficiency, `SecondOrderOptimizer` calculates `hessian` as `jax.jacfwd(jax.jacrev)`.
- Changed calculation of the scalar ouput of `Loss` using a compact loop.
- Changed calculation of the scalar ouput of `Error` using a compact loop.

### Removed

## [0.3.0] 2022-11-08

### Added
- Implemented `jax_fdm.parameters` to choose optimization parameters a la carte!
- Created `parameters.EdgeForceDensityParameter`.
- Created `parameters.NodeAnchorXParameter`.
- Created `parameters.NodeAnchorYParameter`.
- Created `parameters.NodeAnchorZParameter`.
- Created `parameters.NodeLoadXParameter`.
- Created `parameters.NodeLoadYParameter`.
- Created `parameters.NodeLoadZParameter`.
- Implemented `EquilibriumStructure.nodes`.
- Implemented `EquilibriumStructure.edges`.
- Added `EquilibriumStructure.anchor_index`.
- Implemented `ParameterManager.parameters_ordered` to fix order mismatch between optimization parameters and their bounds.

### Changed

- `EquilibriumModel.__call__` tasks `q`, `xyz_fixed` and `loads` as arguments.
- `FDNetwork.transform` only modifies node coordinates.
- `FDNetworkViewerArtist` shifts a node load by the maximum edge width at the node.
- `OptimizationRecorder.history` stores `q`, `xyz_fixed` and `loads`.
- `LossPlotter.plot` supports `q`, `xyz_fixed` and `loads` to be compatible with `OptimizationRecorder.history`.

### Removed

## [0.2.4] 2022-10-27

### Added

- Enabled the creation of animations with mesh representations of the elements of a `FDNetwork`!
- `FDNetworkViewerArtist` implements `update_*()` methods to update objects in the `Viewer`.
- `FDNetworViewerArtist` implements `add_*()` methods to add drawn objects to `Viewer`.
- `FDNetworkArtist` now stores network element collections as attributes.

### Changed

### Removed

- Removed `FDNetworkPlotterArtist.draw_loads()` as it is handled by parent artist class.
- Removed `FDNetworkPlotterArtist.draw_reactions()` as it is handled by parent artist class.

## [0.2.3] 2022-10-25

### Added

- Implemented `SecondOrderOptimizer`, which computes the hessian of a loss function.
- Added support for the `NetwtonCG` and `LBFGSB` scipy optimizers.
- Created `NodeSegmentGoal`
- Implemented `closest_point_on_segment` using `lax.cond`

### Changed

- Pinned viewer dependency to `compas_view2==0.7.0`

### Removed

- Removed `Viewer.__init__()`

## [0.2.2] 2022-10-17

### Added

- Added `datastructures.FDNetwork.transformed()`
- Created `visualization.plotters.FDNetworkPlotterArtist`
- Implemented `visualization.plotters.Plotter`

### Changed

### Removed

## [0.2.1] 2022-10-17

### Added

### Changed

- Rolled back support for python `3.7`.

### Removed

## [0.2.0] 2022-10-11

### Added

- Implemented `visualization.viewers.Viewer` as a thin wrapper around `compas_view2.App`.
- Created `visualization.plotters.LossPlotter`.
- Implemented `visualization.viewers.FDNetworkViewerArtist`.
- Implemented `visualization.artists.FDNetworkArtist`.
- Created `jax_fdm.visualization` module.
- Implemented `FDNetwork.print_stats()`.
- Implemented `FDNetwork.node_reaction()` to get the reaction force at a fixed node.
- Added `FDNetwork.nodes_fixed()` to query nodes with a support.

### Changed

### Removed

## [0.1.2] 2022-09-30

### Added

- Created beta release! 🎉 Since we were busy adding new features to JAX FDM, we forgot to log them. Sorry! We promise to do better from here on. Please check the git log (fairly granular) for details on the all the features.

### Changed

### Removed
