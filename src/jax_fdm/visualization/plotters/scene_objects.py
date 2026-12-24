from collections.abc import Callable
from math import hypot
from typing import Any
from typing import TypeVar

import matplotlib.colors as mcolors
from compas_plotter.scene import GraphObject
from compas_plotter.scene import MeshObject
from compas_plotter.scene import PlotterSceneObject
from compas_plotter.scene.plotterobject import to_color
from matplotlib.collections import LineCollection
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from matplotlib.patches import FancyArrow
from matplotlib.patches import Polygon
from matplotlib.text import Text

from compas.colors import Color
from compas.geometry import add_vectors
from compas.geometry import centroid_points
from compas.geometry import midpoint_point_point
from compas.geometry import subtract_vectors
from compas.geometry import transform_points
from compas.scene import register
from jax_fdm.datastructures import FDMesh
from jax_fdm.datastructures import FDNetwork
from jax_fdm.visualization.plotters.camera import PlotterCamera
from jax_fdm.visualization.style import COLOR_LOAD
from jax_fdm.visualization.style import LOAD_SCALE
from jax_fdm.visualization.style import LOAD_TOL
from jax_fdm.visualization.style import REACTION_SCALE
from jax_fdm.visualization.style import REACTION_TOL
from jax_fdm.visualization.style import EdgeColorSpec
from jax_fdm.visualization.style import EdgeWidthSpec
from jax_fdm.visualization.style import FaceColorSpec
from jax_fdm.visualization.style import PointColorSpec
from jax_fdm.visualization.style import PointSizeSpec
from jax_fdm.visualization.style import edge_colors
from jax_fdm.visualization.style import edge_widths
from jax_fdm.visualization.style import load_arrows
from jax_fdm.visualization.style import point_colors
from jax_fdm.visualization.style import reaction_arrows
from jax_fdm.visualization.style import reaction_color_default

__all__ = [
    "FDPlotterObject",
    "FDNetworkPlotterObject",
    "FDMeshPlotterObject",
    "register_plotter_scene_objects",
]


# 2D display defaults: widths in points, arrow parts as fractions of the arrow length
EDGE_WIDTH_2D = (0.5, 5.0)
ARROW_BODYWIDTH_2D = 0.024
ARROW_HEADPORTION_2D = 0.2
ARROW_HEADWIDTH_2D = 0.08

# an edge, a point, a face or an arrow, whatever a drawing pass sorts
SceneElement = TypeVar("SceneElement")


class FDPlotterObject(PlotterSceneObject):
    """
    A scene object that draws a force density datastructure in a plotter.

    The styling and the arrows are resolved every draw, so a redraw picks up
    changes to the datastructure. With a camera, the elements are drawn far to
    near, faded and thinned by their depth.

    Subclasses name the points in their own vocabulary: nodes on a network,
    vertices on a mesh. The point markers are drawn for every point, whatever
    the selection.
    """

    # the resolved point colors, a property of each subclass
    point_color: dict[int, Color]

    # provided by the compas_plotter drawables
    edgetext: dict[tuple[int, int], str]
    _text: Callable[..., Text]

    def __init__(
        self,
        item: FDNetwork | FDMesh | None = None,
        points: list[int] | None = None,
        edges: list[tuple[int, int]] | None = None,
        pointcolor: PointColorSpec = None,
        edgecolor: EdgeColorSpec = None,
        edgewidth: EdgeWidthSpec = None,
        loadcolor: Color | None = None,
        loadscale: float | None = None,
        loadtol: float | None = None,
        reactioncolor: Color | None = None,
        reactionscale: float | None = None,
        reactiontol: float | None = None,
        show_edges: bool = True,
        show_loads: bool = True,
        show_reactions: bool = True,
        show_supports: bool = True,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("sceneobject_type", None)
        super().__init__(item=item, **kwargs)

        assert item is not None
        self.datastructure: FDNetwork | FDMesh = item

        self.points: list[int] = (
            list(points) if points is not None else list(self.point_keys())
        )
        self.edges: list[tuple[int, int]] = (
            list(edges) if edges is not None else list(self.datastructure.edges())
        )

        # The point-edge adjacency is cached once at construction
        self.adjacency = {point: list(self.point_edges(point)) for point in self.points}

        self.pointcolor_spec = pointcolor
        self.edgecolor_spec = edgecolor
        self.edgewidth_spec = edgewidth if edgewidth is not None else EDGE_WIDTH_2D
        self.show_supports = show_supports if show_supports is not None else True

        self.load_color = to_color(loadcolor) or COLOR_LOAD
        self.load_scale = loadscale or LOAD_SCALE
        self.load_tol = loadtol or LOAD_TOL

        self.reaction_color = to_color(reactioncolor) or reaction_color_default(
            edgecolor,
        )
        self.reaction_scale = reactionscale or REACTION_SCALE
        self.reaction_tol = reactiontol or REACTION_TOL

        self.show_loads = show_loads if show_loads is not None else True
        self.show_reactions = show_reactions if show_reactions is not None else True

        self.show_edges = show_edges if show_edges is not None else True

        # the depth settings of the camera and the scene, resolved every draw
        self.depth_fade = 0.0
        self.depth_thin = 0.0
        self.depth_range = (0.0, 0.0)

    # ==========================================================================
    # Point vocabulary
    # ==========================================================================

    def point_keys(self) -> list[int]:
        raise NotImplementedError

    def point_coordinates(self, key: int) -> list[float]:
        raise NotImplementedError

    def point_load(self, key: int) -> list[float]:
        raise NotImplementedError

    def point_reaction(self, key: int) -> list[float]:
        raise NotImplementedError

    def point_edges(self, key: int) -> list[tuple[int, int]]:
        raise NotImplementedError

    def point_is_support(self, key: int) -> bool:
        raise NotImplementedError

    def point_labels(self) -> dict[int, str]:
        raise NotImplementedError

    def are_points_shown(self) -> bool:
        raise NotImplementedError

    def point_marker_radius(self) -> float:
        """
        The radius of the point markers in data units, for the arrow clearance.

        Zero when the markers are hidden, so the arrows touch the bare points.
        """
        raise NotImplementedError

    # ==========================================================================
    # Style
    # ==========================================================================

    def resolve_style(self) -> None:
        """
        Derive the edge widths and the edge and point colors from the datastructure.
        """
        datastructure = self.datastructure

        self.edge_width = edge_widths(datastructure, self.edges, self.edgewidth_spec)
        self.edgecolor = edge_colors(datastructure, self.edges, self.edgecolor_spec)

        supports = []
        if self.show_supports:
            supports = [point for point in self.points if self.point_is_support(point)]

        colors = point_colors(
            self.points,
            supports,
            self.pointcolor_spec,
            default=Color.white(),
        )
        self.point_color = colors

    # ==========================================================================
    # View
    # ==========================================================================

    @property
    def camera(self) -> PlotterCamera | None:
        """
        The camera of the plotter, if there is one.
        """
        return getattr(self.plotter, "camera", None)

    def view_points(self, points: list[list[float]]) -> list[list[float]]:
        """
        Map points of the datastructure to screen x, screen y and depth.
        """
        transformation = self.worldtransformation
        camera = self.camera
        if camera is not None:
            transformation = camera.viewworld() * transformation

        return transform_points(points, transformation)  # pyright: ignore[reportReturnType]

    def view_vectors(
        self,
        origins: list[list[float]],
        vectors: list[list[float]],
    ) -> list[list[float]]:
        """
        Map vectors at points of the datastructure to their extents in the view.
        """
        tips = [add_vectors(origin, vector) for origin, vector in zip(origins, vectors)]
        origins = self.view_points(origins)
        tips = self.view_points(tips)
        extents = [subtract_vectors(tip, xyz) for tip, xyz in zip(tips, origins)]
        # under a camera, an arrow is sized by what shows of it on screen
        if self.camera is not None:
            extents = [[x, y, 0.0] for x, y, _ in extents]

        return extents

    def view_xyz(self) -> dict[int, list[float]]:
        """
        The screen x, screen y and depth of every point of the datastructure.
        """
        points = list(self.point_keys())
        xyz = [self.point_coordinates(point) for point in points]
        xyz = self.view_points(xyz)
        view_xyz = dict(zip(points, xyz))

        return view_xyz

    def viewdata(self) -> list[list[float]]:
        """
        The 2D extents of the points and the arrows, for the plotter zoom.
        """
        points = [self.point_coordinates(point) for point in self.points]
        data = [xyz[:2] for xyz in self.view_points(points)]

        categories = []
        if self.show_loads:
            categories.append(self._load_arrow_data())
        if self.show_reactions:
            categories.append(self._reaction_arrow_data())

        for anchors, vectors in categories:
            for anchor, vector in zip(anchors, vectors):
                data.append([anchor[0], anchor[1]])
                data.append([anchor[0] + vector[0], anchor[1] + vector[1]])

        return data

    def view_depths(self) -> list[float]:
        """
        The depth of every point.
        """
        depths = [xyz[2] for xyz in self.view_xyz().values()]

        return depths

    # ==========================================================================
    # Depth
    # ==========================================================================

    def resolve_depth(self) -> None:
        """
        Read the depth settings of the camera and the depth range of the scene.

        Without a camera all are zero, which leaves every element as it is.
        """
        camera = self.camera
        if camera is None:
            self.depth_fade = 0.0
            self.depth_thin = 0.0
            self.depth_range = (0.0, 0.0)
            return

        self.depth_fade = camera.depth_fade
        self.depth_thin = camera.depth_thin
        self.depth_range = self.plotter.depth_range()  # pyright: ignore[reportAttributeAccessIssue]

    def depth_ratio(self, depth: float) -> float:
        """
        Rate a depth from 0 at the nearest point of the scene to 1 at the farthest.
        """
        depth_far, depth_near = self.depth_range
        if depth_near <= depth_far:
            return 0.0
        ratio = (depth_near - depth) / (depth_near - depth_far)

        return min(max(ratio, 0.0), 1.0)

    def sort_depth(
        self,
        elements: list[SceneElement],
        depths: list[float],
    ) -> list[tuple[SceneElement, float]]:
        """
        Sort elements from the farthest to the nearest, each with its depth ratio.

        Elements at the same depth keep their order.
        """
        ratios = [self.depth_ratio(depth) for depth in depths]
        pairs = zip(elements, ratios)
        elements_sorted = sorted(pairs, key=lambda pair: pair[1], reverse=True)

        return elements_sorted

    def fade_color(self, color: Color, ratio: float) -> tuple[float, float, float]:
        """
        Blend a color into the plotter background by its depth ratio.
        """
        fade = self.depth_fade * ratio
        red, green, blue, alpha = mcolors.to_rgba(self.plotter.bgcolor)

        if not alpha:
            red, green, blue = 1.0, 1.0, 1.0
        faded = (
            color.r + fade * (red - color.r),
            color.g + fade * (green - color.g),
            color.b + fade * (blue - color.b),
        )

        return faded

    def thin_size(self, size: float, ratio: float) -> float:
        """
        Shrink a width or a radius by its depth ratio.
        """
        return size * (1.0 - self.depth_thin * ratio)

    # ==========================================================================
    # Draw
    # ==========================================================================

    def draw(self) -> list[Any]:
        """
        Draw the datastructure and its load and reaction arrows.
        """
        self.resolve_style()
        self.resolve_depth()
        view_xyz = self.view_xyz()

        self._draw_faces(view_xyz)
        if self.show_edges:
            self._draw_edges(view_xyz)
        if self.are_points_shown():
            self._draw_points(view_xyz)
        self._draw_labels(view_xyz)

        if self.show_loads:
            anchors, vectors = self._load_arrow_data()
            self._draw_arrows(anchors, vectors, self.load_color)

        if self.show_reactions:
            anchors, vectors = self._reaction_arrow_data()
            self._draw_arrows(anchors, vectors, self.reaction_color)

        return self._mpl_objects

    def _draw_faces(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Draw nothing, since only a mesh has faces.
        """

    def _draw_edges(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Draw the edge selection with its force density styling.
        """
        depths = [0.5 * (view_xyz[u][2] + view_xyz[v][2]) for u, v in self.edges]

        lines, colors, widths = [], [], []
        for edge, ratio in self.sort_depth(self.edges, depths):
            u, v = edge
            lines.append([view_xyz[u][:2], view_xyz[v][:2]])
            colors.append(self.fade_color(self.edgecolor[edge], ratio))
            widths.append(self.thin_size(self.edge_width[edge], ratio))

        collection = LineCollection(
            lines,
            linewidths=widths,
            colors=colors,
            zorder=self.zorder + 10,
        )
        self.axes.add_collection(collection)
        self._mpl_objects.append(collection)

    def _draw_points(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Draw the marker of every point of the datastructure.
        """
        points = list(view_xyz)
        depths = [view_xyz[point][2] for point in points]
        colors = self.point_color
        radius = self.point_marker_radius()

        circles = []
        for point, ratio in self.sort_depth(points, depths):
            x, y = view_xyz[point][:2]
            circle = Circle(
                (x, y),
                radius=self.thin_size(radius, ratio),
                facecolor=self.fade_color(colors[point], ratio),
                edgecolor=self.fade_color(Color.black(), ratio),
                lw=0.3,
            )
            circles.append(circle)

        collection = PatchCollection(
            circles,
            match_original=True,
            zorder=self.zorder + 20,
        )
        self.axes.add_collection(collection)
        self._mpl_objects.append(collection)

    def _draw_labels(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Write the labels of the points and the edges.
        """
        colors = self.point_color
        for point, text in self.point_labels().items():
            color = Color.black() if colors[point].is_light else Color.white()
            self._draw_label(view_xyz[point], text, color, is_boxed=False)

        for (u, v), text in self.edgetext.items():
            xyz = midpoint_point_point(view_xyz[u], view_xyz[v])
            self._draw_label(xyz, text, Color.black(), is_boxed=True)

    def _draw_label(
        self,
        xyz: list[float],
        text: str,
        color: Color,
        is_boxed: bool,
    ) -> None:
        """
        Write one label at a screen position, faded by its depth.
        """
        ratio = self.depth_ratio(xyz[2])
        ink = self.fade_color(color, ratio)
        label = self._text(xyz[0], xyz[1], text, ink, boxed=is_boxed)
        box = label.get_bbox_patch()
        if box is not None:
            box.set_facecolor(self.fade_color(Color.white(), ratio))

        self._mpl_objects.append(label)

    def _draw_arrows(
        self,
        anchors: list[list[float]],
        vectors: list[list[float]],
        color: Color,
    ) -> None:
        """
        Batch one arrow category into a single matplotlib collection.
        """
        arrows = list(zip(anchors, vectors))
        depths = [anchor[2] for anchor in anchors]

        patches, colors = [], []
        for (anchor, vector), ratio in self.sort_depth(arrows, depths):
            dx, dy = vector[0], vector[1]
            length = hypot(dx, dy)
            if not length:
                continue

            patch = FancyArrow(
                anchor[0],
                anchor[1],
                dx,
                dy,
                width=self.thin_size(ARROW_BODYWIDTH_2D * length, ratio),
                head_length=ARROW_HEADPORTION_2D * length,
                head_width=self.thin_size(ARROW_HEADWIDTH_2D * length, ratio),
                length_includes_head=True,
                lw=0.0,
            )
            patches.append(patch)
            colors.append(self.fade_color(color, ratio))
        if not patches:
            return

        collection = PatchCollection(
            patches,
            facecolor=colors,
            edgecolor="none",
            zorder=5000,
        )
        self.axes.add_collection(collection)
        self._mpl_objects.append(collection)

    def _load_arrow_data(self) -> tuple[list[list[float]], list[list[float]]]:
        """
        The screen anchor and vector of the load arrow at every point.

        The arrows clear the point markers by their radius.
        """
        origins = [self.point_coordinates(point) for point in self.points]
        loads = [self.point_load(point) for point in self.points]
        clearances = [self.point_marker_radius()] * len(origins)

        loads = self.view_vectors(origins, loads)
        origins = self.view_points(origins)

        return load_arrows(origins, loads, clearances, self.load_scale, self.load_tol)

    def _reaction_arrow_data(self) -> tuple[list[list[float]], list[list[float]]]:
        """
        The screen anchor and vector of the reaction arrow at every connected point.

        The arrows clear the point markers by their radius.
        """
        points = [point for point in self.points if self.adjacency[point]]
        origins = [self.point_coordinates(point) for point in points]
        reactions = [self.point_reaction(point) for point in points]
        forces = [
            [self.datastructure.edge_force(edge) for edge in self.adjacency[point]]
            for point in points
        ]
        clearances = [self.point_marker_radius()] * len(origins)

        reactions = self.view_vectors(origins, reactions)
        origins = self.view_points(origins)

        return reaction_arrows(
            origins,
            reactions,
            forces,
            self.reaction_scale,
            self.reaction_tol,
            clearances=clearances,
        )


class FDNetworkPlotterObject(FDPlotterObject, GraphObject):
    """
    A scene object that draws a force density network in a plotter.

    The network points are filtered with the ``nodes`` keyword argument and
    styled with ``nodecolor``, ``nodesize`` and ``show_nodes``, matching the
    datastructure vocabulary.
    """

    # Narrows the datastructure type
    datastructure: FDNetwork

    def __init__(
        self,
        item: FDNetwork | None = None,
        nodes: list[int] | None = None,
        nodecolor: PointColorSpec = None,
        nodesize: PointSizeSpec = None,
        show_nodes: bool | None = None,
        **kwargs: Any,
    ) -> None:
        points = kwargs.pop("points", None)
        pointcolor = kwargs.pop("pointcolor", None)
        pointsize = kwargs.pop("pointsize", None)
        show_points = kwargs.pop("show_points", None)

        size = nodesize if nodesize is not None else pointsize
        if size is not None:
            kwargs["nodesize"] = size

        is_shown = show_nodes if show_nodes is not None else show_points
        kwargs["show_nodes"] = bool(is_shown)

        super().__init__(
            item=item,
            points=nodes if nodes is not None else points,
            pointcolor=nodecolor if nodecolor is not None else pointcolor,
            **kwargs,
        )

    def point_keys(self) -> list[int]:
        return self.datastructure.nodes()  # pyright: ignore[reportReturnType]

    def point_coordinates(self, key: int) -> list[float]:
        return self.datastructure.node_coordinates(key)

    def point_load(self, key: int) -> list[float]:
        return self.datastructure.node_load(key)  # pyright: ignore[reportReturnType]

    def point_reaction(self, key: int) -> list[float]:
        return self.datastructure.node_reaction(key)

    def point_edges(self, key: int) -> list[tuple[int, int]]:
        return self.datastructure.node_edges(key)

    def point_is_support(self, key: int) -> bool:
        return self.datastructure.is_node_support(key)

    def point_labels(self) -> dict[int, str]:
        return self.nodetext

    def are_points_shown(self) -> bool:
        return bool(self.show_nodes)

    @property
    def point_color(self) -> dict[int, Color]:
        return self.nodecolor

    @point_color.setter
    def point_color(self, colors: dict[int, Color]) -> None:
        self.nodecolor = colors

    def point_marker_radius(self) -> float:
        if not self.show_nodes:
            return 0.0
        return self._node_radius()


class FDMeshPlotterObject(FDPlotterObject, MeshObject):
    """
    A scene object that draws a force density mesh in a plotter.

    On top of the shared edge/load/reaction categories, the mesh faces are
    drawn below the edges and take ``facecolor`` (one color for the whole
    mesh or a per-face map).

    The mesh points are filtered with the ``vertices`` keyword argument and
    styled with ``vertexcolor``, ``vertexsize`` and ``show_vertices``,
    matching the datastructure vocabulary.
    """

    # Narrows the datastructure type
    datastructure: FDMesh

    def __init__(
        self,
        item: FDMesh | None = None,
        vertices: list[int] | None = None,
        vertexcolor: PointColorSpec = None,
        vertexsize: PointSizeSpec = None,
        show_vertices: bool | None = None,
        facecolor: FaceColorSpec = None,
        **kwargs: Any,
    ) -> None:
        points = kwargs.pop("points", None)
        pointcolor = kwargs.pop("pointcolor", None)
        pointsize = kwargs.pop("pointsize", None)
        show_points = kwargs.pop("show_points", None)

        size = vertexsize if vertexsize is not None else pointsize
        if size is not None:
            kwargs["vertexsize"] = size

        if facecolor is not None:
            kwargs["facecolor"] = facecolor

        is_shown = show_vertices if show_vertices is not None else show_points
        kwargs["show_vertices"] = bool(is_shown)

        super().__init__(
            item=item,
            points=vertices if vertices is not None else points,
            pointcolor=vertexcolor if vertexcolor is not None else pointcolor,
            **kwargs,
        )

    def point_keys(self) -> list[int]:
        return self.datastructure.vertices()  # pyright: ignore[reportReturnType]

    def point_coordinates(self, key: int) -> list[float]:
        return self.datastructure.vertex_coordinates(key)

    def point_load(self, key: int) -> list[float]:
        return self.datastructure.vertex_load(key)  # pyright: ignore[reportReturnType]

    def point_reaction(self, key: int) -> list[float]:
        return self.datastructure.vertex_reaction(key)

    def point_edges(self, key: int) -> list[tuple[int, int]]:
        return self.datastructure.vertex_edges(key)

    def point_is_support(self, key: int) -> bool:
        return self.datastructure.is_vertex_support(key)

    def point_labels(self) -> dict[int, str]:
        return self.vertextext

    def are_points_shown(self) -> bool:
        return bool(self.show_vertices)

    @property
    def point_color(self) -> dict[int, Color]:
        return self.vertexcolor

    @point_color.setter
    def point_color(self, colors: dict[int, Color]) -> None:
        self.vertexcolor = colors

    def point_marker_radius(self) -> float:
        if not self.show_vertices:
            return 0.0
        return self.vertexsize / self.plotter.dpi

    def _draw_faces(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Draw the faces, sorted by the depth of their centroids.
        """
        if not self.show_faces:
            return

        faces = list(self.datastructure.faces())
        corners = {face: self._face_corners(face, view_xyz) for face in faces}
        depths = [centroid_points(corners[face])[2] for face in faces]

        facecolor: dict[int, Color] = self.facecolor  # pyright: ignore[reportAssignmentType]

        patches, colors = [], []
        for face, ratio in self.sort_depth(faces, depths):
            outline = [xyz[:2] for xyz in corners[face]]
            patches.append(Polygon(outline, closed=True))
            colors.append(self.fade_color(facecolor[face], ratio))

        collection = PatchCollection(
            patches,
            facecolor=colors,
            edgecolor="none",
            zorder=self.zorder,
        )
        self.axes.add_collection(collection)
        self._mpl_objects.append(collection)

    def _draw_labels(self, view_xyz: dict[int, list[float]]) -> None:
        """
        Write the labels of the vertices, the edges and the faces.
        """
        super()._draw_labels(view_xyz)

        for face, text in self.facetext.items():
            xyz = centroid_points(self._face_corners(face, view_xyz))
            self._draw_label(xyz, text, Color.black(), is_boxed=True)

    def _face_corners(
        self,
        face: int,
        view_xyz: dict[int, list[float]],
    ) -> list[list[float]]:
        """
        The screen position of every vertex of a face.
        """
        vertices = self.datastructure.face_vertices(face)
        corners = [view_xyz[vertex] for vertex in vertices]

        return corners


def register_plotter_scene_objects() -> None:
    """
    Register the force density scene objects to the Plotter context.
    """
    register(FDNetwork, FDNetworkPlotterObject, context="Plotter")
    register(FDMesh, FDMeshPlotterObject, context="Plotter")
