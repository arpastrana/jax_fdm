from typing import Any

from compas_plotter import Plotter as CompasPlotter

from jax_fdm.visualization.plotters.camera import PlotterCamera
from jax_fdm.visualization.plotters.scene_objects import FDPlotterObject

__all__ = ["Plotter"]


class Plotter(CompasPlotter):
    """
    A 2D plotter for force density datastructures.

    Parameters
    ----------
    args :
        Positional arguments forwarded to `compas_plotter.plotter.Plotter`.
    camera :
        The view of the scene. Without one, the scene is drawn in plan.
    kwargs :
        Keyword arguments forwarded to `compas_plotter.plotter.Plotter`.

    Notes
    -----
    Only force density networks and meshes follow the camera. The depth effect
    and the perspective are applied when the plotter shows, saves, zooms or
    redraws. Objects stack in the order they are added.
    """

    def __init__(
        self,
        *args: Any,
        camera: PlotterCamera | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.camera = camera

    def depth_range(self) -> tuple[float, float]:
        """
        The depths of the farthest and the nearest point of the scene.

        Returns
        -------
        depth_range :
            The far and the near depth, both zero without datastructures.
        """
        camera = self.camera or PlotterCamera()
        points = self._scene_points()
        depth_range = camera.depth_range(points)

        return depth_range

    def view_points(self, points: list[list[float]]) -> list[list[float]]:
        """
        Map world points to screen x, screen y and depth, as the camera sees them.

        Parameters
        ----------
        points :
            The points in world coordinates.

        Returns
        -------
        view_xyz :
            The screen x, the screen y and the depth of every point.

        Notes
        -----
        A camera that misses its distance or its target is fitted to the scene
        as it is when this is called.
        """
        camera = self.camera
        if camera is None:
            return points
        scene_points = self._scene_points()
        camera.fit_points(scene_points)
        view_xyz = camera.view_points(points)

        return view_xyz

    def zoom_extents(self, padding: float | None = None) -> None:
        """
        Zoom the view to the extents of all the objects, as the camera sees them.

        Parameters
        ----------
        padding :
            The extra space around the objects, in data units.
        """
        self._resolve_view()
        super().zoom_extents(padding)

    def show(self) -> None:
        """
        Display the plot in an interactive window.
        """
        self._redraw_view()
        super().show()

    def save(self, filepath: str, **kwargs: Any) -> None:
        """
        Save the plot to an image file.

        Parameters
        ----------
        filepath :
            The path of the output file.
        kwargs :
            Keyword arguments forwarded to `matplotlib.pyplot.savefig`.
        """
        self._redraw_view()
        super().save(filepath, **kwargs)

    def redraw(self, pause: float | None = None) -> None:
        """
        Redraw all objects and refresh the canvas.

        Parameters
        ----------
        pause :
            The seconds to pause after redrawing, if any.
        """
        self._resolve_view()
        super().redraw(pause)

    def _redraw_view(self) -> None:
        """
        Redraw the objects that follow the camera, so they show it as it is.
        """
        if self.camera is None:
            return
        self._resolve_view()
        for sceneobject in self._view_objects():
            sceneobject.redraw()

    def _resolve_view(self) -> None:
        """
        Fit the camera to the scene and give the depth range to the objects.
        """
        depth_range = (0.0, 0.0)
        camera = self.camera
        if camera is not None:
            points = self._scene_points()
            camera.fit_points(points)
            depth_range = camera.depth_range(points)
        for sceneobject in self._view_objects():
            sceneobject.depth_range = depth_range

    def _scene_points(self) -> list[list[float]]:
        """
        The world coordinates of the points of the objects that follow the camera.
        """
        points = []
        for sceneobject in self._view_objects():
            points += sceneobject.world_points()

        return points

    def _view_objects(self) -> list[FDPlotterObject]:
        """
        The objects that follow the camera.
        """
        sceneobjects = self.sceneobjects
        objects = [obj for obj in sceneobjects if isinstance(obj, FDPlotterObject)]

        return objects
