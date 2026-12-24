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
    is applied when the plotter shows, saves or redraws. Objects stack in the
    order they are added.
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
        depths = []
        for sceneobject in self._view_objects():
            depths += sceneobject.view_depths()
        if not depths:
            return (0.0, 0.0)
        depth_range = (min(depths), max(depths))

        return depth_range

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
        self._apply_depth()
        super().redraw(pause)

    def _redraw_view(self) -> None:
        """
        Redraw the objects that follow the camera, so they show it as it is.
        """
        if self.camera is None:
            return
        self._apply_depth()
        for sceneobject in self._view_objects():
            sceneobject.redraw()

    def _apply_depth(self) -> None:
        """
        Give the depth range of the scene to the objects that follow the camera.
        """
        depth_range = (0.0, 0.0)
        if self.camera is not None:
            depth_range = self.depth_range()
        for sceneobject in self._view_objects():
            sceneobject.depth_range = depth_range

    def _view_objects(self) -> list[FDPlotterObject]:
        """
        The objects that follow the camera.
        """
        sceneobjects = self.sceneobjects
        objects = [obj for obj in sceneobjects if isinstance(obj, FDPlotterObject)]

        return objects
