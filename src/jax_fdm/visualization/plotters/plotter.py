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
    Only force density networks and meshes follow the camera.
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
        for sceneobject in self.sceneobjects:
            if isinstance(sceneobject, FDPlotterObject):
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

    def _redraw_view(self) -> None:
        """
        Redraw the objects so they show the current camera and depth range.
        """
        if self.camera is None:
            return
        for sceneobject in self.sceneobjects:
            sceneobject.redraw()
