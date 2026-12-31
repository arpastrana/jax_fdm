from dataclasses import KW_ONLY
from dataclasses import dataclass
from math import radians

from compas.geometry import Rotation
from compas.geometry import Transformation

__all__ = ["PlotterCamera"]


@dataclass
class PlotterCamera:
    """
    The view of a plotter.

    Parameters
    ----------
    azimuth :
        The angle of the view around the vertical axis, in degrees.
    elevation :
        The angle of the view above the ground, in degrees. At 90, the view is
        in plan.
    depth_fade :
        How much the farthest element fades into the background, from 0 to 1.
    depth_thin :
        How much the farthest element shrinks, from 0 to 1.

    Notes
    -----
    The view is parallel. Fading and thinning grow linearly from the nearest
    point of the scene to the farthest. Thinning also shrinks edge widths that
    encode forces.
    """

    azimuth: float = 0.0
    elevation: float = 90.0
    _: KW_ONLY
    depth_fade: float = 0.0
    depth_thin: float = 0.0

    def viewworld(self) -> Transformation:
        """
        The rotation from world coordinates to screen x, screen y and depth.

        Returns
        -------
        view :
            The map to screen coordinates, with the depth toward the viewer.
        """
        tilt = Rotation.from_axis_and_angle(
            [1.0, 0.0, 0.0],
            radians(self.elevation - 90.0),
        )
        spin = Rotation.from_axis_and_angle([0.0, 0.0, 1.0], radians(-self.azimuth))
        view = tilt * spin

        return view
