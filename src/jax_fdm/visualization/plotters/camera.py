from dataclasses import dataclass
from dataclasses import field

from compas.geometry import Transformation

__all__ = ["PlotterCamera"]


@dataclass
class PlotterCamera:
    """
    The view of a plotter.

    Parameters
    ----------
    transformation :
        The map from world coordinates to screen x, screen y and depth toward
        the viewer. The identity is the plan view.
    depth_fade :
        How much the farthest element fades into the background, from 0 to 1.
    depth_thin :
        How much the farthest element shrinks, from 0 to 1.

    Notes
    -----
    Fading and thinning grow linearly from the nearest point of the scene to
    the farthest. Thinning also shrinks edge widths that encode forces.
    """

    transformation: Transformation = field(default_factory=Transformation)
    depth_fade: float = 0.0
    depth_thin: float = 0.0

    def viewworld(self) -> Transformation:
        """
        The transformation from world coordinates to screen coordinates.
        """
        return self.transformation
