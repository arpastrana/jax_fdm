from dataclasses import KW_ONLY
from dataclasses import dataclass
from math import asin
from math import atan2
from math import degrees
from math import hypot
from math import radians
from math import sin
from typing import Self

import numpy as np

from compas.geometry import Point
from compas.geometry import Rotation
from compas.geometry import Transformation
from compas.geometry import Vector
from compas.geometry import subtract_vectors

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
    fov :
        The field of view of the eye, in degrees. At zero, the view is parallel.
    distance :
        The distance from the eye to its target. Without one, the plotter fills
        in the distance where the scene fills the field of view.
    target :
        The point the eye looks at. Without one, the plotter fills in the center
        of the scene.
    depth_fade :
        How much the farthest element fades into the background, from 0 to 1.
    depth_thin :
        How much the farthest element shrinks, from 0 to 1.

    Notes
    -----
    Fading and thinning grow linearly from the nearest point of the scene to
    the farthest. Thinning also shrinks edge widths that encode forces.

    A field of view turns the perspective on, and only the perspective reads
    the distance and the target. Elements at the depth of the target keep
    their size, nearer ones grow and farther ones shrink. Points at the eye
    or behind it are not clipped.

    The plotter fills in a missing distance and a missing target once, the
    first time it draws, and they stay on the camera. Set them back to nothing
    to fit the scene again.
    """

    azimuth: float = 0.0
    elevation: float = 90.0
    fov: float = 0.0
    distance: float | None = None
    target: Point | list[float] | None = None
    _: KW_ONLY
    depth_fade: float = 0.0
    depth_thin: float = 0.0

    @classmethod
    def from_position_and_target(
        cls,
        position: Point | Vector | list[float],
        target: Point | Vector | list[float],
        fov: float = 0.0,
        depth_fade: float = 0.0,
        depth_thin: float = 0.0,
    ) -> Self:
        """
        Build a camera from where the eye stands and the point it looks at.

        Parameters
        ----------
        position :
            The point where the eye stands.
        target :
            The point the eye looks at.
        fov :
            The field of view of the eye, in degrees.
        depth_fade :
            How much the farthest element fades into the background, from 0 to 1.
        depth_thin :
            How much the farthest element shrinks, from 0 to 1.

        Returns
        -------
        camera :
            The camera that looks at the target from the position.

        Notes
        -----
        The eye stays upright. Straight above the target, the azimuth is zero.
        """
        x, y, z = subtract_vectors(position, target)
        distance = hypot(x, y, z)
        reach = hypot(x, y)

        azimuth = degrees(atan2(x, -y)) if reach else 0.0
        elevation = degrees(asin(z / distance))

        camera = cls(
            azimuth=azimuth,
            elevation=elevation,
            fov=fov,
            distance=distance,
            target=list(target),
            depth_fade=depth_fade,
            depth_thin=depth_thin,
        )

        return camera

    def viewworld(self) -> Transformation:
        """
        The rotation from world coordinates to screen x, screen y and depth.

        Returns
        -------
        view :
            The parallel view of the camera, without its perspective.
        """
        tilt = Rotation.from_axis_and_angle(
            [1.0, 0.0, 0.0],
            radians(self.elevation - 90.0),
        )
        spin = Rotation.from_axis_and_angle([0.0, 0.0, 1.0], radians(-self.azimuth))
        view = tilt * spin

        return view

    def fit_points(self, points: list[list[float]]) -> None:
        """
        Fill in the target and the distance that the camera is missing.

        Parameters
        ----------
        points :
            The points of the scene in world coordinates.

        Notes
        -----
        A missing target becomes the center of the bounding box of the points. A
        missing distance becomes the one where the sphere around the points fills
        the field of view. The values the camera already has are kept, and so is
        a camera without a field of view.
        """
        is_fitted = self.target is not None and self.distance is not None
        if not self.fov or is_fitted or len(points) == 0:
            return
        xyz = np.asarray(points, dtype=float).reshape(-1, 3)

        if self.target is None:
            center = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
            self.target = center.tolist()

        if self.distance is None:
            target = np.asarray(self.target, dtype=float)
            radius = np.linalg.norm(xyz - target, axis=1).max()
            if radius:
                self.distance = float(radius / sin(0.5 * radians(self.fov)))

    def depth_range(self, points: list[list[float]]) -> tuple[float, float]:
        """
        The depths of the farthest and the nearest of the points of a scene.

        Parameters
        ----------
        points :
            The points of the scene in world coordinates.

        Returns
        -------
        depth_range :
            The far and the near depth, both zero without points.
        """
        depths = [depth for _, _, depth in self.view_points(points)]
        if not depths:
            return (0.0, 0.0)
        depth_range = (min(depths), max(depths))

        return depth_range

    def view_points(self, points: list[list[float]]) -> list[list[float]]:
        """
        Map world points to screen x, screen y and depth toward the viewer.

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
        The perspective scales screen x and screen y about the target. The
        depth is left alone, so it stays linear in world coordinates. The view
        is parallel while the camera misses its distance or its target.
        """
        rotation = np.asarray(self.viewworld().matrix)[:3, :3]
        xyz = np.asarray(points, dtype=float).reshape(-1, 3) @ rotation.T

        if self.fov and self.distance and self.target is not None:
            target = rotation @ np.asarray(self.target, dtype=float)
            scales = 1.0 - (xyz[:, 2:] - target[2]) / self.distance
            xyz[:, :2] = target[:2] + (xyz[:, :2] - target[:2]) / scales

        view_xyz = xyz.tolist()

        return view_xyz
