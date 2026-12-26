"""Sensor frames use +X forward, +Y left and +Z up. All lengths are metres."""

from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


@dataclass(frozen=True, eq=False)
class Pose:
    """Rigid transform from a local frame to its parent."""

    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def __post_init__(self):
        t = np.array(self.translation, dtype=float)
        r = np.array(self.rotation, dtype=float)
        if t.shape != (3,) or not np.isfinite(t).all():
            raise ValueError("translation must contain three finite values")
        if (
            r.shape != (3, 3)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1.0, atol=1e-5)
        ):
            raise ValueError("rotation must be a proper 3x3 rotation matrix")
        t.flags.writeable = r.flags.writeable = False
        object.__setattr__(self, "translation", t)
        object.__setattr__(self, "rotation", r)

    @classmethod
    def from_rpy(cls, xyz=(0, 0, 0), rpy_deg=(0, 0, 0)):
        """Roll, pitch, yaw in degrees, applied as Rz @ Ry @ Rx."""
        a, b, c = np.radians(rpy_deg)
        ca, cb, cc = np.cos([a, b, c])
        sa, sb, sc = np.sin([a, b, c])
        rx = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
        ry = np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
        rz = np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]])
        return cls(xyz, rz @ ry @ rx)

    def compose(self, child: "Pose") -> "Pose":
        return Pose(
            self.rotation @ child.translation + self.translation,
            self.rotation @ child.rotation,
        )

    def transform(self, points: np.ndarray) -> np.ndarray:
        return points @ self.rotation.T + self.translation


def _unit(vectors):
    directions = (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(
        np.float32
    )
    directions.flags.writeable = False
    return directions


@dataclass(frozen=True)
class DepthCamera:
    width: int = 160
    height: int = 90
    fx: float = 80.0
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None

    def __post_init__(self):
        for key, default in (
            ("fy", self.fx),
            ("cx", self.width / 2),
            ("cy", self.height / 2),
        ):
            if getattr(self, key) is None:
                object.__setattr__(self, key, default)
        if not all(isinstance(n, int) and n > 0 for n in (self.width, self.height)):
            raise ValueError("width and height must be positive integers")
        if (
            not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all()
            or min(self.fx, self.fy) <= 0
        ):
            raise ValueError("invalid intrinsics")

    @cached_property
    def directions(self):
        v, u = np.indices((self.height, self.width), dtype=float)
        return _unit(
            np.stack(
                (np.ones_like(u), (self.cx - u) / self.fx, (self.cy - v) / self.fy),
                axis=-1,
            )
        )


@dataclass(frozen=True)
class RotatingLidar:
    channels: int = 16
    h_res: float = 1.0
    v_range: tuple[float, float] = (-15.0, 15.0)

    def __post_init__(self):
        low, high = self.v_range
        if (
            not isinstance(self.channels, int)
            or self.channels < 1
            or not 0 < self.h_res <= 360
        ):
            raise ValueError("invalid LiDAR sampling")
        if not -90 <= low <= high <= 90:
            raise ValueError("expected -90 <= low <= high <= 90 degrees")
        object.__setattr__(self, "v_range", (low, high))

    @cached_property
    def directions(self):
        lo, hi = self.v_range
        elevations = (
            np.linspace(lo, hi, self.channels) if self.channels > 1 else [(lo + hi) / 2]
        )
        v, h = np.meshgrid(
            np.radians(elevations),
            np.radians(np.arange(0, 360, self.h_res)),
            indexing="ij",
        )
        return _unit(
            np.stack((np.cos(v) * np.cos(h), np.cos(v) * np.sin(h), np.sin(v)), axis=-1)
        )


@dataclass(frozen=True, eq=False)
class Frame:
    sensor: DepthCamera | RotatingLidar
    pose: Pose
    timestamp: float
    values: np.ndarray  # Camera axial depth or LiDAR range. NaN marks invalid returns.
    render_ms: float | None = None  # Local wall time, omitted from saved measurements.

    @property
    def valid(self):
        return np.isfinite(self.values)

    def points(self, *, world: bool = False) -> np.ndarray:
        """Return valid XYZ points in raster order."""
        mask = self.valid
        rays = self.sensor.directions[mask]
        distance = self.values[mask, None]
        if isinstance(self.sensor, DepthCamera):
            distance = distance / rays[:, :1]
        points = rays * distance
        return self.pose.transform(points) if world else points
