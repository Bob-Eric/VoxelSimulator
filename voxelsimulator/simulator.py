"""Frame scheduling uses caller-provided simulation time, in seconds."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import warp as wp

from .raycast import Raycaster
from .scene import VoxelMap
from .sensors import DepthCamera, Frame, Pose, RotatingLidar

_IDENTITY = Pose()


@dataclass
class _Mount:
    sensor: DepthCamera | RotatingLidar
    pose: Pose
    hz: float | None
    minimum: float
    maximum: float
    rays: wp.array
    output: wp.array
    next_tick: int = 0


class Simulator:
    """One map and a set of named sensors attached to one moving body."""

    def __init__(self, scene: VoxelMap, device: str = "auto"):
        self._caster = Raycaster(scene, device)
        self._mounts: dict[str, _Mount] = {}
        self.reset()

    @property
    def device(self):
        return self._caster.device

    def add(
        self,
        name: str,
        sensor: DepthCamera | RotatingLidar,
        *,
        mount: Pose = _IDENTITY,
        hz: float | None = None,
        minimum: float = 0.1,
        maximum: float = 20.0,
    ) -> None:
        """Register a sensor. Its pose is relative to the moving body."""
        if not name or name in self._mounts:
            raise ValueError(f"empty or duplicate sensor name: {name}")
        if not isinstance(sensor, (DepthCamera, RotatingLidar)):
            raise TypeError("expected DepthCamera or RotatingLidar")
        if not isinstance(mount, Pose):
            raise TypeError("mount must be a Pose")
        if not 0 <= minimum < maximum or not np.isfinite(maximum):
            raise ValueError("expected 0 <= minimum < maximum < infinity")
        if hz is not None and (not np.isfinite(hz) or hz <= 0):
            raise ValueError("hz must be positive and finite")
        rays = self._caster.upload(sensor.directions.reshape(-1, 3))
        output = wp.empty(len(rays), dtype=wp.float32, device=self.device)
        self._mounts[name] = _Mount(sensor, mount, hz, minimum, maximum, rays, output)

    def render(
        self, name: str, body: Pose = _IDENTITY, timestamp: float = 0.0
    ) -> Frame:
        """Render immediately, without changing the scheduler."""
        slot = self._mounts[name]
        start = perf_counter()
        pose = body.compose(slot.pose)
        data = self._caster.render(
            slot.rays,
            pose,
            isinstance(slot.sensor, DepthCamera),
            slot.minimum,
            slot.maximum,
            slot.output,
        )
        values = data.reshape(slot.sensor.directions.shape[:2])
        render_ms = (perf_counter() - start) * 1000
        return Frame(slot.sensor, pose, timestamp, values, render_ms)

    def reset(self) -> None:
        self._start = self._last = None
        for slot in self._mounts.values():
            slot.next_tick = 0

    def step(self, timestamp: float, body: Pose = _IDENTITY) -> dict[str, Frame]:
        """Sample due sensors once at the current pose. Skip missed ticks."""
        if not np.isfinite(timestamp) or (
            self._last is not None and timestamp < self._last
        ):
            raise ValueError("time must be finite and nondecreasing, or call reset()")
        if self._start is None:
            self._start = timestamp
        self._last = timestamp
        frames = {}
        for name, slot in self._mounts.items():
            if slot.hz is not None:
                tick = int(np.floor((timestamp - self._start) * slot.hz + 1e-8))
                if tick < slot.next_tick:
                    continue
                slot.next_tick = tick + 1
            frames[name] = self.render(name, body, timestamp)
        return frames
