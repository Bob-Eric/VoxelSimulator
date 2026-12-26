"""Motion for the interactive view only. Dataset poses come from cli.trajectory."""

from time import perf_counter

import numpy as np

from .sensors import Pose


class PreviewPath:
    """A closed demonstration flight, or a smooth round trip over given waypoints."""

    def __init__(self, config, scene):
        keys = config.get("trajectory")
        if keys is not None and not keys:
            raise ValueError("trajectory is empty")
        if keys and len(keys) > 1:
            self.times = np.array([p["time"] for p in keys], dtype=float)
            self.times -= self.times[0]
            if not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
                raise ValueError(
                    "preview waypoint times must be finite and strictly increasing"
                )
            self.positions = np.array([p["xyz"] for p in keys], dtype=float)
            angles = [p.get("rpy_deg", (0, 0, 0)) for p in keys]
            self.angles = np.degrees(np.unwrap(np.radians(angles), axis=0))
            self.period = max(6.0, 2 * self.times[-1])
        else:
            self.period = 12.0
            self.times = None
            # Generated scenes leave a corridor along X. On point clouds fly
            # laterally about the configured pose, with a small change in yaw.
            lo = scene.origin + scene.indices.min(axis=0) * scene.voxel_size
            hi = scene.origin + (scene.indices.max(axis=0) + 1) * scene.voxel_size
            start = keys[0] if keys else config
            self.center = np.array(start.get("xyz", [0, 0, 1.5]), dtype=float)
            self.orientation = np.array(start.get("rpy_deg", [0, 0, 0]), dtype=float)
            self.radius = np.array([5.0, 0.8, 0.18])
            if "ply" in config.get("scene", {}) or "npz" in config.get("scene", {}):
                if "xyz" not in start:
                    self.center = (lo + hi) / 2
                self.radius = (hi - lo) * [0.09, 0.29, 0.05]
                self.center = np.clip(self.center, lo + self.radius, hi - self.radius)

    def pose(self, seconds):
        phase = 2 * np.pi * ((seconds % self.period) / self.period)
        if self.times is not None:
            # Cosine easing turns at each endpoint without a position jump.
            t = self.times[-1] * (1 - np.cos(phase)) / 2
            xyz = [np.interp(t, self.times, a) for a in self.positions.T]
            rpy = [np.interp(t, self.times, a) for a in self.angles.T]
            return Pose.from_rpy(xyz, rpy)
        offset = self.radius * [np.sin(phase), -np.cos(phase), np.sin(2 * phase)]
        angles = self.orientation + [0, 5 * np.sin(phase), 32 * np.cos(phase)]
        return Pose.from_rpy(self.center + offset, angles)


def play(sim, scene, config):
    """Render at wall-clock speed. Slow frames drop ticks instead of building a queue."""
    import cv2

    from .viewer import Viewer

    path = PreviewPath(config, scene)
    track = np.array(
        [path.pose(t).translation for t in np.linspace(0, path.period, 121)]
    )
    viewer = Viewer(scene, track, str(sim.device))
    sim.reset()
    window = "VoxelSimulator"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        cv2.resizeWindow(window, 1224, 697)
        cv2.setMouseCallback(window, viewer.mouse)
        frames = {}
        paused = False
        elapsed = 0.0
        while True:
            start = perf_counter()
            if not paused:
                frames.update(sim.step(elapsed, path.pose(elapsed)))
            cv2.imshow(window, viewer.draw(frames, elapsed, paused))
            delay = max(1, round(1000 * (1 / 30 - (perf_counter() - start))))
            key = cv2.waitKey(delay) & 0xFF
            if (
                key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
            if key == 32:
                paused = not paused
            if key in (ord("r"), ord("R")):
                viewer.reset()
            if not paused:
                # Exclude long stalls (first Warp compilation, window resizing).
                elapsed += min(perf_counter() - start, 0.1)
    finally:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.destroyWindow(window)
