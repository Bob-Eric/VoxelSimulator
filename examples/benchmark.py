"""Compare steady-state acquisition times on the same map and pose."""

import argparse
from time import perf_counter

import numpy as np

from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator, VoxelMap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    scene = VoxelMap.from_ply("data/north_gate.ply", 0.03, scale=0.1)
    sim = Simulator(scene, args.device)
    body = Pose.from_rpy([0, 1, 1], [0, 45, 0])
    print(f"Device {sim.device}, {len(scene.indices)} occupied voxels")
    for name, sensor in [
        ("camera", DepthCamera()),
        ("lidar", RotatingLidar()),
        ("hd", DepthCamera(1600, 900, 600)),
    ]:
        sim.add(name, sensor)
        times = []
        for i in range(args.repeats + 3):
            begin = perf_counter()
            frame = sim.render(name, body)
            if isinstance(sensor, RotatingLidar):
                frame.points()
            if i >= 3:
                times.append((perf_counter() - begin) * 1000)
        median, p95 = np.percentile(times, (50, 95))
        print(f"{name} {frame.values.shape}: median {median:.3f} ms, p95 {p95:.3f} ms")


if __name__ == "__main__":
    main()
