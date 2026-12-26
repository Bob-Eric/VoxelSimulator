"""Capture a dataset or preview a scene with a moving sensor rig."""

import argparse
import json
from itertools import chain
from pathlib import Path
from time import perf_counter

import numpy as np

from .export import save_frame
from .sampling import sample_poses
from .scene import VoxelMap
from .scenes import generate
from .sensors import DepthCamera, Pose, RotatingLidar
from .simulator import Simulator


def build(config, base, device):
    scene_args = dict(config.get("scene", {}))
    copies = scene_args.pop("mirror_copies", 0)
    if "npz" in scene_args:
        scene = VoxelMap.load(base / scene_args.pop("npz"))
        if scene_args:
            raise ValueError("an NPZ scene already defines the voxel grid")
    elif "ply" in scene_args:
        scene = VoxelMap.from_ply(base / scene_args.pop("ply"), **scene_args)
    else:
        if "tree" in scene_args:
            scene_args["tree"] = base / scene_args["tree"]
        scene = generate(**scene_args)
    if copies:
        scene = scene.mirrored(copies)
    sim = Simulator(scene, device)
    for name, cls in (("camera", DepthCamera), ("lidar", RotatingLidar)):
        params = config.get(name, {})
        if params is None:
            continue
        options = dict(params)
        mount = Pose.from_rpy(**options.pop("mount", {}))
        sensor = cls(**options.pop("model", {}))
        sim.add(name, sensor, mount=mount, **options)
    if config.get("camera", {}) is None and config.get("lidar", {}) is None:
        raise ValueError("at least one sensor must be enabled")
    return sim, scene


def trajectory(config, scene):
    if "trajectory" in config:
        if {"frames", "dt", "xyz", "rpy_deg", "velocity", "sample"} & config.keys():
            raise ValueError("use either an explicit trajectory or frame parameters")
        if not config["trajectory"]:
            raise ValueError("trajectory is empty")
        previous = -np.inf
        for sample in config["trajectory"]:
            if not np.isfinite(sample["time"]) or sample["time"] < previous:
                raise ValueError("trajectory times must be finite and nondecreasing")
            previous = sample["time"]
            yield (
                previous,
                Pose.from_rpy(sample["xyz"], sample.get("rpy_deg", [0, 0, 0])),
            )
        return
    n = config.get("frames", 1)
    dt = config.get("dt", 0.01)
    if not isinstance(n, int) or n <= 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("frames and dt must be positive")
    if "sample" in config:
        if {"xyz", "velocity", "rpy_deg"} & config.keys():
            raise ValueError(
                "sample cannot be combined with a straight-line trajectory"
            )
        for i, pose in enumerate(sample_poses(scene, n, **config["sample"])):
            yield i * dt, pose
        return
    start = np.array(config.get("xyz", [0, 0, 1.5]))
    velocity = np.array(config.get("velocity", [0, 0, 0]))
    angles = config.get("rpy_deg", [0, 0, 0])
    for i in range(n):
        t = i * dt
        yield t, Pose.from_rpy(start + t * velocity, angles)


def run(config, base, args):
    if not isinstance(config, dict):
        raise TypeError("expected a JSON object")
    if args.frames is not None:
        config = {**config, "frames": args.frames}
    allowed = {
        "scene",
        "camera",
        "lidar",
        "frames",
        "dt",
        "xyz",
        "rpy_deg",
        "velocity",
        "trajectory",
        "sample",
    }
    if unknown := config.keys() - allowed:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
    sim, scene = build(config, base, args.device)
    if not args.show or args.output:
        _capture(sim, scene, config, args)
    if args.show:
        from .preview import play

        play(sim, scene, config)


def _capture(sim, scene, config, args):
    """Complete any finite export before starting the independent display loop."""
    poses = trajectory(config, scene)
    # Validate frame options before creating an output directory.
    first = next(poses)
    print(f"Device {sim.device}, {len(scene.indices)} occupied voxels")
    output = args.output
    if output:
        output.mkdir(parents=True, exist_ok=False)
        scene.save(output / "scene.npz")
        replay = {**config, "scene": {"npz": "scene.npz"}}
        (output / "config.json").write_text(
            json.dumps(replay, indent=2), encoding="utf-8"
        )
    steps = []
    elapsed = []
    latest = {}
    for i, (timestamp, body) in enumerate(chain([first], poses)):
        start = perf_counter()
        frames = sim.step(timestamp, body)
        if i and frames:
            elapsed.append(1000 * (perf_counter() - start))
        latest.update(frames)
        if output:
            for name, frame in frames.items():
                save_frame(output / f"{i:06d}_{name}", frame, png=args.png)
            steps.append(
                {
                    "step": i,
                    "time": timestamp,
                    "xyz": body.translation.tolist(),
                    "rotation": body.rotation.tolist(),
                    "sensors": list(frames),
                }
            )
    if output:
        (output / "trajectory.json").write_text(
            json.dumps(steps, indent=2), encoding="utf-8"
        )
    for name, frame in latest.items():
        print(
            f"{name} {frame.values.shape}: {frame.valid.sum()}/{frame.values.size} valid"
        )
    if elapsed:
        print(f"Median active step after first frame: {np.median(elapsed):.3f} ms")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cfg = parser.add_mutually_exclusive_group()
    cfg.add_argument("--config", type=Path)
    cfg.add_argument(
        "--scene",
        choices=["room", "pillars", "forest", "walls", "cave"],
        default="room",
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--frames", type=int, help="number of body poses")
    parser.add_argument("--output", type=Path, help="new dataset directory")
    parser.add_argument(
        "--png", action="store_true", help="also export camera depth as uint16 mm"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="loop a live 3D and 2D preview after any finite export",
    )
    args = parser.parse_args()
    if args.png and not args.output:
        parser.error("--png requires --output")
    try:
        if args.config:
            config = json.loads(args.config.read_text(encoding="utf-8"))
            base = args.config.parent
        else:
            config = {"scene": {"kind": args.scene}}
            base = Path.cwd()
        run(config, base, args)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
