import argparse
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import warp as wp

from voxelsimulator import DepthCamera, RotatingLidar, VoxelMap, load_frame
from voxelsimulator.cli import build, run, trajectory
from voxelsimulator.sampling import sample_poses
from voxelsimulator.scenes import generate


class IOTests(unittest.TestCase):
    def test_north_gate_schedule(self):
        base = Path(__file__).resolve().parents[1] / "examples"
        config = json.loads((base / "north_gate.json").read_text())
        sim, scene = build(config, base, "cpu")
        counts = {"camera": 0, "lidar": 0}
        for t, pose in trajectory(config, scene):
            for name, frame in sim.step(t, pose).items():
                counts[name] += 1
                self.assertTrue(frame.valid.any())
        self.assertEqual(counts, {"camera": 34, "lidar": 11})

    def test_real_scene_device_parity(self):
        if not wp.is_cuda_available():
            self.skipTest("no CUDA device")
        base = Path(__file__).resolve().parents[1] / "examples"
        config = json.loads((base / "north_gate.json").read_text())
        gpu, scene = build(config, base, "cuda:0")
        cpu, _ = build(config, base, "cpu")
        for t, pose in trajectory(config, scene):
            reference = cpu.step(t, pose)
            actual = gpu.step(t, pose)
            self.assertEqual(reference.keys(), actual.keys())
            for name, frame in actual.items():
                np.testing.assert_allclose(
                    frame.values, reference[name].values, atol=1e-5
                )

    def test_sample_clearance(self):
        scene = VoxelMap([[0, 0, 0]], 1, [0, 0, 0])
        bounds = {"xyz_min": [-1, 0.5, 0.5], "xyz_max": [2, 0.5, 0.5]}
        a = list(sample_poses(scene, 20, seed=12, **bounds))
        b = list(sample_poses(scene, 20, seed=12, **bounds))
        for left, right in zip(a, b, strict=True):
            np.testing.assert_array_equal(left.translation, right.translation)
            self.assertGreater(abs(left.translation[0] - 0.5), 1)
        with self.assertRaisesRegex(ValueError, "no clear pose"):
            next(sample_poses(scene, 1, clearance=2, **bounds))

    def test_mirrored_map(self):
        scene = VoxelMap([[-1, 0, 1], [1, 0, 2]], 1, [0, 0, 0]).mirrored()
        self.assertEqual(len(scene.indices), 18)
        self.assertIn([2, 0, 2], scene.indices.tolist())
        self.assertIn([-2, 0, 1], scene.indices.tolist())

    def test_threshold_and_origin(self):
        scene = VoxelMap.from_points(
            [[-1, 0, 0], [-0.9, 0, 0], [0, 0, 0]], 1, min_points=2
        )
        np.testing.assert_array_equal(scene.centers, [[-0.5, 0.5, 0.5]])

    def test_seeded_scenes(self):
        for kind in ("room", "walls", "pillars", "forest", "cave"):
            with self.subTest(kind=kind):
                a = generate(kind, voxel_size=0.25, seed=7)
                b = generate(kind, voxel_size=0.25, seed=7)
                np.testing.assert_array_equal(a.indices, b.indices)

    def test_ply(self):
        path = Path(__file__).resolve().parents[1] / "data" / "tree.ply"
        self.assertGreater(len(VoxelMap.from_ply(path, 0.2).indices), 100)

    def test_dataset_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "frames"
            args = argparse.Namespace(
                device="cpu", output=dest, frames=3, png=True, show=False
            )
            config = {"scene": {"voxel_size": 0.2}, "dt": 0.5, "lidar": {"hz": 1}}
            run(config, Path.cwd(), args)
            with np.load(dest / "000000_camera.npz") as frame:
                image = cv2.imread(
                    str(dest / "000000_camera.png"), cv2.IMREAD_UNCHANGED
                )
                self.assertEqual(image.dtype, np.uint16)
                np.testing.assert_array_equal(image, np.rint(frame["values"] * 1000))
                self.assertEqual(frame["values"].shape, (90, 160))
            with np.load(dest / "000002_lidar.npz") as frame:
                self.assertEqual(frame["points"].shape, (5760, 3))
            self.assertFalse((dest / "000001_lidar.npz").exists())
            steps = json.loads((dest / "trajectory.json").read_text())
            self.assertEqual(steps[-1]["time"], 1)
            with self.assertRaises(FileExistsError):
                run(config, Path.cwd(), args)
            replay = json.loads((dest / "config.json").read_text())
            self.assertEqual(replay["frames"], 3)
            args.frames = None
            args.output = Path(folder) / "replay"
            run(replay, dest, args)
            for name, model in [("camera", DepthCamera), ("lidar", RotatingLidar)]:
                filename = f"000002_{name}.npz"
                actual = load_frame(args.output / filename)
                original = load_frame(dest / filename)
                self.assertIsInstance(actual.sensor, model)
                self.assertEqual(actual.timestamp, 1)
                np.testing.assert_array_equal(actual.values, original.values)
                np.testing.assert_array_equal(
                    actual.points(world=True), original.points(world=True)
                )

    def test_invalid_trajectory_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "invalid"
            args = argparse.Namespace(
                device="cpu", output=dest, frames=0, png=False, show=False
            )
            with self.assertRaises(ValueError):
                run({}, Path.cwd(), args)
            self.assertFalse(dest.exists())
