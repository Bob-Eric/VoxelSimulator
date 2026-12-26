import unittest
from unittest.mock import patch

import numpy as np
import warp as wp

from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator, VoxelMap


def wall(device="cpu"):
    scene = VoxelMap([[4, 0, 0], [4, 3, 0], [8, 0, 0]], 1, [0, -0.5, -0.5])
    sim = Simulator(scene, device)
    sim.add("cam", DepthCamera(3, 1, fx=4 / 3, cx=1, cy=0), maximum=4.5, hz=2)
    sim.add("scan", RotatingLidar(1, 90), hz=1)
    return sim


class GeometryTests(unittest.TestCase):
    def test_auto_without_cuda(self):
        with patch.object(wp, "is_cuda_available", return_value=False):
            sim = wall("auto")
            self.assertTrue(sim.device.is_cpu)
            self.assertEqual(sim.render("scan").values[0, 0], 4)

    def test_plane_and_axial_limit(self):
        frame = wall().render("cam")
        np.testing.assert_allclose(frame.values, [[4, 4, np.nan]])
        np.testing.assert_allclose(frame.points(), [[4, 3, 0], [4, 0, 0]])

    def test_lidar_and_mount(self):
        sim = wall()
        sim.add(
            "side", RotatingLidar(1, 90), mount=Pose.from_rpy([1, 0, 0], [0, 0, 90])
        )
        frame = sim.render("side")
        np.testing.assert_allclose(frame.values, [[np.nan, np.nan, np.nan, 3]])
        np.testing.assert_allclose(frame.points(world=True), [[4, 0, 0]], atol=1e-6)
        np.testing.assert_allclose(frame.points(), [[0, -3, 0]], atol=1e-6)

    def test_first_surface_occludes_even_when_too_close(self):
        sim = wall()
        for x in (3.95, 4.5):
            frame = sim.render("scan", Pose([x, 0, 0]))
            self.assertFalse(frame.valid[0, 0])
        self.assertEqual(sim.render("scan", Pose([5.5, 0, 0])).values[0, 0], 2.5)

    def test_parallel_ray_on_boundary_and_just_outside(self):
        sim = wall()
        self.assertEqual(sim.render("scan", Pose([0, 0.5, 0])).values[0, 0], 4)
        self.assertFalse(sim.render("scan", Pose([0, 0.50001, 0])).valid[0, 0])

    def test_rotation_and_clipping(self):
        sim = wall()
        sim.add("short", RotatingLidar(1, 90), maximum=4)
        self.assertFalse(sim.render("short").valid.any())
        pose = Pose.from_rpy([0, 0, 0], [0, 0, 180])
        self.assertEqual(sim.render("scan", pose).values[0, 2], 4)

    def test_schedule_reset_and_ownership(self):
        sim = wall()
        first = sim.step(10)
        self.assertEqual(set(first), {"cam", "scan"})
        self.assertEqual(sim.step(10.4), {})
        second = sim.step(10.5, Pose([1, 0, 0]))
        self.assertEqual(set(second), {"cam"})
        self.assertEqual(second["cam"].values[0, 1], 3)
        self.assertEqual(first["cam"].values[0, 1], 4)
        self.assertEqual(len(sim.step(20)), 2)
        self.assertEqual(sim.step(20), {})
        with self.assertRaises(ValueError):
            sim.step(0)
        sim.reset()
        self.assertEqual(len(sim.step(0)), 2)

    def test_bad_inputs(self):
        for build in [
            lambda: DepthCamera(fx=0),
            lambda: RotatingLidar(h_res=0),
            lambda: Pose(rotation=-np.eye(3)),
            lambda: VoxelMap.from_points([], 1),
            lambda: VoxelMap.from_points([[0, 0, 0]], 0),
        ]:
            with self.assertRaises(ValueError):
                build()

    def test_brute_force_reference(self):
        rng = np.random.default_rng(123)
        scene = VoxelMap(rng.integers(-8, 9, (300, 3)), 0.4, [-0.1, 0.1, -0.3])
        lidar = RotatingLidar(5, 5.0, (-31, 22))
        pose = Pose.from_rpy([0.2, 0.5, 0.3], [7, 23, 45])
        sim = Simulator(scene, "cpu")
        sim.add("lidar", lidar)
        lo, hi = scene.bounds()
        expected = []
        for direction in lidar.directions.reshape(-1, 3) @ pose.rotation.T:
            a, b = (
                (lo - pose.translation) / direction,
                (hi - pose.translation) / direction,
            )
            near = np.maximum(0, np.minimum(a, b).max(axis=1))
            far = np.maximum(a, b).min(axis=1)
            t = np.min(near[near <= far], initial=20)
            expected.append(t if 0.1 <= t < 20 else np.nan)
        np.testing.assert_allclose(
            sim.render("lidar", pose).values.ravel(), expected, atol=1e-5
        )

    def test_cuda_matches_cpu(self):
        if not wp.is_cuda_available():
            self.skipTest("no CUDA device")
        cpu, gpu = wall(), wall("cuda:0")
        first = gpu.render("cam")
        for name in ("cam", "scan"):
            for pose in (Pose(), Pose([1, 0, 0]), Pose([0, 0.5, 0])):
                np.testing.assert_allclose(
                    gpu.render(name, pose).values,
                    cpu.render(name, pose).values,
                    atol=1e-5,
                )
        np.testing.assert_allclose(first.values, [[4, 4, np.nan]])
