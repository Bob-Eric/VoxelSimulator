import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from voxelsimulator.cli import build, run
from voxelsimulator.preview import PreviewPath
from voxelsimulator.scenes import generate
from voxelsimulator.viewer import HEIGHT, SPLIT, WIDTH, Viewer


class PreviewTests(unittest.TestCase):
    def test_motion_loops_continuously(self):
        path = PreviewPath({}, generate(voxel_size=0.5))
        first, middle, last = [path.pose(t) for t in (0, path.period / 4, path.period)]
        self.assertGreater(np.linalg.norm(middle.translation - first.translation), 1)
        np.testing.assert_allclose(first.translation, last.translation)
        np.testing.assert_allclose(first.rotation, last.rotation)
        np.testing.assert_allclose(
            path.pose(path.period - 1e-6).translation, first.translation, atol=1e-5
        )

    def test_waypoints_reverse_and_take_short_angle(self):
        path = PreviewPath(
            {
                "trajectory": [
                    {"time": 5, "xyz": [0, 0, 1], "rpy_deg": [0, 0, 170]},
                    {"time": 9, "xyz": [4, 0, 1], "rpy_deg": [0, 0, -170]},
                ]
            },
            generate(voxel_size=0.5),
        )
        np.testing.assert_allclose(path.pose(4).translation, [4, 0, 1])
        np.testing.assert_allclose(path.pose(2).translation, path.pose(6).translation)
        np.testing.assert_allclose(path.pose(2).rotation[:, 0], [-1, 0, 0], atol=1e-6)

    def test_orbit_does_not_change_sensor_rasters(self):
        for disabled in ("lidar", "camera", None):
            config = {"scene": {"voxel_size": 0.5}}
            if disabled:
                config[disabled] = None
            with self.subTest(disabled=disabled):
                sim, scene = build(config, Path.cwd(), "cpu")
                path = PreviewPath(config, scene)
                track = np.array([path.pose(t).translation for t in range(13)])
                view = Viewer(scene, track)
                frames = sim.step(0, path.pose(0))
                first = view.draw(frames)
                self.assertEqual(first.shape, (HEIGHT, WIDTH, 3))
                view.mouse(cv2.EVENT_LBUTTONDOWN, 400, 300, 0, None)
                view.mouse(cv2.EVENT_MOUSEMOVE, 525, 370, cv2.EVENT_FLAG_LBUTTON, None)
                view.mouse(cv2.EVENT_LBUTTONUP, 525, 370, 0, None)
                view.mouse(cv2.EVENT_MOUSEWHEEL, 300, 300, 120, None)
                rotated = view.draw(frames)
                self.assertFalse(np.array_equal(first[:, :SPLIT], rotated[:, :SPLIT]))
                np.testing.assert_array_equal(first[:, SPLIT:], rotated[:, SPLIT:])
                view.reset()
                np.testing.assert_array_equal(first, view.draw(frames))
                later = view.draw(sim.step(3, path.pose(3)))
                self.assertFalse(
                    np.array_equal(first[230:360, 920:1380], later[230:360, 920:1380])
                )

    def test_preview_dimensions_and_per_frame_timing(self):
        config = {
            "scene": {"voxel_size": 0.5},
            "camera": {"model": {"width": 320, "height": 180}},
            "lidar": {"hz": 1, "model": {"channels": 32, "h_res": 0.5}},
        }
        sim, scene = build(config, Path.cwd(), "cpu")
        view = Viewer(scene, np.zeros((2, 3)))
        with patch(
            "voxelsimulator.simulator.perf_counter",
            side_effect=[0, 0.001, 1, 1.002, 2, 2.003],
        ):
            frames = sim.step(0)
            frames.update(sim.step(0.5))
        with patch("voxelsimulator.viewer._text") as draw_text:
            view.draw(frames, paused=True)
        labels = [call.args[1] for call in draw_text.call_args_list]
        self.assertIn("320 x 180", labels)
        self.assertIn("720 x 32", labels)
        self.assertIn("3.00 ms", labels)
        self.assertIn("2.00 ms", labels)
        self.assertIn("Paused", labels)

    def test_show_does_not_repeat_dataset(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("voxelsimulator.preview.play") as play,
        ):
            output = Path(folder) / "run"
            args = argparse.Namespace(
                device="cpu", output=output, frames=2, png=False, show=True
            )
            run({"scene": {"voxel_size": 0.5}}, Path.cwd(), args)
            play.assert_called_once()
            self.assertEqual(len(list(output.glob("*_camera.npz"))), 2)
            self.assertEqual(len(list(output.glob("*_lidar.npz"))), 2)
