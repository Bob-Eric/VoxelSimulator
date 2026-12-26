"""Lossless NumPy records and optional interoperable camera depth PNGs."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .sensors import DepthCamera, Frame, Pose, RotatingLidar


def load_frame(path):
    """Read a standalone measurement, including its sensor and world pose."""
    with np.load(path, allow_pickle=False) as data:
        model = {"depth": DepthCamera, "range": RotatingLidar}[str(data["kind"])]
        sensor = model(**json.loads(str(data["calibration"])))
        pose = Pose(data["translation"], data["rotation"])
        values = data["values"]
        if values.shape != sensor.directions.shape[:2]:
            raise ValueError("measurement shape does not match sensor calibration")
        return Frame(sensor, pose, float(data["timestamp"]), values)


def save_frame(path, frame, *, png=False):
    """Preserve invalid samples, sensor calibration, pose and simulation time."""
    path = Path(path)
    camera = isinstance(frame.sensor, DepthCamera)
    data = {
        "values": frame.values,
        "timestamp": frame.timestamp,
        "rotation": frame.pose.rotation,
        "translation": frame.pose.translation,
        "kind": "depth" if camera else "range",
        "calibration": json.dumps(asdict(frame.sensor)),
    }
    if not camera:
        data["points"] = frame.points()
    np.savez_compressed(path.with_suffix(".npz"), **data)
    if camera and png:
        import cv2

        # 16-bit millimetres. Zero is reserved for invalid measurements.
        mm = np.rint(frame.values * 1000)
        if np.any(frame.valid & ((mm < 1) | (mm > 65535))):
            raise ValueError("valid PNG depth must fit in 1..65535 mm")
        image = np.where(frame.valid, mm, 0).astype(np.uint16)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError("could not encode depth image")
        path.with_suffix(".png").write_bytes(encoded.tobytes())
