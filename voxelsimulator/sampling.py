"""Seeded sampling of independent body poses in a static voxel map."""

import numpy as np

from .sensors import Pose


def sample_poses(
    scene,
    count,
    *,
    xyz_min,
    xyz_max,
    rpy_min=(0, 0, -180),
    rpy_max=(0, 0, 180),
    clearance=0.5,
    seed=42,
):
    """Keep a sphere around the body origin clear of all occupied boxes.

    The caller specifies a sampling volume. This checks individual positions,
    not trajectories between positions or the extent of mounted sensors.
    """
    import open3d as o3d

    low = np.array([xyz_min, rpy_min], dtype=float)
    high = np.array([xyz_max, rpy_max], dtype=float)
    if (
        low.shape != (2, 3)
        or high.shape != (2, 3)
        or not np.isfinite([low, high]).all()
        or (low > high).any()
    ):
        raise ValueError("expected ordered, finite xyz and rpy bounds")
    if (
        not np.isfinite(clearance)
        or clearance < 0
        or not isinstance(count, int)
        or count <= 0
    ):
        raise ValueError("expected positive count and nonnegative clearance")

    rng = np.random.default_rng(seed)
    centers = scene.centers
    tree = o3d.geometry.KDTreeFlann(centers.T.copy())
    half = scene.voxel_size / 2
    radius = clearance + np.sqrt(3) * half + 1e-9
    for _ in range(count):
        for _attempt in range(1000):
            xyz, angles = rng.uniform(low, high)
            n, indices, _ = tree.search_radius_vector_3d(xyz, radius)
            if n:
                delta = np.maximum(np.abs(centers[np.asarray(indices)] - xyz) - half, 0)
                if np.any(np.sum(delta**2, axis=1) <= clearance**2):
                    continue
            yield Pose.from_rpy(xyz, angles)
            break
        else:
            raise ValueError(
                "no clear pose in 1000 samples, check bounds and clearance"
            )
