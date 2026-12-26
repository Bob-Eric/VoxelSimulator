"""Sparse occupancy on a uniform grid. Adjacent voxels share identical faces."""

from dataclasses import dataclass

import numpy as np


def _check_size(size):
    if not np.isfinite(size) or size <= 0:
        raise ValueError("voxel_size must be positive and finite")


@dataclass(frozen=True, eq=False)
class VoxelMap:
    indices: np.ndarray
    voxel_size: float
    origin: np.ndarray

    def __post_init__(self):
        _check_size(self.voxel_size)
        grid = np.asarray(self.indices)
        origin = np.array(self.origin, dtype=float)
        if (
            grid.ndim != 2
            or grid.shape[1] != 3
            or not len(grid)
            or not np.issubdtype(grid.dtype, np.integer)
        ):
            raise ValueError(
                "expected a nonempty (N, 3) array of integer voxel indices"
            )
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("invalid grid origin")
        grid = grid.astype(np.int64)
        grid.flags.writeable = origin.flags.writeable = False
        object.__setattr__(self, "indices", grid)
        object.__setattr__(self, "origin", origin)

    @classmethod
    def from_points(cls, points, voxel_size, *, min_points=1, origin=None):
        _check_size(voxel_size)
        points = np.asarray(points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or not len(points)
            or not np.isfinite(points).all()
        ):
            raise ValueError("expected a nonempty, finite (N, 3) point cloud")
        if not isinstance(min_points, int) or min_points < 1:
            raise ValueError("min_points must be a positive integer")
        base = points.min(axis=0) if origin is None else np.asarray(origin, dtype=float)
        if base.shape != (3,) or not np.isfinite(base).all():
            raise ValueError("invalid grid origin")
        cells = np.floor((points - base) / voxel_size).astype(np.int64)
        indices, counts = np.unique(cells, axis=0, return_counts=True)
        return cls(indices[counts >= min_points], voxel_size, base)

    @classmethod
    def from_ply(cls, path, voxel_size, *, scale=1.0, min_points=1):
        import open3d as o3d

        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be positive and finite")
        cloud = o3d.io.read_point_cloud(str(path))
        if cloud.is_empty():
            raise ValueError(f"empty or unreadable point cloud: {path}")
        return cls.from_points(
            np.asarray(cloud.points) * scale, voxel_size, min_points=min_points
        )

    @classmethod
    def load(cls, path):
        """Rebuild the exact grid without needing the original point cloud."""
        with np.load(path, allow_pickle=False) as data:
            return cls(data["indices"], float(data["voxel_size"]), data["origin"])

    def save(self, path):
        np.savez_compressed(
            path, indices=self.indices, origin=self.origin, voxel_size=self.voxel_size
        )

    @property
    def centers(self):
        return self.origin + (self.indices + 0.5) * self.voxel_size

    def bounds(self):
        low = self.origin + self.indices * self.voxel_size
        high = self.origin + (self.indices + 1) * self.voxel_size
        low, high = low.astype(np.float32), high.astype(np.float32)
        if not np.all(high > low):
            raise ValueError(
                "grid is too fine for float32 world coordinates, recenter the map"
            )
        return low, high

    def mirrored(self, copies=1):
        """Extend the map by a finite number of reflected tiles on either side."""
        if not isinstance(copies, int) or copies < 0:
            raise ValueError("copies must be a nonnegative integer")
        cells = self.indices
        for axis in (0, 1):
            lo, hi = cells[:, axis].min(), cells[:, axis].max()
            width = hi - lo + 1
            tiles = []
            for n in range(-copies, copies + 1):
                tile = cells.copy()
                if n % 2:
                    tile[:, axis] = hi - (tile[:, axis] - lo)
                tile[:, axis] += n * width
                tiles.append(tile)
            cells = np.vstack(tiles)
        return VoxelMap(cells, self.voxel_size, self.origin)
