import numpy as np
import open3d as o3d


class VoxelMapLoader:
    def __init__(self, voxel_size: float):
        self.voxel_size = voxel_size
        self.raw_ply = None
        self.voxel_centers = None

    def load_ply(self, ply_path: str, scale=1.0):
        self.raw_ply = o3d.io.read_point_cloud(ply_path)

        if scale != 1.0:
            self.raw_ply.scale(scale, center=(0, 0, 0))

    def voxelize(self) -> np.ndarray:
        if self.raw_ply is None:
            raise ValueError("PLY file not loaded")

        points = np.asarray(self.raw_ply.points)
        min_bound = np.min(points, axis=0)
        voxel_indices = np.floor((points - min_bound) / self.voxel_size).astype(int)
        unique_indices = np.unique(voxel_indices, axis=0)
        self.voxel_centers = min_bound + (unique_indices + 0.5) * self.voxel_size
        return self.voxel_centers

    def get_bounds(self):
        if self.raw_ply is None:
            raise ValueError("PLY file not loaded")

        return self.raw_ply.get_min_bound(), self.raw_ply.get_max_bound()

    # TODO: finish this function
    def generate_random_terrain(self, size=(10, 10), height_range=(0, 2)):
        x = np.linspace(0, size[0], int(size[0] / self.voxel_size))
        y = np.linspace(0, size[1], int(size[1] / self.voxel_size))
        xx, yy = np.meshgrid(x, y)
        zz = np.random.uniform(height_range[0], height_range[1], size=xx.shape)
        self.voxel_centers = np.stack(
            [xx.flatten(), yy.flatten(), zz.flatten()], axis=-1
        )
        return self.voxel_centers
