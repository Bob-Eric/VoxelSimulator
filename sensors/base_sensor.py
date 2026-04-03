from abc import abstractmethod
from typing import Optional

import numpy as np
import warp as wp


class BaseSensor:
    def __init__(self, name: str) -> None:
        self.name = name
        self.pose = np.eye(4)

        self.local_ray_dirs: Optional[np.ndarray] = None

        # TODO: Cache ray origins and directions in world coordinates for efficiency
        self.ray_origins_wp: Optional[wp.array] = None
        self.ray_dirs_wp: Optional[wp.array] = None

    def set_pose(self, translation: np.ndarray, rotation_matrix: np.ndarray):
        self.pose[:3, :3] = rotation_matrix
        self.pose[:3, 3] = translation

    @abstractmethod
    def _generate_local_rays(self): ...

    def update_rays(self):
        if self.local_ray_dirs is None:
            self._generate_local_rays()

        assert self.local_ray_dirs is not None

        num_rays = self.local_ray_dirs.shape[0]
        R = self.pose[:3, :3]
        t = self.pose[:3, 3]

        world_dirs = self.local_ray_dirs @ R.T
        # Use broadcasting to compute world ray origins
        world_origins = np.broadcast_to(t, (num_rays, 3))

        self.ray_origins_wp = wp.from_numpy(world_origins, dtype=wp.vec3)
        self.ray_dirs_wp = wp.from_numpy(world_dirs, dtype=wp.vec3)

        return self.ray_origins_wp, self.ray_dirs_wp
