from typing import Optional, override

import numpy as np

from .base_sensor import BaseSensor


class DepthCamera(BaseSensor):
    def __init__(
        self,
        width: int,
        height: int,
        fx: float,
        fy: Optional[float] = None,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        name="DepthCamera",
    ):
        super().__init__(name)
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy if fy is not None else fx
        self.cx = cx if cx is not None else width / 2.0
        self.cy = cy if cy is not None else height / 2.0

    @override
    def _generate_local_rays(self):
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        x = np.ones_like(u)
        y = -(u - self.cx) / self.fx
        z = -(v - self.cy) / self.fy

        dirs = np.stack((x, y, z), axis=-1).reshape(-1, 3)
        self.local_ray_dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
