from typing import override

import numpy as np
from .base_sensor import BaseSensor


class RotatingLidar(BaseSensor):
    def __init__(
        self,
        channels: int,
        h_res: float,
        v_range: tuple[float, float],
        name="RotatingLidar",
    ):
        """
        Initialize a rotating LiDAR sensor.
        Args:
            channels (int): Number of vertical laser channels (scan lines).
            h_res (float): Horizontal angular resolution in **degrees**.
            v_range (tuple[float, float]): Vertical field-of-view range as
                (min_angle, max_angle), in **degrees**.
            name (str, optional): Sensor name. Defaults to "RotatingLidar".
        """
        super().__init__(name)
        self.channels = channels
        self.h_res = h_res
        self.v_range = v_range

    @override
    def _generate_local_rays(self):
        v_range_min, v_range_max = min(self.v_range), max(self.v_range)

        v_rads = np.linspace(
            np.radians(v_range_min), np.radians(v_range_max), self.channels
        )
        h_rads = np.arange(0, np.radians(360), np.radians(self.h_res))

        v_grid, h_grid = np.meshgrid(v_rads, h_rads, indexing="ij")

        cos_v = np.cos(v_grid)
        x = cos_v * np.cos(h_grid)
        y = cos_v * np.sin(h_grid)
        z = np.sin(v_grid)

        dirs = np.stack((x, y, z), axis=-1).reshape(-1, 3)

        self.local_ray_dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
