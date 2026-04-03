import time

import numpy as np
import open3d as o3d
import warp as wp

from core.raycast_kernel import RaycastBVHKernel
from map.map_loader import VoxelMapLoader
from sensors.depth_camera import DepthCamera
from utils.visualizer import Visualizer

wp.set_device("cuda")
wp.config.enable_backward = False
np.random.seed(42)  # For reproducibility

voxel_size = 0.03
max_dist = 20.0
null_dist = 20.0

map_loader = VoxelMapLoader(voxel_size)
map_loader.load_ply("data/north_gate.ply", scale=0.1)
min_bound, max_bound = map_loader.get_bounds()
voxel_centers = map_loader.voxelize()

raycaster = RaycastBVHKernel(voxel_size, max_dist, null_dist, 0.1)
raycaster.build_bvh(voxel_centers)

depth_camera = DepthCamera(width=1600, height=900, fx=600)


def main():
    depth_camera.set_pose(
        translation=np.array([0.0, 1.0, 1.0]),
        rotation_matrix=o3d.geometry.get_rotation_matrix_from_xyz(
            (np.radians(0), np.radians(45), np.radians(0))
        ),
    )
    ray_origins, ray_dirs = depth_camera.update_rays()
    ray_distances: wp.array = wp.zeros(ray_origins.shape[0], dtype=wp.float32)

    raycaster.raycast(ray_origins, ray_dirs, ray_distances, True)
    # wp.synchronize()
    # count = 10
    # start_time = time.time()
    # for _ in range(count):
    #     raycaster.raycast(ray_origins, ray_dirs, ray_distances)

    # wp.synchronize()
    # end_time = time.time()
    # print(f"Average raycast time: {(end_time - start_time) / count:.4f} seconds")

    print("Ray distances:", ray_distances.numpy())

    Visualizer.show_distance_image(
        ray_distances.numpy(),
        width=depth_camera.width,
        height=depth_camera.height,
        max_distance=max_dist,
        scale=1,
    )

    Visualizer.visualize_scene(
        voxel_centers,
        ray_origins.numpy(),
        ray_dirs.numpy(),
        ray_distances.numpy(),
        max_arrows=16 * 9,
    )


if __name__ == "__main__":
    main()
