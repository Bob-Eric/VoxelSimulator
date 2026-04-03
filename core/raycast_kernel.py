from typing import Optional

import numpy as np
import warp as wp


@wp.kernel
def raycast_bvh_kernel(
    bvh_id: wp.uint64,
    centers: wp.array(dtype=wp.vec3),
    ray_origins: wp.array(dtype=wp.vec3),
    ray_dirs: wp.array(dtype=wp.vec3),
    min_dist_clip: float,
    max_dist: float,
    null_dist: float,
    depth_out: bool,
    out_distances: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    # TODO: support single ray_origins for all rays (e.g., for depth camera)
    ray_origin = ray_origins[tid]
    ray_dir = ray_dirs[tid]
    query = wp.bvh_query_ray(bvh_id, ray_origin, ray_dir)

    bounds_nr = wp.int32(0)

    min_dist = max_dist
    hit = wp.bool(False)

    while wp.bvh_query_next(query, bounds_nr, max_dist):
        distance_vec = centers[bounds_nr] - ray_origin

        if depth_out:
            cur_dist = wp.dot(distance_vec, ray_dir)
        else:
            cur_dist = wp.length(distance_vec)

        if cur_dist < min_dist_clip:
            continue

        cur_dist = wp.clamp(cur_dist, 0.0, max_dist)
        min_dist = wp.min(min_dist, cur_dist)
        hit = True

    if hit:
        out_distances[tid] = min_dist
    else:
        out_distances[tid] = null_dist


class RaycastBVHKernel:
    def __init__(
        self,
        voxel_size: float,
        max_dist: float,
        null_dist: float,
        min_dist_clip: float = 0.0,
    ):
        self.voxel_size = voxel_size
        self.max_dist = max_dist
        self.null_dist = null_dist
        self.min_dist_clip = min_dist_clip

        self.bvh = None
        self.centers = None

    def build_bvh(self, voxels_np: np.ndarray):
        assert (
            len(voxels_np.shape) == 2
            and voxels_np.shape[0] > 0
            and voxels_np.shape[1] == 3
        ), "Input must be Nx3 array"

        self.centers = wp.from_numpy(voxels_np, dtype=wp.vec3)
        radius = self.voxel_size * 0.5
        lowers = wp.from_numpy(voxels_np - radius, dtype=wp.vec3)
        uppers = wp.from_numpy(voxels_np + radius, dtype=wp.vec3)
        self.bvh = wp.Bvh(lowers, uppers)
        print(f"BVH built with {len(voxels_np)} voxels.")

    def raycast(
        self,
        ray_origins: wp.array,
        ray_dirs: wp.array,
        out_distances: wp.array,
        depth_out=False,
    ):
        if self.bvh is None or self.centers is None:
            raise ValueError("BVH not built. Call build_bvh() first.")

        wp.launch(
            kernel=raycast_bvh_kernel,
            dim=len(ray_origins),
            inputs=[
                self.bvh.id,
                self.centers,
                ray_origins,
                ray_dirs,
                self.min_dist_clip,
                self.max_dist,
                self.null_dist,
                depth_out,
            ],
            outputs=[out_distances],
        )
