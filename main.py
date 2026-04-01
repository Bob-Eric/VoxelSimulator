import numpy as np
import open3d as o3d
import warp as wp

wp.set_device("cpu")

voxel_size = 0.5
max_raycast_distance = 100.0

ply = o3d.io.read_point_cloud("dataset/tree.ply")
ply.paint_uniform_color([0.5, 0.5, 0.5])  # Set uniform color for visualization

min_bound = ply.get_min_bound()
max_bound = ply.get_max_bound()

points_np = np.asarray(ply.points)
radius = voxel_size / 2
voxel_indices = np.floor((points_np - min_bound) / voxel_size).astype(int)
unique_indices = np.unique(voxel_indices, axis=0)
voxel_centers = min_bound + (unique_indices + 0.5) * voxel_size

voxel_lowers = voxel_centers - radius
voxel_uppers = voxel_centers + radius

lowers = wp.from_numpy(voxel_lowers, dtype=wp.vec3)
uppers = wp.from_numpy(voxel_uppers, dtype=wp.vec3)
centers = wp.from_numpy(voxel_centers, dtype=wp.vec3)

bvh = wp.Bvh(lowers, uppers)


@wp.func
def raycast(
    bvh_id: wp.uint64,
    centers: wp.array(dtype=wp.vec3),
    start: wp.vec3,
    direction: wp.vec3,
) -> wp.float32:
    query = wp.bvh_query_ray(bvh_id, start, direction)
    distance = max_raycast_distance
    bounds_nr = wp.int32(0)
    while wp.bvh_query_next(query, bounds_nr):
        distance = wp.min(distance, wp.length(centers[bounds_nr] - start))
    return distance


@wp.kernel
def perform_raycast(bvh_id: wp.uint64, centers: wp.array(dtype=wp.vec3)):
    start = wp.vec3(0.0, 0.0, 0.0)
    dir = wp.normalize(wp.vec3(0.0, 0.0, -1.0))
    distance = raycast(bvh_id, centers, start, dir)

    # print the distance for demonstration purposes
    wp.print("Raycast distance:")
    wp.print(distance)


def main():

    wp.launch(kernel=perform_raycast, dim=1, inputs=[bvh.id, centers])
    pass

    voxel_ply = o3d.geometry.PointCloud()
    voxel_ply.points = o3d.utility.Vector3dVector(voxel_centers)
    voxel_ply.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )  # Set uniform color for visualization

    o3d.visualization.draw_geometries([voxel_ply])


if __name__ == "__main__":
    main()
