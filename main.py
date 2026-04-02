import time

import numpy as np
import open3d as o3d
import warp as wp

wp.set_device("cuda")

voxel_size = 0.1
max_raycast_distance = 20.0

ply = o3d.io.read_point_cloud("dataset/tree.ply")
ply.paint_uniform_color([0.5, 0.5, 0.5])  # Set uniform color for visualization

ply.points = o3d.utility.Vector3dVector(
    np.asarray(ply.points) * 0.1
)  # Scale down for better visualization

min_bound = ply.get_min_bound()
max_bound = ply.get_max_bound()

points_np = np.asarray(ply.points)
radius = voxel_size / 2
voxel_indices = np.floor((points_np - min_bound) / voxel_size).astype(int)
unique_indices = np.unique(voxel_indices, axis=0)
voxel_centers = min_bound + (unique_indices + 0.5) * voxel_size

print(f"Total voxels: {len(voxel_centers)}")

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
    while wp.bvh_query_next(query, bounds_nr, max_raycast_distance):
        # distance = wp.min(distance, wp.length(centers[bounds_nr] - start))
        distance = wp.min(distance, wp.length(centers[bounds_nr] - start))
    return distance


@wp.kernel
def perform_raycast(
    bvh_id: wp.uint64,
    centers: wp.array(dtype=wp.vec3),
    start: wp.array(dtype=wp.vec3),
    direction: wp.array(dtype=wp.vec3),
    distances: wp.array(dtype=wp.float32),
):
    tid = wp.tid()
    distance = raycast(bvh_id, centers, start[tid], direction[tid])
    distances[tid] = distance


def create_arrow(start, direction, length=1.0):
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=0.02,
        cone_radius=0.04,
        cylinder_height=length * 0.8,
        cone_height=length * 0.2,
    )
    # 箭头的默认方向是 [0, 0, 1]，需要旋转到目标方向
    direction = direction / np.linalg.norm(direction)
    z_axis = np.array([0, 0, 1])
    rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz(np.zeros(3))  # 初始化

    if not np.allclose(z_axis, direction):
        if np.allclose(z_axis, -direction):
            rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz([np.pi, 0, 0])
        else:
            v = np.cross(z_axis, direction)
            c = np.dot(z_axis, direction)
            s = np.linalg.norm(v)
            kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
            rotation_matrix = np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s**2))

    arrow.rotate(rotation_matrix, center=[0, 0, 0])
    arrow.translate(start)
    arrow.paint_uniform_color([0, 1, 0])  # 绿色
    return arrow


def main():

    dim = 30

    start = (
        np.random.rand(dim, 3).astype(np.float32) * (max_bound - min_bound) + min_bound
    )
    direction = np.random.rand(dim, 3).astype(np.float32)
    direction /= np.linalg.norm(
        direction, axis=1, keepdims=True
    )  # Normalize directions
    distances = np.zeros(dim, dtype=np.float32)
    distances = wp.from_numpy(distances, dtype=wp.float32)

    start = wp.from_numpy(start, dtype=wp.vec3)
    direction = wp.from_numpy(direction, dtype=wp.vec3)
    wp.launch(
        kernel=perform_raycast,
        dim=1,
        inputs=[bvh.id, centers, start, direction],
        outputs=[distances],
    )
    wp.synchronize()  # 确保所有计算完成
    count = 100
    start_time = time.time()
    for _ in range(count):
        wp.launch(
            kernel=perform_raycast,
            dim=dim,
            inputs=[bvh.id, centers, start, direction],
            outputs=[distances],
        )
    wp.synchronize()
    end_time = time.time()
    print("Raycast distances:", distances.numpy())
    print(
        f"Average raycast time over {count} runs: {(end_time - start_time) / count:.6f} seconds"
    )

    voxel_ply = o3d.geometry.PointCloud()
    voxel_ply.points = o3d.utility.Vector3dVector(voxel_centers)
    voxel_ply.paint_uniform_color(
        [1.0, 0.0, 0.0]
    )  # Set uniform color for visualization

    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])

    # 创建箭头用于可视化
    arrows = []
    start = start.numpy()
    direction = direction.numpy()
    for i in range(len(start)):
        arrow = create_arrow(start[i], direction[i], length=distances.numpy()[i])
        arrows.append(arrow)

    o3d.visualization.draw_geometries([voxel_ply, axis] + arrows)


if __name__ == "__main__":
    main()
