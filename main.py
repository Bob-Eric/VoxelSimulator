import time

import numpy as np
import open3d as o3d
import warp as wp

from core.raycast_kernel import RaycastBVHKernel
from dataset.map_loader import VoxelMapLoader

wp.set_device("cpu")
wp.config.enable_backward = False
np.random.seed(42)  # For reproducibility

voxel_size = 0.1
max_dist = 20.0
null_dist = -1.0

map_loader = VoxelMapLoader(voxel_size)
map_loader.load_ply("data/tree.ply", scale=0.1)
min_bound, max_bound = map_loader.get_bounds()
voxel_centers = map_loader.voxelize()

raycaster = RaycastBVHKernel(voxel_size, max_dist, null_dist)
raycaster.build_bvh(voxel_centers)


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
    raycaster.raycast(start[:1], direction[:1], distances[:1])  # Warm-up
    wp.synchronize()  # 确保所有计算完成
    count = 10
    start_time = time.time()
    for _ in range(count):
        raycaster.raycast(start, direction, distances)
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
    MAX_ARROWS = 10  # 最多显示10条射线
    for i in range(min(len(start), MAX_ARROWS)):
        if distances.numpy()[i] < 0 or np.allclose(direction[i], -1.0):
            continue  # 跳过无效射线
        arrow = create_arrow(start[i], direction[i], length=distances.numpy()[i])
        arrows.append(arrow)

    o3d.visualization.draw_geometries([voxel_ply, axis] + arrows)


if __name__ == "__main__":
    main()
