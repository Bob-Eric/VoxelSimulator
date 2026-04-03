from typing import Optional

import cv2
import numpy as np
import open3d as o3d


class Visualizer:
    @staticmethod
    def create_arrow(start: np.ndarray, direction: np.ndarray, length=1.0):
        arrow = o3d.geometry.TriangleMesh.create_arrow(
            cylinder_radius=0.02,
            cone_radius=0.04,
            cylinder_height=length * 0.8,
            cone_height=length * 0.2,
        )
        # 箭头的默认方向是 [0, 0, 1]，需要旋转到目标方向
        direction = direction / np.linalg.norm(direction)
        z_axis = np.array([0, 0, 1])
        rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz(
            np.zeros(3)
        )  # 初始化

        if not np.allclose(z_axis, direction):
            if np.allclose(z_axis, -direction):
                rotation_matrix = o3d.geometry.get_rotation_matrix_from_xyz(
                    [np.pi, 0, 0]
                )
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

    @staticmethod
    def visualize_scene(
        voxel_centers: np.ndarray,
        ray_starts: Optional[np.ndarray] = None,
        ray_dirs: Optional[np.ndarray] = None,
        ray_distances: Optional[np.ndarray] = None,
        max_arrows: int = 10,
        paint_color: list = [1, 0, 0],
        arrow_size: float = 0.5,
    ):
        geometries = []

        voxel_ply = o3d.geometry.PointCloud()
        voxel_ply.points = o3d.utility.Vector3dVector(voxel_centers)
        voxel_ply.paint_uniform_color(paint_color)
        geometries.append(voxel_ply)

        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=arrow_size, origin=[0, 0, 0]
        )
        geometries.append(axis)

        if (
            ray_starts is not None
            and ray_dirs is not None
            and ray_distances is not None
        ):
            num_rays = min(len(ray_starts), len(ray_dirs), len(ray_distances))
            num_rays = min(num_rays, max_arrows)
            for i in range(num_rays):
                if ray_distances[i] <= 0:
                    continue  # Skip rays that didn't hit anything
                start = ray_starts[i]
                direction = ray_dirs[i]
                distance = ray_distances[i]
                arrow = Visualizer.create_arrow(start, direction, length=distance)
                geometries.append(arrow)

        o3d.visualization.draw_geometries(geometries)

    @staticmethod
    def show_distance_image(
        ray_distances: np.ndarray,
        width: int,
        height: int,
        max_distance: float = 20.0,
        scale: float = 1.0,
    ):
        distance_image = ray_distances.reshape((height, width))
        distance_image = np.clip(distance_image / max_distance, 0, 1)
        distance_image = (distance_image * 255).astype(np.uint8)
        distance_image = cv2.resize(
            distance_image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_NEAREST,
        )
        color_image = cv2.applyColorMap(distance_image, cv2.COLORMAP_TURBO)

        cv2.imshow("Distance Image", color_image)
        cv2.waitKey(1)
