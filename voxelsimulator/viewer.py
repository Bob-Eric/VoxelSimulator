"""Optional interactive previews. The simulation core never opens a window."""

import numpy as np


def show_depth(frame):
    import cv2

    image = np.nan_to_num(frame.values)
    pixels = (255 * image / max(1e-6, float(image.max()))).astype(np.uint8)
    color = cv2.applyColorMap(pixels, cv2.COLORMAP_TURBO)
    color[~frame.valid] = 0
    cv2.imshow("Axial depth", color)
    return cv2.waitKey(1) != 27


def show_scene(scene, frames):
    import cv2
    import open3d as o3d

    def cloud(points, color):
        geometry = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        geometry.paint_uniform_color(color)
        return geometry

    cv2.destroyAllWindows()
    geometries = [cloud(scene.centers, [0.6, 0.6, 0.6])]
    for name, frame in frames.items():
        axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.4)
        axis.rotate(frame.pose.rotation, center=(0, 0, 0))
        axis.translate(frame.pose.translation)
        geometries.append(axis)
        color = [0, 0.6, 1] if name == "camera" else [1, 0.3, 0]
        geometries.append(cloud(frame.points(world=True), color))
    o3d.visualization.draw_geometries(geometries)
