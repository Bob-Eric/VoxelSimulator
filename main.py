import numpy as np
import open3d as o3d
import warp as wp

wp.init()

voxel_size = 0.25

ply = o3d.io.read_point_cloud("dataset/tree.ply")

min_bound = ply.get_min_bound()
max_bound = ply.get_max_bound()


def main():

    pass


if __name__ == "__main__":
    main()
