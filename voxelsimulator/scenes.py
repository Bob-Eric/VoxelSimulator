"""Small deterministic example scenes in metres, with a free corridor along X."""

import numpy as np

from .scene import VoxelMap, _check_size


def generate(kind="room", *, voxel_size=0.1, seed=42, count=12, tree=None):
    """Generate a 20 x 16 m scene. A tree PLY is optional for the forest."""
    _check_size(voxel_size)
    if not 0.025 <= voxel_size <= 0.5:
        raise ValueError("example scenes support 0.025 to 0.5 metre voxels")
    if not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    rng = np.random.default_rng(seed)
    size = voxel_size
    nx, ny, nz = np.rint(np.array([20, 16, 5]) / size).astype(int)
    origin = np.array([-nx // 2, -ny // 2, 0]) * size
    blocks = []

    def box(start, shape):
        cells = np.indices(shape).reshape(3, -1).T
        blocks.append(cells + start)

    box((0, 0, 0), (nx, ny, 1))
    if kind == "room":
        box((0, 0, nz - 1), (nx, ny, 1))
        for i in (0, nx - 1):
            box((i, 0, 0), (1, ny, nz))
        for j in (0, ny - 1):
            box((0, j, 0), (nx, 1, nz))
    elif kind in ("pillars", "walls", "forest"):
        model = None
        if kind == "forest" and tree is not None:
            model = VoxelMap.from_ply(tree, size, scale=0.35).centers
        for _ in range(count):
            x = rng.uniform(-8, 8)
            y = rng.choice([-1, 1]) * rng.uniform(3, 6)
            i, j = np.rint(([x, y] - origin[:2]) / size).astype(int)
            h = round(rng.uniform(2.5, 4.5) / size)
            width = max(1, round(rng.uniform(0.3, 1) / size))
            if kind == "walls":
                span = round(3 / size)
                box((i - span // 2, j, 0), (span, 1, h))
            elif model is not None:
                blocks.append(np.floor((model + [x, y, 0] - origin) / size).astype(int))
            else:
                box((i, j, 0), (width, width, h))
                if kind == "forest":
                    radius = round(1.3 / size)
                    sphere = np.indices((2 * radius + 1,) * 3).reshape(3, -1).T - radius
                    blocks.append(
                        sphere[(sphere**2).sum(axis=1) <= radius**2] + [i, j, h]
                    )
    elif kind == "cave":
        # Smooth seeded height field for floor and ceiling, with open space between.
        x, y = np.indices((nx, ny))
        noise = np.zeros((nx, ny))
        for frequency in (1, 2, 4, 8):
            phase = rng.uniform(0, 2 * np.pi, 2)
            noise += (
                np.sin(phase[0] + x * frequency * size)
                * np.cos(phase[1] + y * frequency * size)
                / frequency
            )
        for height in (0.5 + 0.23 * noise, 4 + 0.5 * noise):
            blocks.append(
                np.column_stack((x.ravel(), y.ravel(), np.rint(height.ravel() / size)))
            )
    else:
        raise ValueError(f"unknown scene: {kind}")
    indices = np.unique(np.vstack(blocks).astype(np.int64), axis=0)
    return VoxelMap(indices, size, origin)
