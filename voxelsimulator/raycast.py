"""One static BVH per scene. Only the pose changes between launches."""

import numpy as np
import warp as wp

# Warp uses explicit scalar constructors for variables modified in dynamic loops.
# ruff: noqa: UP018


@wp.func
def _entry(
    origin: wp.vec3, direction: wp.vec3, lower: wp.vec3, upper: wp.vec3, limit: float
):
    # Exact slab test on the unpadded voxel. A ray inside a solid starts at 0.
    near = float(0.0)
    far = limit
    for axis in range(3):
        if wp.abs(direction[axis]) < 1.0e-12:
            if origin[axis] < lower[axis] or origin[axis] > upper[axis]:
                return limit
        else:
            a = (lower[axis] - origin[axis]) / direction[axis]
            b = (upper[axis] - origin[axis]) / direction[axis]
            near = wp.max(near, wp.min(a, b))
            far = wp.min(far, wp.max(a, b))
    if far < near:
        return limit
    return near


@wp.kernel(enable_backward=False)
def _cast(
    tree: wp.uint64,
    lower: wp.array(dtype=wp.vec3),
    upper: wp.array(dtype=wp.vec3),
    local: wp.array(dtype=wp.vec3),
    rotation: wp.mat33,
    origin: wp.vec3,
    camera: bool,
    minimum: float,
    maximum: float,
    output: wp.array(dtype=float),
):
    i = wp.tid()
    ray = local[i]
    direction = rotation * ray
    # Convert axial camera limits to distances along this particular ray.
    scale = float(1.0)
    if camera:
        scale = ray[0]
    best = maximum / scale
    query = wp.bvh_query_ray(tree, origin, direction)
    index = wp.int32(0)
    hit = bool(False)
    while wp.bvh_query_next(query, index, best):
        t = _entry(origin, direction, lower[index], upper[index], best)
        if t < best:
            best = t
            hit = True
    value = best * scale
    # A near obstruction still occludes objects behind it.
    if hit and value >= minimum and value < maximum:
        output[i] = value
    else:
        output[i] = wp.nan


class Raycaster:
    def __init__(self, scene, device):
        if device == "auto":
            device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.device = wp.get_device(device)
        low, high = scene.bounds()
        self.lower = self.upload(low)
        self.upper = self.upload(high)
        # Keep parallel rays on a face inside the broad-phase box. This avoids
        # zero times infinity in BVH tests. The exact slab test removes padding.
        pad = np.maximum(1e-6, np.maximum(abs(low), abs(high)) * 2e-7)
        self.tree = wp.Bvh(self.upload(low - pad), self.upload(high + pad))

    def upload(self, vectors):
        return wp.array(vectors, dtype=wp.vec3, device=self.device)

    def render(self, rays, pose, camera, minimum, maximum, output):
        wp.launch(
            _cast,
            dim=len(rays),
            device=self.device,
            inputs=[
                self.tree.id,
                self.lower,
                self.upper,
                rays,
                wp.mat33(*pose.rotation.ravel()),
                wp.vec3(*pose.translation),
                camera,
                minimum,
                maximum,
            ],
            outputs=[output],
        )
        # CUDA already copies to host. Only CPU arrays alias the reusable buffer.
        values = output.numpy()
        return values.copy() if self.device.is_cpu else values
