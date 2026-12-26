"""OpenCV split view with an orbitable orthographic world and sensor rasters."""

import cv2
import numpy as np

from .sensors import DepthCamera

WIDTH, HEIGHT, SPLIT = 1440, 820, 880
# OpenCV colors are BGR. Use a common metric scale for the world and both images.
BG = (25, 18, 12)
PANEL = (34, 26, 19)
LINE = (61, 49, 39)
TEXT = (247, 242, 230)
MUTED = (181, 161, 140)
MINT = (195, 226, 74)
GOLD = (95, 199, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA


def _text(image, label, xy, size=0.52, color=TEXT, thickness=1):
    cv2.putText(image, label, xy, FONT, size, color, thickness, AA)


def _palette():
    # Near surfaces are warm, distant returns are blue. Black means no return.
    anchors = np.array(
        [
            [80, 114, 255],
            [81, 217, 255],
            [145, 233, 125],
            [240, 200, 41],
            [237, 105, 65],
            [136, 53, 74],
        ]
    )
    return np.stack(
        [
            np.interp(np.linspace(0, len(c) - 1, 256), np.arange(len(c)), c)
            for c in anchors.T
        ],
        axis=1,
    ).astype(np.uint8)


COLORS = _palette()


def _colors(values, limit):
    index = np.clip(np.nan_to_num(values) * (255 / limit), 0, 255).astype(np.uint8)
    pixels = COLORS[index]
    pixels[~np.isfinite(values)] = (15, 11, 7)
    return pixels


def _line(image, points, color, width=1, closed=False):
    cv2.polylines(image, [np.asarray(points, dtype=np.int32)], closed, color, width, AA)


class Viewer:
    def __init__(self, scene, track, device):
        self.device = device
        self.track = track
        self.count = len(scene.indices)
        self.map_points = scene.centers[:: max(1, int(np.ceil(self.count / 150000)))]
        low = np.minimum(self.map_points.min(axis=0), track.min(axis=0))
        high = np.maximum(self.map_points.max(axis=0), track.max(axis=0))
        self.center = (low + high) / 2
        self.span = max(float(np.linalg.norm(high - low)), scene.voxel_size)
        self.limit = max(1, int(np.ceil(self.span * 0.65)))
        self.drag = None
        self.reset()

    def reset(self):
        self.azimuth, self.elevation, self.zoom = 0.56, 0.59, 1.0
        self.pan = np.zeros(2)
        self.drag = None
        self.background = None

    def mouse(self, event, x, y, flags, _userdata):
        if event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.drag = None
        elif event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) and x < SPLIT:
            self.drag = x, y
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            dx, dy = x - self.drag[0], y - self.drag[1]
            self.drag = x, y
            if flags & cv2.EVENT_FLAG_RBUTTON:
                self.pan += [dx, dy]
            else:
                self.azimuth += dx * 0.008
                self.elevation = np.clip(self.elevation + dy * 0.008, -1.53, 1.53)
            self.background = None
        elif event == cv2.EVENT_MOUSEWHEEL and x < SPLIT:
            self.zoom = np.clip(self.zoom * (1.12 if flags > 0 else 1 / 1.12), 0.25, 8)
            self.background = None

    def project(self, xyz):
        return np.rint(
            (xyz - self.center) @ self.basis * self.scale + self.offset
        ).astype(np.int32)

    def _map(self):
        # Cache the static world until the orbit changes. Basis columns are
        # screen right and down. World Z is up.
        a, e = self.azimuth, self.elevation
        self.basis = np.array(
            [
                [np.cos(a), -np.sin(a) * np.sin(e)],
                [-np.sin(a), -np.cos(a) * np.sin(e)],
                [0, -np.cos(e)],
            ]
        )
        self.scale = self.zoom * 800 / self.span
        self.offset = np.array([SPLIT / 2, 343]) + self.pan
        image = np.full((690, SPLIT, 3), BG, np.uint8)
        points = self.map_points
        z = points[:, 2]
        heights = (z - z.min()) / max(1e-6, np.ptp(z))
        color = np.array([58, 44, 31]) + heights[:, None] * [60, 48, 37]
        xy = self.project(points)
        inside = self._inside(xy, image)
        x, y = xy[inside].T
        image[y, x] = color[inside]
        image = cv2.dilate(image, np.ones((2, 2), np.uint8))
        # Orientation triad stays pinned in the corner while the user rotates.
        for vector, label, tint in zip(
            self.basis, "XYZ", [(96, 121, 243), MINT, (255, 170, 96)]
        ):
            end = (np.array([68, 615]) + vector * 35).astype(int)
            cv2.arrowedLine(image, (68, 615), end, tint, 2, AA, tipLength=0.22)
            _text(image, label, end + (vector * 13).astype(int) + (-4, 4), 0.4, tint)
        self.background = image

    @staticmethod
    def _inside(xy, image):
        return (
            (xy[:, 0] >= 0)
            & (xy[:, 0] < image.shape[1])
            & (xy[:, 1] >= 0)
            & (xy[:, 1] < image.shape[0])
        )

    def _returns(self, layer, frame):
        # Subsample only the 3D display. Keep full-resolution data in the image.
        stride = max(1, int(np.ceil(np.sqrt(frame.values.size / 30000))))
        values = frame.values[::stride, ::stride]
        mask = np.isfinite(values)
        rays = frame.sensor.directions[::stride, ::stride][mask]
        distance = values[mask, None]
        if isinstance(frame.sensor, DepthCamera):
            distance = distance / rays[:, :1]
        points = frame.pose.transform(rays * distance)
        xy = self.project(points)
        visible = self._inside(xy, layer)
        x, y = xy[visible].T
        layer[y, x] = _colors(values[mask][visible], self.limit)

    def _sensor(self, image, frame):
        sensor, pose = frame.sensor, frame.pose
        origin = self.project(pose.translation)
        unit = np.clip(self.scale * self.span * 0.077, 42, 115) / self.scale
        if isinstance(sensor, DepthCamera):
            # Draw the actual pinhole frustum (including an off-centre principal point).
            corners = sensor.directions[[0, 0, -1, -1], [0, -1, -1, 0]]
            corners = corners / corners[:, :1]
            rim = self.project(
                pose.transform(corners * unit / np.linalg.norm(corners, axis=1).max())
            )
            for ink, width in [(BG, 4), (GOLD, 2)]:
                _line(image, rim, ink, width, True)
                for point in rim:
                    cv2.line(image, origin, point, ink, width, AA)
            # A small solid camera body behind the pinhole stays visible over returns.
            box = np.array(
                [
                    [x, y, z]
                    for x in (-0.34, 0)
                    for y in (-0.21, 0.21)
                    for z in (-0.15, 0.15)
                ]
            )
            hull = cv2.convexHull(self.project(pose.transform(box * unit)))
            cv2.fillConvexPoly(image, hull, GOLD, AA)
            _line(image, hull, BG, 2, True)
        else:
            angles = np.linspace(0, 2 * np.pi, 41)
            ring = np.stack(
                [np.cos(angles), np.sin(angles), np.zeros_like(angles)], axis=1
            )
            scan = self.project(pose.transform(ring * unit * 0.38))
            _line(image, scan, BG, 5)
            _line(image, scan, MINT, 2)
        end = self.project(pose.translation + pose.rotation[:, 0] * unit * 1.3)
        cv2.arrowedLine(image, origin, end, BG, 5, AA, tipLength=0.18)
        cv2.arrowedLine(image, origin, end, TEXT, 2, AA, tipLength=0.18)
        cv2.circle(image, origin, 7, BG, -1, AA)
        cv2.circle(image, origin, 5, GOLD, -1, AA)

    def _raster(self, image, frame, top, height):
        left, width = SPLIT + 32, WIDTH - SPLIT - 64
        camera = isinstance(frame.sensor, DepthCamera)
        title = "Camera depth" if camera else "LiDAR range"
        rows, cols = frame.values.shape
        _text(image, title, (left, top), 0.68, TEXT, 2)
        _text(image, f"{cols} x {rows}", (left + width - 125, top), 0.51, MUTED)
        if camera:
            factor = min(height / rows, width / cols)
            w, h = max(1, round(cols * factor)), max(1, round(rows * factor))
        else:
            # Increasing elevation points upward. Enlarge scan rows for readability.
            w, h = width, height
        values = frame.values if camera else frame.values[::-1]
        pixels = cv2.resize(values, (w, h), interpolation=cv2.INTER_NEAREST)
        x = left + (width - w) // 2
        y = top + 21 + (height - h) // 2
        image[y : y + h, x : x + w] = _colors(pixels, self.limit)
        cv2.rectangle(image, (x - 1, y - 1), (x + w, y + h), LINE)
        label = f"{frame.valid.sum():,} valid    /    {100 * frame.valid.mean():.1f}%"
        _text(image, label, (left, top + height + 48), 0.51, MUTED)
        _text(
            image,
            f"{frame.timestamp:7.2f} s",
            (left + width - 90, top + height + 48),
            0.49,
            MINT,
        )

    def draw(self, frames, seconds, paused=False):
        if self.background is None:
            self._map()
        image = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
        world = image[70:760, :SPLIT]
        world[:] = self.background
        layer = np.zeros_like(world)
        for frame in frames.values():
            self._returns(layer, frame)
        layer = cv2.dilate(layer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        cv2.copyTo(layer, layer[:, :, 0], world)
        path = self.project(self.track)
        _line(world, path, BG, 4)
        _line(world, path, MINT, 2)
        for frame in reversed(frames.values()):
            self._sensor(world, frame)
        image[70:760, SPLIT:] = PANEL
        if len(frames) == 2:
            self._raster(image, frames["camera"], 118, 279)
            self._raster(image, frames["lidar"], 510, 100)
        else:
            frame = next(iter(frames.values()))
            self._raster(image, frame, 185, 320)
            x, y, z = frame.pose.translation
            _text(
                image,
                f"XYZ    {x:.2f}    {y:.2f}    {z:.2f} m",
                (SPLIT + 32, 611),
                0.55,
                TEXT,
            )
        left, right = SPLIT + 32, WIDTH - 32
        image[695:706, left:right] = cv2.resize(COLORS[None], (right - left, 11))
        _text(image, "0 m", (left, 733), 0.47, MUTED)
        _text(image, "Black = no return", (left + 165, 733), 0.45, MUTED)
        _text(image, f"{self.limit} m+", (right - 62, 733), 0.47, MUTED)
        for y in [69, 759]:
            cv2.line(image, (0, y), (WIDTH, y), LINE)
        _text(image, "VoxelSimulator", (30, 45), 0.87, TEXT, 2)
        _text(
            image,
            f"{self.device.upper()}    /    {self.count:,} voxels",
            (285, 43),
            0.53,
            MUTED,
        )
        cv2.circle(image, (1195, 36), 5, GOLD if paused else MINT, -1, AA)
        _text(
            image,
            "PAUSED" if paused else "LIVE",
            (1210, 43),
            0.53,
            GOLD if paused else MINT,
        )
        _text(image, f"{seconds:8.2f} s", (1303, 43), 0.54)
        _text(image, "3D  /  World", (30, 109), 0.58)
        _text(image, "Flight path", (30, 137), 0.49, MINT)
        _text(image, "Sensor", (147, 137), 0.49, GOLD)
        _text(
            image,
            "Drag  Rotate      Right drag  Pan      Wheel  Zoom      R  Reset view",
            (30, 797),
            0.53,
            MUTED,
        )
        _text(image, "Space  Resume" if paused else "Space  Pause", (left, 797), 0.53)
        _text(image, "Esc  Close", (right - 98, 797), 0.53)
        return image
