# 配置与数据格式

[项目首页](../README.md) · [性能测试](benchmark.md)

## 命令行

```sh
uv run voxelsim --config examples/north_gate.json --show
```

| 参数 | 说明 |
| --- | --- |
| `--config PATH` | JSON 配置文件。地图路径相对于配置文件所在目录 |
| `--scene NAME` | 内置场景，默认 `room`。与 `--config` 互斥 |
| `--device DEVICE` | `auto` 优先使用 CUDA，其次为 CPU。可指定 `cpu`、`cuda` 或 `cuda:N` |
| `--frames N` | 覆盖采样步数，不适用于显式轨迹 |
| `--output DIR` | 新建数据集目录。相对路径以当前工作目录为基准 |
| `--png` | 额外导出相机深度图，依赖 `--output` |
| `--show` | 循环预览。与 `--output` 同时使用时，先完成一次采集，再启动预览 |

## 地图与传感器

单相机配置示例，配置文件位于 `examples/` 目录。

```json
{
  "scene": {
    "ply": "../data/north_gate.ply",
    "scale": 0.1,
    "voxel_size": 0.03,
    "min_points": 1
  },
  "xyz": [0, 1, 1],
  "camera": {"mount": {"rpy_deg": [0, 45, 0]}},
  "lidar": null
}
```

- **PLY 点云**　`scale` 控制坐标缩放，`voxel_size` 指定体素边长（米），`min_points` 指定占据阈值（点数）。网格原点取缩放后各轴最小值。求交使用 `float32`，地理坐标宜先转换为局部坐标。
- **NPZ 地图**　`scene.npz` 指定体素地图路径，保留原网格参数。
- **内置场景**　`scene.kind` 可选 `room`、`pillars`、`walls`、`forest` 和 `cave`，体素边长为 0.025～0.5 m。
- **镜像扩展**　`scene.mirror_copies` 默认为 0。设为 1 时沿 XY 平面镜像拼接为 3 × 3 的地图。

`camera` 和 `lidar` 省略时启用默认模型，设为 `null` 时禁用。模型参数位于 `model` 字段，参见[高清相机配置](../examples/camera_hd.json)。

| 传感器 | 默认参数 | `frame.values` 排列 |
| --- | --- | --- |
| 深度相机 | 160 × 90，fx = fy = 80，主点 (80, 45) | 行向下，列向右 |
| 激光雷达 | 16 线，水平角分辨率 1° | 行按仰角从 −15° 至 +15° 排列，列从 +X 起向 +Y 旋转一周 |

## 坐标与测量

采用右手坐标系，X 向前、Y 向左、Z 向上。机体位姿相对于世界坐标系，传感器安装位姿 `mount` 相对于机体坐标系。`rpy_deg` 依次为滚转角、俯仰角和偏航角（度），旋转矩阵为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。正俯仰角使前向相机下倾。

传感器共享静态包围体层次结构（BVH）。射线取首个占据体素的入口交点，起点在体素内时入口距离为 0。单帧位姿固定，不模拟扫描运动畸变。

相机按光轴深度裁剪，雷达按射线距离裁剪。有效区间为 `[minimum, maximum)`，默认 `[0.1, 20)` m。盲区内的物体仍遮挡后方物体。

| `Frame` 接口 | 含义 |
| --- | --- |
| `timestamp` | 仿真时间（秒） |
| `values`、`valid` | 测量数组（米，无效值为 `NaN`）及同形状的布尔掩码 |
| `points(world=False)` | 按行提取有效点，默认使用传感器坐标系。`world=True` 使用世界坐标系 |
| `render_ms` | 从计算传感器位姿到 NumPy 数组可用的耗时（毫秒）。首帧可能包含编译时间。该值不写入数据集，文件载入后为 `None` |

## 采样与轨迹

```python
from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator
from voxelsimulator.scenes import generate

sim = Simulator(generate("room"), device="auto")
sim.add("front", DepthCamera(), hz=33)
sim.add("scan", RotatingLidar(), hz=10)

for i in range(101):
    body = Pose([i * 0.01, 0, 1.5])
    frames = sim.step(i / 100, body)
    if "front" in frames:
        depth = frames["front"].values
    if "scan" in frames:
        xyz = frames["scan"].points(world=True)
```

`sim.step(timestamp, body)` 接受非递减时间戳（秒）。首次调用采集全部传感器，后续仅返回到达采样时刻的帧。未指定 `hz` 时每步采样。跨越多个周期时只采集当前位姿。`sim.reset()` 重置调度，`sim.render("front", body)` 独立采集单帧，不改变调度。

| 模式 | 配置 |
| --- | --- |
| [匀速运动](../examples/north_gate.json) | `xyz`、`velocity`、`dt`、`frames` 分别指定初始位置、速度、时间步长和步数 |
| [显式轨迹](../examples/forest.json) | `trajectory` 按时间顺序指定各步位姿，采集时不插值 |
| [随机位姿](../examples/samples.json) | `sample` 指定随机种子、位姿范围和最小间距。仅检查机体原点与障碍物的距离，不检查机体外形、安装偏移或点间路径 |

## 预览

预览轨迹独立于采集轨迹。默认沿椭圆运动，周期为 12 s。多路点 `trajectory` 要求时间严格递增，预览时插值并往返播放。预览不检查碰撞。

三维视图显示机体轨迹（青色）、传感器朝向（白色箭头）和抽稀点云。导出保留原始分辨率。二维图像以暖色表示近距离、冷色表示远距离、黑色表示无效值。雷达图上方对应高仰角。

预览统一按宽 × 高标注原始分辨率。[森林巡航](../examples/patrol.json)的深度图为 480 × 270，雷达距离图为 720 × 32（每线采样数 × 线数）。采样数包含无回波的射线。

| 操作 | 输入 |
| --- | --- |
| 旋转、平移、缩放 | 左键拖动、右键拖动、滚轮 |
| 暂停或继续 | 空格 |
| 重置视角 | `R` |
| 退出 | `Esc` 或 `Q` |

## 数据集

```sh
uv run voxelsim --config examples/north_gate.json --output runs/gate --png
uv run voxelsim --config runs/gate/config.json
```

`runs/gate/config.json` 引用导出的体素地图，重新仿真时无需原始 PLY 文件。

| 文件 | 内容 |
| --- | --- |
| `scene.npz`、`config.json` | 体素索引、网格原点、体素边长及仿真配置 |
| `trajectory.json` | 各步时间戳、机体位置、旋转矩阵与采样传感器列表 |
| `000000_camera.npz`、`000000_lidar.npz` | 测量数组、标定参数、世界位姿及时间戳。雷达另存传感器坐标系下的 XYZ 点云 |
| `000000_camera.png` | 16 位单通道深度图，单位为毫米，0 表示无效 |

文件编号对应机体步号，低频传感器的编号可能不连续。有效深度取整后超出 1～65535 mm 时，须使用 NPZ 格式并省略 `--png`。

```python
from voxelsimulator import load_frame

scan = load_frame("runs/gate/000000_lidar.npz")
points = scan.points(world=True)
```

旧版以体素中心距离作为测量值，以最大量程表示无效值。旧版归一化 PNG 与当前毫米编码不兼容。
