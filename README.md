# VoxelSimulator

基于 Python 和 [Warp](https://github.com/NVIDIA/warp) 的深度相机与旋转式激光雷达仿真器。根据静态体素地图和机体位姿生成深度图、距离图及三维点云。支持 CPU 和 NVIDIA CUDA，无需 ROS。

[配置与数据格式](docs/usage.md) · [性能测试](docs/benchmark.md) · [开发计划](ROADMAP.md)

![森林巡航中的三维点云、相机深度图和激光雷达距离图](docs/media/patrol.webp)

[森林巡航](examples/patrol.json)（RTX 4060 Laptop，动图 10 FPS）。左侧为三维点云与机体轨迹，右侧为深度图和 360° 雷达距离图。单帧耗时含数据回传，不含点云转换和绘制。

## 快速开始

在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 启动预览。默认使用 Python 3.12，首次运行时安装依赖并编译 Warp 内核。

```sh
uv run voxelsim --config examples/patrol.json --show
```

| [北门点云](examples/north_gate.json) · 相机下倾 45° · CUDA | [封闭房间](voxelsimulator/scenes.py) · 16 线雷达 · CPU |
| --- | --- |
| [![北门点云与相机视锥](docs/media/north-gate.png)](docs/media/north-gate.png) | [![室内激光雷达扫描线](docs/media/room.png)](docs/media/room.png) |

```sh
uv run voxelsim --config examples/north_gate.json --show
uv run voxelsim --scene room --device cpu --show
```

## Python 接口

```python
from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator, VoxelMap

scene = VoxelMap.from_ply("data/north_gate.ply", voxel_size=0.03, scale=0.1)
sim = Simulator(scene)
sim.add("front", DepthCamera(), mount=Pose.from_rpy(rpy_deg=(0, 45, 0)))
sim.add("lidar", RotatingLidar())

frames = sim.step(0.0, Pose([0, 1, 1]))
depth = frames["front"].values               # (90, 160)
ranges = frames["lidar"].values              # (16, 360)
points = frames["lidar"].points(world=True)  # (N, 3)
```

相机输出沿光轴的深度，雷达输出沿射线的距离。单位为米，无效值为 `NaN`。`points(world=True)` 仅返回世界坐标系下的有效点。

## 数据导出

```sh
uv run voxelsim --config examples/north_gate.json --output runs/gate --png
```

[北门示例](examples/north_gate.json)在 1 秒内采样 101 个位姿（含首尾，步长 10 ms），输出 34 帧相机数据（33 Hz）和 11 帧雷达数据（10 Hz）。`--output` 指定新目录，`--png` 额外导出 16 位深度图。
