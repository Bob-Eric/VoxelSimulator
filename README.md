# VoxelSimulator

用 Python 和 [Warp](https://github.com/NVIDIA/warp) 在点云地图上模拟深度相机和旋转式激光雷达。给定机体位姿，就能得到深度图、雷达距离图和三维点云。支持 CPU 和 NVIDIA GPU，无需 ROS。

![相机和 32 线激光雷达在森林中巡航，左侧为三维点云，右侧为同步更新的深度图和距离图](docs/media/patrol.webp)

[森林巡航](examples/patrol.json)中，左边的彩色点是传感器刚刚扫到的表面，右上是相机深度图，右下是展开的 360° 雷达扫描。暖色近，冷色远，黑色表示没有有效回波。

图旁的毫秒数是各传感器生成这一帧图像的耗时，包含数据回传，不含点云转换和窗口绘制。动图录于 RTX 4060 Laptop，按 10 帧/秒播放。

## 跑一圈

装好 [uv](https://docs.astral.sh/uv/) 后，在仓库根目录运行。项目默认使用 Python 3.12，首次运行会安装依赖并编译 Warp 内核。

```sh
uv run voxelsim --config examples/patrol.json --show
```

按空格暂停，试着从侧面看树干上的扫描线。左键拖动旋转视角，右键拖动平移，滚轮缩放。按 **R** 复位，**Esc** 退出。

| [北门点云](examples/north_gate.json) · 相机下倾 45°（CUDA） | [封闭房间](voxelsimulator/scenes.py) · 16 线雷达（CPU） |
| --- | --- |
| [![北门点云的体素地图、相机视锥和深度图](docs/media/north-gate.png)](docs/media/north-gate.png) | [![封闭房间内墙面和地板上的激光扫描线](docs/media/room.png)](docs/media/room.png) |

```sh
uv run voxelsim --config examples/north_gate.json --show
uv run voxelsim --scene room --device cpu --show
```

## 在 Python 里取一帧

地图只需加载一次。相机和雷达共用同一棵 BVH，移动机体时只需传入新的位姿。

```python
from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator, VoxelMap

scene = VoxelMap.from_ply("data/north_gate.ply", voxel_size=0.03, scale=0.1)
sim = Simulator(scene)
sim.add("front", DepthCamera(), mount=Pose.from_rpy(rpy_deg=(0, 45, 0)))
sim.add("lidar", RotatingLidar())

body = Pose([0, 1, 1])  # 机体在世界坐标系中的位置，单位为米
frames = sim.step(0.0, body)
depth = frames["front"].values               # (90, 160)
ranges = frames["lidar"].values              # (16, 360)
points = frames["lidar"].points(world=True)  # (N, 3)，只保留有效点
```

相机记录沿光轴的深度，雷达记录沿射线的距离。比如前方 4 米有一面正对相机的墙，墙上的点在深度图里都是 4 米。雷达斜着扫到同一面墙时，量到的距离会更长。两者都以米为单位，无效值为 `NaN`。

## 采集一段数据

```sh
uv run voxelsim --config examples/north_gate.json --output runs/gate --png
```

[北门示例](examples/north_gate.json)每 10 毫秒输入一个位姿，持续 1 秒。算上起点和终点，33 Hz 的相机会拍到 34 帧，10 Hz 的雷达会扫出 11 帧。输出目录须为新目录。

```python
from voxelsimulator import load_frame

scan = load_frame("runs/gate/000000_lidar.npz")
print(scan.timestamp, scan.points().shape)
```

`--show` 用于循环演示。采集时按配置文件里的轨迹运行一次，省略 `--show` 即可在没有显示器的机器上使用。

[地图、传感器与数据格式](docs/usage.md) · [性能实测](docs/benchmark.md) · [开发计划](ROADMAP.md)
