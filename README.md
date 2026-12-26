# VoxelSimulator

把点云变成静态体素地图，输入机体位姿，得到深度相机图像和旋转 LiDAR 点云。传感器共享 Warp BVH，支持 CPU 和 NVIDIA CUDA。默认无窗口运行，Python 接口无需 ROS。

## 快速开始

在仓库根目录运行。建议使用 Python 3.12 和 uv。仓库锁定了 Open3D 0.20、Warp 1.20.1、NumPy 2.5.5 和 OpenCV 5.1，Open3D 已自带类型提示。

```shell
uv sync
uv run voxelsim --config examples/patrol.json --show
uv run voxelsim --scene room --device cpu
uv run voxelsim --config examples/north_gate.json --output runs/gate --png
uv run voxelsim --config runs/gate/config.json
```

森林巡航示例需要桌面环境，按 Esc 退出。房间示例应得到 14,400 个有效像素和 5,760 个雷达点。最后两条命令生成并回放北门场景 1 秒的双传感器数据，含起止时刻。输出目录必须是新目录。

- 可以用 `uv run python main.py` 代替 `uv run voxelsim`。
- `--device auto` 优先使用可用的 CUDA 设备，否则使用 CPU。也可指定 `cpu`、`cuda` 或 `cuda:1`。首次运行会编译内核。
- 采集时用 `--frames N` 覆盖机体采样次数。显式轨迹使用自身时间戳。批处理按输入时间推进，不等待真实时钟。

## 双视图预览

运行 `uv run voxelsim --show` 直接查看房间，或通过 `--config examples/patrol.json` 在树木间巡航。左侧是可交互的三维正交视图，灰蓝色点代表静态地图，青色线代表机体轨迹。相机视锥和雷达圆环显示安装位置，白色箭头指向各自的前方。彩色点来自当前有效回波。右侧显示相机光轴深度与雷达距离图，分别标注采样时刻。单传感器模式下只显示启用的图像。

| 操作 | 效果 |
| --- | --- |
| 左键拖动、右键拖动、滚轮 | 旋转、平移、缩放三维视角，不改变传感器测量 |
| 空格 | 暂停或继续，暂停时仍可观察三维点云 |
| R | 恢复初始观察视角 |
| Esc、Q 或关闭窗口 | 退出预览 |

两侧共用固定色标，暖色近、蓝色远，黑色代表无效值。雷达图从左到右是水平角，从上到下是高到低的仰角。为保证交互流畅，三维视图可抽稀显示点，采集和导出保留原始分辨率。

预览按墙钟时间循环，默认每 12 秒沿椭圆巡航一圈。配置中有多个 `trajectory` 路点时，预览对位置和姿态角插值并往返播放，时间戳须严格递增。自动路径不检查碰撞，自定义地图可指定路点。预览不按 `frames`、`velocity` 或随机采样参数停止或跳转。若同时指定 `--output`，先按原配置采集一次，再进入独立的预览循环。需要复现导出数据时请直接运行输出目录的配置并省略 `--show`。

## Python 接口

```python
from voxelsimulator import DepthCamera, Pose, RotatingLidar, Simulator, VoxelMap

scene = VoxelMap.from_ply("data/north_gate.ply", voxel_size=0.03, scale=0.1)
sim = Simulator(scene, device="auto")
sim.add("front", DepthCamera(), mount=Pose.from_rpy(rpy_deg=(0, 45, 0)), hz=33)
sim.add("scan", RotatingLidar(), hz=10)

for i in range(101):
    body = Pose.from_rpy(xyz=(i * 0.001, 1, 1))
    frames = sim.step(i / 100, body)
    if "front" in frames:
        depth = frames["front"].values
    if "scan" in frames:
        xyz_world = frames["scan"].points(world=True)

# 随时单独采集一个传感器，不改变 step 的调度状态。
frame = sim.render("front", body, timestamp=1.0)
print(frame.values.shape, frame.valid.sum())
```

同一台机体可通过不同名称挂载多个传感器。安装位姿相对机体，机体位姿相对世界。`step` 在首次调用时采样所有传感器，之后只返回到期的传感器。未设 `hz` 时每步采样。输入过慢时仅使用最新位姿采一次，不补造历史帧。时间戳单位为秒，回退前调用 `sim.reset()`。已返回的帧可以跨步保留。

## 坐标与数值

右手坐标系，X 前、Y 左、Z 上。长度用米，角度用度。`Pose.from_rpy` 的旋转为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`，正俯仰角使朝前的相机向下转。每帧使用同一时刻的位姿，暂不模拟扫描过程中机体运动。

| 数据 | 默认形状 | 含义 |
| --- | --- | --- |
| 相机 `values` | 90 × 160 | 首个体素表面交点沿相机 X 轴的深度。列向右、行向下，默认 fx = fy = 80，主点为 (80, 45) |
| 雷达 `values` | 16 × 360 | 到首个表面交点的射线距离。行按仰角从 −15° 到 +15°，列从 +X 向 +Y 每次递增 1° |
| `valid` | 同测量值 | 有效掩码，未命中和量程外均为 NaN |
| `points()` | N × 3 | 按行展开的有效点，默认为传感器坐标，传入 `world=True` 得世界坐标 |

默认量程是 [0.1, 20) 米，通过 `sim.add` 的 `minimum`、`maximum` 设置。小于盲区的物体仍会遮挡后方物体。射线起点在实体内时入口距离为零。相机量程按光轴深度裁剪，所以同一正对相机的墙面在中心和边缘深度相同。

## 场景与采集

| 配置 | 用途 |
| --- | --- |
| [patrol.json](examples/patrol.json) | 搭配 `--show` 循环巡航，480 × 270 相机与 32 线雷达共用森林地图 |
| [north_gate.json](examples/north_gate.json) | 100 Hz 机体输入，33 Hz 相机和 10 Hz 雷达，匀速移动 |
| [camera_hd.json](examples/camera_hd.json) | 单相机 1600 × 900，复现原演示的位姿与内参 |
| [forest.json](examples/forest.json) | 用 tree.ply 生成森林，输入带时间戳的三个位姿 |
| [samples.json](examples/samples.json) | 固定种子生成 50 个独立训练样本，机体原点与占据体素间距大于 0.5 米 |

配置中的路径相对 JSON 文件。省略相机或雷达配置时使用默认模型，设为 `null` 可禁用。也可用 `--scene room`、`pillars`、`walls`、`forest`、`cave` 快速生成场景。示例场景约 20 × 16 米，支持 0.025 到 0.5 米体素边长。随机采样只检查单个位姿的机体原点，不检查机体外形、传感器偏移或两点间路径。

PLY 先按 `scale` 缩放，再以各轴最小值为网格原点。每格至少包含 `min_points` 个点才占据，默认 1。可在 `scene` 中设置 `mirror_copies`，默认 0。设为 1 会在 XY 平面拼出 3 × 3 的地图，内存约为原来的 9 倍。大地坐标请先转换到局部坐标，Warp 求交使用 float32。

## 记录与回放

`--output` 会保存体素地图 `scene.npz`、回放配置 `config.json`、机体轨迹及实际采样记录 `trajectory.json`。每个传感器使用机体步号命名文件，因采样频率不同，步号可能不连续。可以移动整个目录后使用其中的配置重新运行。

```python
from voxelsimulator import load_frame

camera = load_frame("runs/gate/000000_camera.npz")
scan = load_frame("runs/gate/000000_lidar.npz")
print(camera.timestamp, camera.values.shape, scan.points(world=True).shape)
```

NPZ 包含测量值、类型、内参、世界位姿和时间戳，雷达另存传感器坐标系 XYZ。使用 `--png` 可附加导出 16 位单通道深度图，单位毫米，0 表示无效。超出 1 至 65535 毫米的有效值无法编码，请使用 NPZ。

## 测试与维护

```shell
uv run --locked python -m unittest discover -s tests -v
uv run --locked python examples/benchmark.py --device auto --repeats 30
```

基准预热 3 帧，统计采集到 NumPy 的中位数和 P95，包含雷达点云转换。加载、建树、文件写入和显示不计时。无 CUDA 时跳过 GPU 对照测试。

原型保存在 [archive/bob-eric-ai-assisted-2026-04](https://github.com/Bob-Eric/VoxelSimulator/tree/archive/bob-eric-ai-assisted-2026-04)。旧版的独立模块已合并到 `voxelsimulator` 包，直接调用 `Simulator.render` 或 `step` 即可。当前版使用体素表面交点，旧版体素中心距离、最大值填充和旧数据集的归一化 PNG 不能直接混用。详见 [ROADMAP](ROADMAP.md)。
