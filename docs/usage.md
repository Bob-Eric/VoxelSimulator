# 使用说明

[返回首页](../README.md)

## 地图

有 PLY 点云时，可以从 [north_gate.json](../examples/north_gate.json) 改起。配置里的路径相对于 JSON 文件，命令行的 `--output` 相对于当前工作目录。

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

先按 `scale` 缩放点坐标，再取各轴最小值作为网格原点。这里的体素边长是 3 厘米，每格有一个点就算占据。调高 `min_points` 可以过滤孤立点，也可能让细树枝消失。求交使用 float32，地理坐标较大时建议先转换到局部坐标。

在 `scene` 里加上 `"mirror_copies": 1`，可以在 XY 平面镜像拼出 3 × 3 的地图。占据体素数量会变成原来的 9 倍，默认不开启。

没有点云时可以用内置场景，体素边长支持 0.025～0.5 米。

```sh
uv run voxelsim --scene pillars --show
```

把 `pillars` 换成 `room`、`walls`、`forest` 或 `cave` 就能切换场景。[森林巡航](../examples/patrol.json)还指定了树木模型、数量和随机种子。

## 坐标与测量

采用右手系，X 向前，Y 向左，Z 向上。机体位姿相对世界，传感器的 `mount` 相对机体。`Pose.from_rpy` 接收角度制的滚转、俯仰和偏航，旋转矩阵为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。朝前的相机俯仰角为正时向下看。

配置中省略某个传感器会启用它的默认模型，设为 `null` 才会禁用。例如[高清相机](../examples/camera_hd.json)只输出 1600 × 900 的深度图。

| 传感器 | 默认参数 | `frame.values` 的行和列 |
| --- | --- | --- |
| 相机 | 160 × 90，fx = fy = 80，主点 (80, 45) | 行向下，列向右 |
| 雷达 | 16 线，水平分辨率 1° | 行按仰角从 −15° 到 +15°，列从 +X 向 +Y 扫一圈 |

两种传感器都取射线与占据体素表面的第一个交点。相机按光轴深度裁剪，雷达按射线距离裁剪。默认有效范围为 `0.1 ≤ d < 20` 米，可用 `minimum` 和 `maximum` 修改。盲区内的物体仍会遮住后方物体。起点在实体内部时，入口距离按零计算。

`frame.valid` 是与测量数组同形状的布尔掩码。`frame.points()` 按行提取有效点，默认输出传感器坐标，`world=True` 输出世界坐标。每帧共用一个位姿，雷达转动一圈期间的机体运动尚未模拟。

预览里的耗时取自 `frame.render_ms`。从计算传感器位姿开始，计到 NumPy 测量数组可用为止。相机和雷达各自更新，暂停时保留当前读数。首帧可能包含 Warp 编译时间。这个数值不写入数据集，从文件读回时为 `None`。

## 连续采样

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

`step` 的第一个参数是秒。第一次调用采集所有传感器，之后只返回到期的帧。未指定 `hz` 时每步都采。如果输入间隔超过采样周期，仿真器只在最新位姿采一次。要从头计时，先调用 `sim.reset()`。单独调用 `sim.render("front", body)` 不会改变下一帧的采样时间。

`auto` 优先选可用的 CUDA 设备，否则使用 CPU。也可以指定 `cpu`、`cuda` 或 `cuda:1`。命令行对应的选项是 `--device`。

## 轨迹和预览

- **匀速运动**　[北门示例](../examples/north_gate.json)用 `xyz`、`velocity`、`dt` 和 `frames` 指定起点、速度、时间间隔和采样步数。`--frames N` 可覆盖步数。
- **逐点采样**　[森林示例](../examples/forest.json)给出了三个带时间戳的位姿。采集时直接使用这些路点，不再传 `--frames`。
- **随机采样**　[训练样本示例](../examples/samples.json)固定种子抽取 50 个位姿，机体原点与障碍物间距大于 0.5 米。只检查每个采样点，不检查机体外形、安装偏移或两点之间的路径。

`--show` 默认每 12 秒沿椭圆飞一圈。给出多个时间严格递增的 `trajectory` 路点时，预览会插值并往返播放。自动巡航不检查碰撞。预览左侧的青色线是机体轨迹，白色箭头指向传感器前方。雷达图把高仰角画在上方。三维显示会抽稀点云，导出保留原分辨率。

预览和数据采集各自使用独立的轨迹。一起传入 `--output` 和 `--show` 时，先按配置采集一次，再进入循环演示。

## 文件格式

```sh
uv run voxelsim --config examples/north_gate.json --output runs/gate --png
uv run voxelsim --config runs/gate/config.json
```

第二条命令使用保存的体素地图重新仿真。移动整个目录后，仍然可以运行，无需原始 PLY。

| 文件 | 内容 |
| --- | --- |
| `scene.npz`、`config.json` | 体素索引、网格原点、体素边长和回放配置 |
| `trajectory.json` | 每步的时间、机体位置、旋转矩阵和实际采样的传感器 |
| `000000_camera.npz`、`000000_lidar.npz` | 测量值、传感器参数、世界位姿和时间戳。雷达另存传感器坐标系下的 XYZ |
| `000000_camera.png` | 加上 `--png` 时导出的 16 位单通道深度图，单位毫米，0 表示无效 |

文件名中的数字是机体步号，因此低频传感器的文件编号会跳号。有效深度四舍五入后超出 1～65535 毫米时，请省略 `--png`，直接读取 NPZ。

旧版使用体素中心距离，并用最大量程填充无效值。读旧数据集时也要注意归一化深度图与当前毫米 PNG 的编码区别。
