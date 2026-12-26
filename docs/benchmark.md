# 性能测试

在仓库根目录运行。需要测 CPU 时，把 `auto` 换成 `cpu`。

```sh
uv run python examples/benchmark.py --device auto --repeats 30
```

[测试脚本](../examples/benchmark.py)固定机体位置为 (0, 1, 1) 米，俯仰角为 45°。每种传感器先预热 3 帧，随后逐帧计时。相机计到 NumPy 深度数组可用为止，雷达还包括生成有效 XYZ 点云的时间。加载地图、构建 BVH、显示和写文件都在计时范围之外。

## 北门点云

将 [north_gate.ply](../data/north_gate.ply) 缩放到原来的 0.1 倍，用 3 厘米的网格体素化，得到 75,991 个占据体素。

| RTX 4060 Laptop 8 GB，30 帧 | 中位耗时 | P95 |
| --- | ---: | ---: |
| 160 × 90 深度相机 | 0.837 ms | 0.951 ms |
| 1600 × 900 深度相机 | 9.714 ms | 10.592 ms |
| 16 × 360 激光雷达 | 0.626 ms | 0.711 ms |

测试环境为 Windows、i9-13900H、Python 3.12.8、Warp 1.20.1 和 Open3D 0.20.0。换地图或视角会改变射线命中情况，比较不同版本时请保持这两项一致。

## CPU 和 CUDA 的结果一致吗？

```sh
uv run python -m unittest discover -s tests -v
```

[设备对照测试](../tests/test_io.py)使用[北门示例](../examples/north_gate.json)中的移动轨迹，逐帧比较 CPU 和 GPU 的输出。一次完整测试中，34 帧相机和 11 帧雷达的有效掩码都相同。相机深度最大绝对差约为 2.38 × 10⁻⁷ 米，雷达距离相同。没有 CUDA 设备时会跳过设备对照。

[几何测试](../tests/test_simulator.py)另用 NumPy 遍历所有体素求交，检查 BVH 给出的最近命中距离。
