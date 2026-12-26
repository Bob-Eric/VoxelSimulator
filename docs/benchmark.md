# 性能测试

[项目首页](../README.md) · [配置与数据格式](usage.md)

## 测试方法

在仓库根目录执行[基准测试](../examples/benchmark.py)。`--device auto` 优先使用 CUDA，`--device cpu` 指定 CPU。

```sh
uv run python examples/benchmark.py --device auto --repeats 30
```

- 地图为 [north_gate.ply](../data/north_gate.ply)，缩放系数 0.1，体素边长 0.03 m，占据体素数 75,991。
- 机体位置固定为 (0, 1, 1) m，俯仰角为 45°。每种传感器预热 3 帧，独立测量 30 帧。
- 相机计时至 NumPy 深度数组可用，雷达计时至有效 XYZ 点云生成。均不含地图加载、BVH 构建、显示和文件写入。预览中的 `render_ms` 不含点云转换。

## 单帧耗时

测试环境为 Windows、Intel Core i9-13900H、RTX 4060 Laptop 8 GB、Python 3.12.8、Warp 1.20.1 和 Open3D 0.20.0。

| 传感器 | 中位数 | P95 |
| --- | ---: | ---: |
| 深度相机 160 × 90 | 0.837 ms | 0.951 ms |
| 深度相机 1600 × 900 | 9.714 ms | 10.592 ms |
| 激光雷达 16 × 360 | 0.626 ms | 0.711 ms |

地图与位姿会影响射线命中率，跨版本对比应使用相同配置。

## 数值一致性

```sh
uv run python -m unittest discover -s tests -v
```

[CPU 与 CUDA 对照测试](../tests/test_io.py)按[北门轨迹](../examples/north_gate.json)逐帧比较测量结果。实测 34 帧相机与 11 帧雷达的有效掩码完全一致，相机深度最大绝对误差约为 2.38 × 10⁻⁷ m，雷达距离最大绝对误差为 0 m。无 CUDA 设备时跳过此项。

[几何测试](../tests/test_simulator.py)使用 NumPy 穷举射线与体素的交点，验证 BVH 查询返回的最近交点距离。
