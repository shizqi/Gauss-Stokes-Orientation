# Gauss-Stokes 点云定向程序

本程序仅从无组织点云坐标计算定向法向量，使用 Gauss–Stokes 方程、图正则和
GPU 矩阵无关求解。输入中已有的法向和网格连接关系不参与计算。

对应文章：**A Gauss-Stokes boundary integral framework for consistent surface
orientation**，Zuoqiang Shi。

## 安装与运行

GPU 求解需要 Linux 或 WSL2、NVIDIA GPU、匹配的 CUDA/CuPy，以及支持 C++14 的
`g++`。建议使用已验证的 Python 3.12 环境。原生 Windows 可查看帮助、解析参数
和检查输入，不能直接运行 GPU 求解。完整依赖说明见 [英文 README](README.md)。

在源码目录中运行（已安装 CUDA 12）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[cuda12]'
gs-orient examples/sphere.xyz --check-input
gs-orient examples/sphere.xyz --output results/sphere
```

首次运行会编译 CUDA 核与构树模块，耗时通常较长。缓存写入用户缓存目录，
可用 `GAUSS_STOKES_CACHE_DIR` 指定，不需要修改安装目录。

## 参数

| 配置 | c | k | beta | 停止容差 | 总迭代上限 |
| --- | --- | --- | --- | --- | --- |
| `fast`（默认） | 0.03 | 4 | 1.5888351932166398 | 1e-4 | 100 |
| `strict` | 0.03 | 4 | 1.5888351932166398 | 2e-6 | 4000 |
| `noise025` | 0.03 | 16 | 30 | 1e-4 | 100 |
| `noise05` | 0.03 | 16 | 173.20508075688772 | 1e-4 | 100 |

默认采用 Jacobi 预条件和分组复用构树方式，保留最多 8 个残差修正阶段，
所有阶段共用总迭代预算。两档噪声配置针对相对干净模型包围盒对角线的
0.25% 和 0.5% 纯位置噪声，不进行自动噪声判断；混合扰动和原始扫描需另行判断。

```bash
gs-orient cloud.ply --output results/cloud --profile fast
gs-orient cloud.ply --output results/noisy --profile noise025
gs-orient cloud.npy --output results/custom --config configs/fast.json --beta 10 --k 8
gs-orient --print-config
```

设置优先级依次为：预设、JSON 配置、命令行显式参数。详细参数说明见
[PARAMETERS.md](docs/PARAMETERS.md)。块 Jacobi 预条件作为实验选项保留，
不是当前全模型测试选定的默认方法。

## 结果文件

支持 PLY、NPY、含 `x` 的 NPZ 和空格分隔文本。数组和文本读取前三列坐标，
PLY 按 `x,y,z` 属性读取。保留输入点顺序，不抽样、不自动去重。

输出前缀后会添加 `.ply`、`.npz`、`.json`：分别保存带法向的点云、解向量和数组、
求解诊断与来源信息。重复运行需换输出前缀，或显式指定 `--overwrite`。

**达到 100 次迭代不等于收敛。** 请检查 JSON 中的 `converged`、残差和
`invalid_normals`。未收敛但有限的结果会保存并给出提示；加上
`--require-converged` 时，程序保存结果后以状态码 2 退出。

曲面重建通过单独安装的 PoissonRecon 完成，命令见
[RECONSTRUCTION.md](docs/RECONSTRUCTION.md)。程序包不包含其二进制文件。

## 验证与许可

```bash
python -m pip install '.[dev]'
python -m pytest -m 'not gpu'
GS_RUN_GPU_TESTS=1 python -m pytest
```

本次发布验证记录见 [VALIDATION.md](docs/VALIDATION.md)，数值源码对应关系见
[PROVENANCE.md](docs/PROVENANCE.md)。原始代码采用 MIT 许可证，LSQR 的原有
第三方 BSD 版权声明完整保留。程序包包含源码、说明和合成示例，不包含实验大数据、
服务器运维工具、论文或补充材料。
