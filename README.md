# Federated Home Energy — Flower 系统版

MAIE 5532 · CAO Jun (21342592) / ZHOU Guanxu (21313412)

30 户真实 Ausgrid 数据的家庭用电预测系统：真实 Flower SecAgg+、可选中央差分隐私、资源与公平调度、断点恢复、实时监控和 CUDA 训练。采用单机多进程仿真，设备性能和网络仍为模拟配置。

在 30 户和三个配对种子的仿真中，设备档位轮换相对均匀抽样，达到验证 MAE ≤ 0.29 kWh 的平均耗时缩短 **28.53%**（仅训练）或 **26.21%**（训练加每轮验证通信）。后一口径仍未计入验证推理和真实网络延迟。测试 MAE 变化为 **−0.17%**。[验证通信复核](docs/VALIDATION_TIMING.md)

另外 18 次掉线实验中，25% 掉线时两种策略均在三个种子上达标。45% 掉线时，档位轮换仅有一个种子达标，均匀抽样均未达标。隐私实验中，公开预训练和小幅裁剪使 DP 模型 MAE 从 **0.6667 降至 0.3698**，固定配置运行 ε≈6.84，单独公开模型为 0.3692。[掉线压力测试](docs/DROPOUT_STUDY.md) · [调度与 DP 消融](docs/IMPROVEMENTS.md)

## 用已发布的模型预测一天的用电

整数推理模型占 3,443 字节，FP32 占 10,212 字节。三个冻结训练种子上，量化后的测试 MAE 平均相对变化为 −0.028%。低档设备默认加载 INT8，中高档使用 FP32。部署评估使用公开 Ausgrid 数据上的无 DP 噪声模型。[精度、延迟与内存实测](docs/DEPLOYMENT.md)

在下列命令中使用同一 Python 3.12 环境。从仓库根目录运行即可查看公开住户第一个测试日的 24 个逐小时 kWh 预测。模型与数据均已随仓库发布。

```powershell
python -m pip install -r requirements-deployment.txt
python -m energy_fl.forecast --profile low --household 1
```

## 运行与实时监控

Python 3.12，在仓库目录运行：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-system.txt
.venv\Scripts\python.exe -m energy_fl.runner --policy cohort --output system_runs/cohort --workers 1
```

另开终端看实时监控（仅监听本机）：

```powershell
.venv\Scripts\python.exe -m energy_fl.monitor --output system_runs/cohort --open
```

打开 <http://127.0.0.1:8767/>。网页每秒更新已提交轮次、MAE、通信载荷、隐私预算、参与公平性和训练记录。输出目录由控制器锁定；已有训练须加 `--resume` 或使用新目录。

实时监控和离线回放都可以在页面上方选择 **中文 / English**。首次打开默认中文，浏览器允许本地存储时会记住选择。分享链接时可在网址末尾加 `?lang=en` 或 `?lang=zh-CN` 指定语言。

Both dashboards offer Chinese and English. Use the language menu at the top, or open the live monitor with `?lang=en`. For a standalone replay, open `results/dashboard.html` and select **English**.

Windows 可用 `./start_system.ps1 -Output system_runs/cohort -Open`（默认 cohort）同时运行训练和监控；训练结束后按 Enter 关闭监控。端口已占用时用 `-MonitorPort 8768`。若脚本策略不允许运行，直接使用 Python 命令，无需修改系统策略。macOS/Linux 将 Python 路径换成 `.venv/bin/python`。

## 使用你的 GPU

本机已安装并验证 **RTX 5060 Laptop GPU / PyTorch 2.7.1+cu128**。其他机器按适配驱动安装，当前测试环境的安装命令是：

```powershell
.venv\Scripts\python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m energy_fl.runner --policy cohort --backend cuda --workers 1 --output system_runs/gpu_cohort
```

也可用 `./start_system.ps1 -Backend cuda -Output system_runs/gpu -Open`。CUDA 固定一个工作进程以控制显存。该 MLP 仅 2,488 个参数，预热后 CPU 约 **0.50 ms/epoch**，GPU 约 **13.23 ms/epoch**，默认使用 CPU 更快。两种后端的一次训练参数最大差异约 1.5e-8，见 [GPU 验证](evidence/gpu_correctness.json)。

## 安全聚合、DP 与恢复

默认真实执行 Flower SecAgg+ 的密钥交换、加密份额、掩码上传和掉线恢复。训练更新先 L2 裁剪，再等户平均。Flower protobuf 经本机进程管道传输，不是 SuperLink/TLS 网络部署。

```powershell
.venv\Scripts\python.exe -m energy_fl.runner --sigma 4 --clip 0.001 --initial-model artifacts/public_init.npz --policy resource --epsilon-budget 8 --workers 1 --output system_runs/private_warm
```

也可用 `./start_system.ps1 -Private -Output system_runs/private_warm -Open`。此预设为公开初始化、C=0.001、σ=4、resource 调度；若要组合设备档位轮换，加 `-Policy cohort`。公开初始化来自另外 20 户，启动时验证家庭不重叠和模型哈希。

默认 δ=1e-5，RDP 不使用采样放大；下一次发布将超预算时停止。DP 运行隐藏未保护的验证/测试精度。小裁剪改善效用的同时也限制学习幅度，须与公开模型基线比较。数学定义、有限精度限制和可信服务器边界见 [隐私说明](docs/PRIVACY.md)。单次训练的 ε 不包含公开基准上的调参研究。

中断后，用**相同数据、参数、轮数和输出目录**加 `--resume`：

```powershell
.venv\Scripts\python.exe -m energy_fl.runner --policy cohort --output system_runs/cohort --workers 1 --resume
```

恢复已提交模型、轮次、参与计数和隐私预留；未完成轮次重新交换密钥。`--stop-after 5` 可在第 5 轮保存后退出，用来演示恢复，保留原定 `--rounds 30`。新参数已加入配置指纹，新版本请使用新输出目录；旧版本 checkpoint 不保证兼容。

## 数据来源与大小

| 项目 | 当前系统 |
|---|---|
| 来源 | Ausgrid Solar Home Electricity Data，镜像和哈希见 manifest |
| 正式子集 | `data30/`，30 户 × 8,760 小时；NPZ **531,267 字节，约 0.51 MiB** |
| 小样例 | `data/`，10 户；NPZ 共 180,058 字节 |
| 公开预训练 | `data_public/`，另 20 户，约 0.35 MiB；与 30 户不重叠 |
| 原始下载归档 | 14,618,329 字节，约 13.94 MiB，不上传归档 |
| 时间 | 2012-07-01 至 2013-06-30 |
| 任务 | 48 小时历史 → 未来 24 小时 GC 一般用电 |
| 本地样本 | 每户 253 训练 / 55 验证 / 55 测试窗口 |

GC 不含 CL 可控负载或 GG 光伏发电，也不等于总负载或净购电。选择完整实际读数的前 30 户，不是代表性随机样本。两段半小时 kWh 求和为小时值，保留原始本地日历槽位，未校正夏令时。数据归属 Ausgrid，保留 [来源字段说明](data/ausgrid_source_notes.pdf) 和 [30 户 manifest](data30/manifest.json)。

已附运行子集，不必重新下载。重建命令：

```text
python prepare_data.py --download --clients 30 --output data30_rebuilt
```

## 验证与实验

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m energy_fl.check_gpu
```

GPU 检查可选，普通测试不依赖 PyTorch。覆盖真实安全聚合、两个阶段掉线、份额不足、陈旧更新、预算停止、崩溃预留、目录锁和恢复一致性。

第一轮含 10/30 户、种子 42/43/44 的 **54 行结果**。第二轮在验证种子 101/102 后冻结配置，以 201/202/203 完成 **40 行对照结果**；测试时间段与第一轮相同。图表与数据见 [第二轮改进报告](docs/IMPROVEMENTS.md)。

- [掉线压力测试](docs/DROPOUT_STUDY.md)与[验证通信计时](docs/VALIDATION_TIMING.md)包含逐种子结果及复现命令。
- [第二轮改进报告](docs/IMPROVEMENTS.md)记录调度效率、公平性、DP 效用的消融和图表。
- [第一轮系统评估](docs/EVALUATION.md)：保留旧策略的测量与未达目标记录。
- [逐次 CSV](evidence/benchmark.csv)、[实验配置](evidence/experiment_design.json)、[学习曲线](evidence/learning_curves.json)。
- [系统架构与工作分工](docs/SYSTEM_DESIGN.md)。
- [隐私与安全假设](docs/PRIVACY.md)。

复现实验，保留现有结果：

```powershell
.venv\Scripts\python.exe -m energy_fl.benchmark --output benchmark_runs/repeat --evidence repeat_evidence --calibration evidence/cpu_calibration.json
```

DP 噪声来自 OS 随机源，相同种子不会逐位复现；公开离线效用评估不属于 DP 输出。报告区分本机实际时间、protobuf 字节和模拟边缘时间。3 个种子属于探索性重复。

## 文件和团队接口

第二轮复现：`python -m energy_fl.improvement_study --evaluate`；生成图表需安装 `requirements-analysis.txt`，再运行 `python -m energy_fl.improvement_report`。用 `--evaluation validation` 做只访问验证集的开发运行。训练和普通测试不依赖绘图库。

`energy_fl/` 是新版系统；`system_runs/`、`benchmark_runs/`、`.venv/` 和训练 checkpoint 均忽略上传。`evidence/` 保留第一轮结果，`evidence_v3/` 保留第二轮结果，`artifacts/` 仅包含公开数据训练的初始化模型与来源说明，无需云账号或付费服务。

ZHOU 已接手原分工中的模型部署和质量评估，使用共同 FP32 参数布局接入版本化的推理模型。原 CPU demo 继续由 `run_demo.py` / `start.ps1` 运行，`results/dashboard.html` 是旧版离线回放。[旧版说明](docs/DEMO_V1.md) · [隐私说明与引用](docs/PRIVACY.md)
