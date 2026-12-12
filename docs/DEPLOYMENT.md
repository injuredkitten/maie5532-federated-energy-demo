# 家庭能源预测模型的压缩与部署

在 30 户 Ausgrid 家庭的三个冻结训练种子上，同一个 MLP 的 INT8 推理文件均为 3,443 字节，FP32 为 10,212 字节，体积比为 **2.97×**。测试 MAE 的平均配对变化为 **−0.028%**，三个种子均达到提案中“体积至少缩小 2 倍、MAE 劣化不超过 3%”的目标。在参考 CPU 上，FP32 单次推理更快，两个版本的进程峰值内存接近。INT8 的实际优势在于节省模型存储。

## 同一预测任务上的比较

每户以过去 48 小时的逐小时用电量和四个日历特征预测随后 24 小时。原始读数为 Ausgrid 的一般用电量 GC，每两个半小时的 kWh 相加。每户按时间切分，归一化参数只从该户训练期估算。30 户各有 55 个测试日，共 1,650 个次日预测窗口。统计先在户内计算，再按户等权平均。[数据清单](../data30/manifest.json) · [持久性、本地、集中和联邦基线](EVALUATION.md)

本轮采用已冻结的设备档位轮换训练结果，种子 201 作为发布示例，202 和 203 用于复核。示例来自无 DP 噪声的安全聚合实验，30 轮中 28 轮提交模型更新。仅用另外 20 个公开户训练期的 5,060 个特征窗口校准量化范围。注册表以验证集 MAE 比较同一组权重的两种表示，阈值为 FP32 的 1.03 倍。测试集用于最终对照。

| 种子 | FP32 测试 MAE (kWh) | INT8 测试 MAE (kWh) | 相对变化 |
|---:|---:|---:|---:|
| 201 | 0.378781 | 0.378606 | −0.0464% |
| 202 | 0.379957 | 0.379919 | −0.0099% |
| 203 | 0.381470 | 0.381365 | −0.0276% |

三个相对变化的样本标准差为 0.018 个百分点。三个种子共享住户和测试期，微小的 MAE 下降仅说明量化误差在该基准上很小。种子 201 的 RMSE 从 0.56908 变为 0.56935 kWh，误差最高五分之一住户的平均 MAE 从 0.60970 变为 0.60936 kWh。[逐种子结果](../evidence_deployment/compression_seeds.json) · [逐户结果与模型来源](../deployment_release/v1/evidence.json)

下图使用 1 号住户的第一个测试日。两种精度的预测曲线几乎重叠，逐小时差异在约 5 Wh 以内；当天两个用电尖峰都被低估。纵向对比可见，当天的主要误差来自基础预测模型。

![住户 1 首个测试日的实测用电、两种精度的预测和逐小时差值](../evidence_deployment/forecast.png)

## 同一 CPU 上的部署成本

| 发布文件（种子 201） | 文件字节 | 单样本中位数 | 单样本 p95 | 进程峰值 RSS |
|---|---:|---:|---:|---:|
| FP32 ONNX | 10,212 | 8.6 µs | 17.6 µs | 52.40 MiB |
| INT8 ONNX | 3,443 | 12.6 µs | 25.9 µs | 52.61 MiB |

测试平台为 Windows、Intel Core Ultra 9 386H、单线程 ONNX Runtime 1.21.1。每种精度各用两个新进程，先后次序交错，每个进程预热 100 次，再用相同的 128 个公开输入轮流执行 1,000 次 batch-1 推理。延迟只覆盖已加载会话的一次预测，峰值 RSS 包括 Python、NumPy、运行时及推理期间的进程内存。表中是主机测量值，仿真设备使用这些数值作预算参照。

模型保持 `52 → 32 → 24` 的训练结构。部署模型的两层矩阵乘法均执行 `MatMulInteger`，激活为 UINT8、权重为 INT8、累加与偏置为 INT32。层间缩放及最终输出使用浮点，住户在本地还原 kWh。训练和联邦更新仍使用原有表示，表中体积比只适用于推理文件。[导出和执行代码](../energy_fl/inference.py)

## 家庭端选型与回退

发布包含两个模型、各自的 SHA-256、验证误差、文件大小、参考延迟和进程内存。每次发布保留独立的版本目录。客户端按最新版本优先，检查预算、校验和及加载后的 24 维试算。演示给低、中、高档分配的文件空间为 8、16、32 KiB，内存为 256、1,024、4,096 MiB，单样本 p95 上限均为 10 ms。文件空间是演示设置，可以显式覆盖。[注册表](../deployment_release/registry.json)

低档设备选择 INT8，中高档默认选择 FP32。在隔离副本上损坏 INT8 后，中档设备即使优先请求 INT8 也会回退到可用的 FP32。低档设备会报告没有可用模型，因为 FP32 超过其 8 KiB 上限。注册表保有旧版本时，还会尝试符合预算的旧版。文件校验依赖调用方信任注册表本身。

## 运行和复现

在仓库根目录使用 Python 3.12。发布模型随仓库提供，可直接演示。

```powershell
python -m pip install -r requirements-deployment.txt
python -m energy_fl.forecast --profile low --household 1 --day-index 0
python -m energy_fl.deployment --profile medium --prefer int8
python -m energy_fl.deployment --profile high --max-bytes 8192
```

如需预测自己的输入，可用 `python -m energy_fl.forecast --profile low --input-json request.json`。输入对象包含 `forecast_start`（本地无时区午夜时间）、`history_kwh`（此前连续 48 小时，从早到晚）、`train_mean_kwh` 和 `train_scale_kwh`（本户训练期的均值及使用 0.05 kWh 下限的标准差）。程序返回带本地起始时间的 24 个小时用电预测。

```powershell
python -m energy_fl.deployment_study --output repeat_evidence/deploy --version v1
python -m energy_fl.compression_seeds --output repeat_evidence/compression_seeds.json
python -m unittest discover -s tests -v
```

第一条命令从附带的精确 FP32 参数重新导出两种模型并测量本机性能。也可传入 `--source-run` 指向使用同一公开 data30 的已完成训练目录。第二条命令复用校验过的三个种子结果，首次在新检出目录运行时会补齐对应的训练。重画示例图需安装 `requirements-analysis.txt`，再运行 `python -m energy_fl.forecast_figure`。
