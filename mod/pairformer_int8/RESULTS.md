# Pairformer INT8 实测

## A100 真实 θ 回放

θ 有 70 个有效 token，运行 bucket 为 128。用训练检查点 BF16 主干第 0 层首次执行的冻结张量比较各方案。设备为 NVIDIA A100 80GB PCIe，JAX 0.10.2。每项预热 5 次，同步计时 25 次，表中时间为中位数。权重预量化在计时前完成，激活量化及反量化计入耗时。误差按完整输出张量（含 padding）计算，逐 pair P99 沿通道向量计算。

| 消融 | 方向 | BF16（ms） | INT8（ms） | BF16 / INT8 | 输出相对 L2 | 逐 pair 相对 L2 P99 |
|---|---|---:|---:|---:|---:|---:|
| Transition W8A8 | — | 0.152 | 0.218 | 0.70× | 1.15% | 1.63% |
| TriangleMul GLU W8A8 | outgoing | 0.171 | 0.192 | 0.89× | 0.66% | 1.42% |
| TriangleMul GLU W8A8 | incoming | 0.169 | 0.195 | 0.87× | 0.99% | 1.71% |
| TriangleMul 收缩 A8A8 | outgoing | 0.135 | 0.148 | 0.91× | 0.43% | 0.99% |
| TriangleMul 收缩 A8A8 | incoming | 0.138 | 0.150 | 0.92× | 0.99% | 1.75% |

Transition 与 TriangleMul GLU 计时覆盖各自的完整算子。收缩消融从同一份 BF16 投影输出开始，计时覆盖 mask、收缩和后处理。W8A16 的完整输出相对 L2 为 Transition 0.73%、TriangleMul outgoing 0.63%、incoming 0.79%。这次 A100 回放中，三个 INT8 实现都延长了算子耗时。

抓取作业 `37047ed0-bdf1-4817-8c46-bf0eabf51871`，计时作业 `259d50d6-e335-4e56-a374-8bdbb4fe8e1c`。本地完整 JSON 在 `.local/pairformer-int8-20261128/results/gpu-replay/run_summary.json`。已核对计时记录与下载的冻结输入 SHA-256 一致。

## A100 真实 β 回放

β 有 394 个有效 token，运行 bucket 为 512。采用同一训练检查点的 BF16 主干第 16 层首次执行的冻结张量，计时方式与 θ 一致。两组的输入与层位同时变化。

| 消融 | 方向 | BF16（ms） | INT8（ms） | BF16 / INT8 | 输出相对 L2 | 逐 pair 相对 L2 P99 |
|---|---|---:|---:|---:|---:|---:|
| Transition W8A8 | — | 1.042 | 1.959 | 0.53× | 2.16% | 2.87% |
| TriangleMul GLU W8A8 | outgoing | 1.539 | 1.766 | 0.87× | 1.01% | 1.90% |
| TriangleMul GLU W8A8 | incoming | 1.528 | 1.758 | 0.87× | 1.72% | 3.18% |
| TriangleMul 收缩 A8A8 | outgoing | 1.095 | 1.172 | 0.93× | 0.92% | 1.89% |
| TriangleMul 收缩 A8A8 | incoming | 1.091 | 1.085 | 1.01× | 2.47% | 4.89% |

A8A8 incoming 的中位数缩短约 0.5%，两组 25 次测量范围重叠。按两个方向的中位数相加，收缩与后处理耗时由 2.185 ms 增至 2.257 ms，约增加 3.3%。W8A16 对照中，TriangleMul 的完整算子耗时在两个方向各缩短约 8%–9%，对应输出相对 L2 为 0.96% 和 1.44%。该对照仍使用 BF16 激活。

抓取作业 `e58120ca-a47e-4e88-ab39-63e16d07cc8a`，计时作业 `88432dae-3f8e-461d-87a2-4318e258e153`。完整 JSON 在 `.local/pairformer-int8-20261128/results/gpu-beta-replay/run_summary.json`。已核对冻结输入的 SHA-256。

## CPU 训练检查点回放

CPU 用原生 Tokamax XLA BF16 控制。两组都使用 bucket 128。θ 为 70 个有效 token、第 0 层，1AIE 为 124 个有效 token、第 16 层。数据与层位同时变化，两者都可能影响误差。

| 完整算子输出 | θ 相对 L2 | 1AIE 相对 L2 |
|---|---:|---:|
| Transition W8A8 | 1.19% | 1.69% |
| TriangleMul GLU W8A8，outgoing | 0.62% | 1.06% |
| TriangleMul GLU W8A8，incoming | 0.96% | 1.45% |
| TriangleMul 收缩 A8A8，outgoing | 0.43% | 0.90% |
| TriangleMul 收缩 A8A8，incoming | 0.99% | 1.45% |

完整结果在 `.local/pairformer-int8-20261128/results/cpu-replay.json` 和 `.local/pairformer-int8-20261128/results/cpu-1aie-bench.json`。

## θ 整模型冒烟

A100 上使用同一份准备好的 θ 输入、bucket 128、seed 1、1 次 recycle、1 个扩散样本。三个运行均成功退出，包装器记录的主干调用分别命中 Transition、双向 TriangleMul GLU 和双向 TriangleMul 收缩。单次推理耗时含首次编译或初始化，算子速度以上述同步计时为准。

| 方案 | AF3 `ranking_score` | 相对 BF16 的变化 | 作业 ID |
|---|---:|---:|---|
| BF16 | 0.831078253 | — | `37047ed0-bdf1-4817-8c46-bf0eabf51871` |
| Transition W8A8 | 0.831060188 | -0.000018064 | `6ee1fb8a-6fcd-47f9-acd9-05a92088d0ec` |
| TriangleMul GLU W8A8 | 0.830747153 | -0.000331100 | `6520d39e-d3b3-4403-9d91-9f30501028ff` |
| TriangleMul 收缩 A8A8 | 0.828699700 | -0.002378552 | `e06e8a57-504a-4e5b-a321-c8661173bbc5` |

## 短肽库筛选验收

待取得同一固定主结构的候选库输入，以及正式 K 和召回门槛。当前记录覆盖冻结算子误差、A100 耗时和单个 θ 输入的整模型结果。候选排名验证使用 `scripts/evaluate_pairformer_screening.py`。
