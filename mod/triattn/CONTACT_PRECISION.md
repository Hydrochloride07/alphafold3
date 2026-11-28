# 接触感知三角注意力

用准备好的单个 AF3 JSON 运行原生基线，再用排名最高的样本确定接触掩码。相距严格小于 5 Å 的重原子把两个所属残基加入 (P)。候选残基来自蛋白质、DNA 和 RNA。同链直接相邻及同一残基的原子对被排除。沿每条链的序列编号将 (P) 扩张 `delta` 得到 (Q)，同一残基拆出的 token 共享标记。

在 AF3 项目根目录运行。默认使用 GPU、10 次 recycle 和 5 个 diffusion 样本，种子来自输入 JSON。

```bash
.venv/bin/python -B scripts/run_af3_contact_precision.py \
  --json-path=/path/to/prepared.json --model-dir=/path/to/weights \
  --mode=contact-mixed --delta=1 --output-dir=/path/to/mixed
```

| `--mode` | 固定节点在 (Q) 内 | 其他固定节点 |
| --- | --- | --- |
| `baseline` | 原生 AF3 attention | 原生 AF3 attention |
| `int8` | INT8 QK | INT8 QK |
| `contact-fp16` | FP16 QK | INT8 QK |
| `contact-residual` | INT8 QK，(Q) token 加残差 | INT8 QK，(Q) token 加残差 |
| `contact-mixed` | FP16 QK | INT8 QK，(Q) token 加残差 |

候选模式使用 FP16 PV 和 FP32 累加。残差只补偿被标记的 query 或 key 对应的一阶项，bias 和 key mask 与原 AF3 相同。支持 Pallas Triton 的 NVIDIA Ampere 或更新显卡使用 Triton，其余设备使用同一运算的 XLA 路径。

`mixed/baseline/` 保存基线预测及可复用 manifest，`mixed/candidate/` 保存候选预测，各阶段有独立的 `af3.log`。后续接触模式可加 `--baseline-dir=/path/to/mixed/baseline`。复用时校验输入、所选权重、推理配置及用于掩码的基线产物哈希。每个接触模式写出 `contact_mask.json`，运行总览 `run_summary.json` 包含排名分数、分流比例、基线探测时间和各阶段推理时间。

## 冻结回放

对已有的原生预测输出，可从其样本目录读取掩码。历史归档缺少输入快照时，工件会记录 `baseline_input_verified=false`，并检查输入的聚合物链和残基位置。使用已知与相应冻结数据配对的原始预测和输入。

```bash
.venv/bin/python -B -m mod.triattn.contact_mask \
  --prediction-dir=/path/to/baseline/predictions/theta \
  --json-path=/path/to/prepared/theta.json --bucket=128 --delta=1 \
  --output=/path/to/theta-mask.json

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B tests/triattn/verify_contact_precision.py --all \
  --mask=/path/to/theta-mask.json --mask=/path/to/beta-mask.json \
  --mask=/path/to/demo-mask.json --output-dir=/path/to/gate
```

三个冻结 bucket 依次为 128、512、2560。回放输出原精度门报告、逐样本误差及 `routing.json` 中的掩码来源与哈希。合成测试覆盖 GPU 内核解释执行、分块尾块、全遮挡行和两种方向的固定节点分流。 [冻结精度门](../../tests/triattn/ACCURACY_GATE.md)
