# Pairformer INT8 消融

三项消融只作用于主干 `trunk_pairformer`。`transition-w8a8` 替换 `transition1` 的 SwiGLU 投影。`triangle-glu-w8a8` 替换 outgoing 和 incoming 的输入 Sigmoid GLU 投影。`triangle-contract-a8a8` 替换两个方向沿 \(k\) 的收缩。两个 GLU 还有各自的 W8A16 对照。BF16 控制使用仓库的原生 AF3 路径。

GLU 权重按输出列预量化，W8A8 输入在推理时按 pair 向量缩放。TriangleMul 的收缩按每个通道、每个沿 \(k\) 的向量缩放。整数点积累加到 INT32，再乘回两侧的 FP32 scale，按基线 dtype 输出。GLU 激活和乘法使用 Tokamax GPU 路径的舍入顺序。

[实测报告](RESULTS.md)记录冻结张量误差、GPU 耗时与整模型结果。

## AF3 推理与真实张量回放

以下命令在 AF3 仓库根目录运行。`prepared.json` 是带齐特征的输入，`models` 是本地 AF3 权重目录。相同输入应沿用相同的 bucket、seed、recycle、采样数和注意力实现。

```sh
.venv/bin/python scripts/run_af3_pairformer_int8.py \
  --mode=bf16 --report=results/bf16.json --capture-replay=results/replay.npz -- \
  --json_path=prepared.json --model_dir=models --output_dir=results/bf16 \
  --run_data_pipeline=false --jax_backend=gpu

.venv/bin/python scripts/bench_pairformer_int8.py \
  --backend=gpu --replay-npz=results/replay.npz --output-json=results/bench.json \
  --warmup=5 --repeats=25
```

回放保存指定主干层三个算子的各自输入及参数，默认捕获首次执行的第 0 层。用 `--capture-layer` 选择其他层。输出 JSON 包含完整算子、关键中间张量的误差及逐 pair 误差尾部。计时同步等待 GPU 输出，包含运行时激活缩放及相关后处理，权重预量化单独执行。整模型报告中的首次推理可能包含编译。

把 `--capture-replay` 去掉，并将 `--mode` 分别改为三个消融模式，使用各自的输出目录和报告。整库输入可以改用 AF3 的 `--input_dir`。对照和消融共用同一目录的预处理输入。

```sh
.venv/bin/python scripts/evaluate_pairformer_screening.py \
  --reference=results/bf16 --comparison=results/transition-w8a8 \
  --candidate-list=cohort.txt --top-k=10
```

筛选脚本以同一候选的最大 AF3 `ranking_score` 排名，逐候选核对 seed 和 sample 集合。`cohort.txt` 每行写一个正式候选 ID。`--candidate-list` 会核对两组输出都覆盖完整候选库，包括两组同时缺少某个候选的情况。正式验收时用 `--min-recall` 指定最低召回率，并记录实际使用的 K。

## i1 集群

实验作业按项目 MCP 的 300 秒上限登记。`pairformer-int8-capture` 用准备好的 θ 输入抓取真实 BF16 张量。`pairformer-int8-bench` 读取实验目录的 `replay.npz` 并输出误差和同步计时。`pairformer-int8-inference` 每次在同一个 θ 输入上运行一个消融或 BF16 对照。完整 θ 单样本比较是整模型冒烟，筛选验收以短肽库的配对排名为准。

补充模板 `pairformer-int8-beta-capture` 与 `pairformer-int8-beta-bench` 用 β 的第 16 层和 bucket 512 重复三项回放。
