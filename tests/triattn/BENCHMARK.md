# Triangle Attention 消融测速

在 AlphaFold 3 仓库根目录运行。`--variant` 可重复，按命令行出现顺序执行。内建值为 `tokamax:xla`、`tokamax:triton`、`tokamax:cudnn`，自定义实现使用现有的 `MODULE:FUNCTION` 契约。

```bash
JAX_PLATFORMS=cuda PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -B tests/triattn/benchmark.py \
  --variant tokamax:xla \
  --variant mod.triattn.example_attention:attention \
  --timing both --output-dir /tmp/af3-triattn-benchmark
```

默认使用与 `verify.py --all` 相同的 30 个事件、1,300 个 `i`。每个事件使用原始 BF16、shape、padding、方向布局、bias、mask 和 scale。`--smoke` 只跑 theta ending 的 `i=0` 所在事件。运行前按冻结基线校验输入哈希，结束后复核事件、清单和冻结基线的 SHA-256。每次选择新的输出目录。

每种计时都按**轮次 → 算子 → 事件**执行三遍。全量每种计时产出 90 条样本／算子。两个计时口径分开采样，`both` 先跑墙钟再采 GPU。文件读取、主机到设备的输入传输和每次预热均在计时外。正式调用使用与精度回放同一个 JIT 入口。CPU 可用 `JAX_PLATFORMS=cpu --timing wall` 验证工作流。

- `samples.jsonl` 保留每个模式、轮次、算子与事件的原始样本。GPU 样本包含逐 kernel 名称与时长。同一进程内的 GPU 工作应串行归属到单个算子调用。
- `run_summary.json` 记录执行状态、变体与设备信息、事件顺序和计时汇总。`event_medians_ms` 与 `event_ids` 一一对应。`round_totals_ms` 为各轮事件时长之和。
- `input_hashes.json` 记录运行前后的输入与精度基线哈希。计时失败返回非零，已写出的原始样本可用于排查。

正式比较前，在同一 GPU、软件环境、算子版本和冻结输入上对每个变体执行一次独立的 [全量精度门](ACCURACY_GATE.md)。沿用测速命令的环境，运行 `.venv/bin/python -B tests/triattn/verify.py --all --flash_attention_implementation=xla --output-dir /tmp/af3-triattn-accuracy-xla`。测试插件时传入同一 `--triangle_attention_kernel=MODULE:FUNCTION` 并另选输出目录。保留 30 个事件、1,300 个 `i`、10,400 条误差记录以及通过的 `accuracy_gate`。

## 计时边界

| 指标 | 区间和适用方式 |
| --- | --- |
| `wall_ms` | `perf_counter_ns()` 从 Python 调用前测到 `block_until_ready()` 返回。覆盖发射、排队、设备执行与完成等待。墙钟采样在 profiler 之外。 [JAX 异步发射](https://docs.jax.dev/en/latest/async_dispatch.html) |
| `gpu_kernel_sum_ms` | JAX 的 CUPTI 包装器测量一次预热后调用，并累加逐 kernel 执行时长。并发 kernel 分别计入，空档、CPU 时间与独立拷贝活动不计入。若实现内部用 GPU kernel 做布局转换，这些 kernel 计入。CUPTI 留在 benchmark wrapper，算子源码无需插桩。 [JAX CUPTI 包装器](https://github.com/jax-ml/jax/blob/jax-v0.10.2/jax/experimental/mosaic/gpu/profiler.py) |
| `gpu_stream_elapsed_ms` | CUDA Event 在真实工作 stream 上测量 start 和 stop 之间的设备区间，分辨率约 0.5 µs，包含两次发射之间的设备空档，也可能受其他 stream 影响。适用于已有原生 launcher 的算子。 [CUDA Event API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html) |

NCU 可以外部启动 JAX 或 CUDA 进程，用 `gpu__time_duration.sum` 分析单 kernel。CUDA launcher 的名称与发射序号通常稳定。JAX 需先从 CUPTI 列表识别候选 kernel，再核实 XLA 融合、自动调优和 CUDA Graph 下的发射归属。诊断 JAX 时用一个变体、`--smoke --timing wall`，按 `--kernel-id` 或 `--kernel-name` 限定目标，只读取 NCU 报告。NCU 与 JAX CUPTI 采样各用独立进程。NCU 中的 replay、序列化、缓存与时钟策略可能改变执行条件，在 NCU 进程内生成的墙钟或 Event 时长应丢弃。 [NCU CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#profile) · [NCU 时长与可复现性](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#workload-durations)

原生 CUDA 在 launcher 预先创建并复用两个可计时 Event。先预热并同步，正式调用在真实执行 stream 上记录 start、提交所有工作、记录 stop、同步 stop，最后读取时长。多 stream 时各分支须依赖 start，并在 stop 前汇合。JAX 的设备 stream 由 XLA 管理，已有的 CUDA FFI launcher 可以通过 `PlatformStream<cudaStream_t>` 访问它。 [JAX CUDA FFI](https://docs.jax.dev/en/latest/ffi.html)

## CUDA Event 示例

示例每次在同一显式 stream 中启动两个有依赖的 kernel。预热三次后记录三条 Event 样本，每次同步 stop 后再读取并校验输出。以下命令针对 A100，NCU 示例跳过六次预热发射，随后每两条 kernel 记录对应一次调用。对比时统一单位并保留 Event 跨度与 NCU 的逐 kernel 时长。

```bash
nvcc -std=c++17 -O3 -arch=sm_80 tests/triattn/cuda_event_example.cu \
  -o /tmp/af3-triattn-cuda-event
/tmp/af3-triattn-cuda-event

ncu --config-file off --clock-control none --cache-control none \
  --metrics gpu__time_duration.sum --launch-skip 6 --launch-count 6 \
  --page raw --csv --log-file /tmp/af3-triattn-cuda-ncu.csv \
  /tmp/af3-triattn-cuda-event
```

## 集群 MCP

将包含新入口的项目版本部署到 i1 的 `~/alphafold3`，把 [模板片段](cluster_templates.json) 中的三个条目合并到项目的 `tools/slurm_mcp/templates.json`。重新连接项目 MCP 后用 `cluster_templates` 核对登记项。测速和精度回放需要远端已保存的测例及项目 `.venv/bin/python`，该环境须能运行 JAX CUDA。CUDA 示例模板在 i1 编译，需要执行环境的 `PATH` 中有 `nvcc`。

| 模板 | 提交参数 |
| --- | --- |
| `triattn-benchmark` | `{"scope":"smoke","timing":"both"}` 验证接入。用 `scope=full` 执行全量，预设顺序为 XLA、dense JAX。 |
| `triattn-benchmark-accuracy` | 分别提交 `{"variant":"xla"}` 与 `{"variant":"dense-jax"}`。 |
| `triattn-cuda-event` | `{}` |

通过 `cluster_submit` 逐项提交，各用一个 UUID。待前一个 i1 作业结束后再提交下一个。用 `cluster_status` 核对退出码并用 `cluster_artifacts` 读取 `summary`。完整样本和精度明细保存在作业产物目录。新消融组合通过本地 CLI 传入，集群通过已登记的模板运行预设。
