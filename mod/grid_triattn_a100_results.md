# GridTriangleAttention on A100

## CUDA Graph and PDL

The pinned FlashPairformer `7e27bf3` ran 9Y18 on the project i1 A100 with the
same prepared input, weights, seed, 10 recycles, and five diffusion samples.
The end-to-end trials are single warmed measurements. CUPTI collected separate
warmed forward passes with the saved diffusion samples.

| XLA command buffers | End to end (s) | Model (s) | Profiled Grid total (ms) | Grid kernels in a graph |
| --- | ---: | ---: | ---: | ---: |
| Off | 22.995 | 17.241 | 1028.450 | 0 / 4080 |
| On, minimum 3 eligible commands | 22.874 | 17.115 | 1022.600 | 4080 / 4080 |
| Runtime default | — | — | 1021.778 | 4080 / 4080 |

The explicit graph run took 0.52% less end-to-end time than graph off. The
default and explicit configurations both captured all 1360 Grid prologues,
attention kernels, and epilogues. Summed attention-kernel time was 588.915 ms
with graphs off and 588.647 ms with graphs on.

All 25 paired DockQ comparisons for the explicit graph run passed relative to
archived Flash. The worst absolute difference was 0.000250052, and the largest
ratio to the corresponding chain pair's Flash sample range was 0.003901. The
graph-off run matched the archived Flash DockQ for all 25 comparisons.

The CUDA compiler rejected `griddepcontrol.launch_dependents` and
`griddepcontrol.wait` for `sm_80`. The identical probe using
`cudaTriggerProgrammaticLaunchCompletion()` and `cudaGridDependencySynchronize()`
compiled for `sm_90`. [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)

The prediction jobs use revision `62bebbd275`, directory `predict-full/9y18/flash`.
The trace jobs use `da30eaa438`, directory `trace-full/9y18/flash`. The graph
settings and CUDA device are recorded in each `manifest.json`. The local MCP
campaign stores the reports under `.local/flash-pairformer/grid-a100-results/`.

## BF16 key loop bounds

Seven A100 core comparisons of `ea8ba81f2c` matched Flash bitwise. Times are
medians after warmup, with alternating execution order. At 2048 tokens the
outer dimension is sliced to 256 rows, and all query positions are retained.

| Tokens | Active keys | Flash (ms) | Key bounds (ms) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 384 | 0.3430 | 0.3495 | +1.9% |
| 384 | 320 | 0.3438 | 0.3085 | −10.3% |
| 2048 | 2048 | 7.8254 | 8.6760 | +10.9% |
| 2048 | 1792 | 7.7500 | 7.4694 | −3.6% |
| 2560 | 2304 | 14.1922 | 12.6493 | −10.9% |

On 9Y18, with 366 active tokens in the 384 bucket, the candidate took 22.804 s
end to end versus 22.478 s for the archived Flash run. It passed all 25 paired
DockQ comparisons, with worst absolute difference 0.000292726 and largest
ratio to the Flash sample range 0.003716. The default and key-bounded CUPTI
runs measured 1021.778 and 1027.559 ms across the 1360 Grid calls.

## Static Grid cropping

The PDB wrapper reads the valid token prefix from AF3's featurized `seq_mask`.
Only GridTriangleAttention changes its working shape. The enclosing model keeps
its original padded bucket. On 1J7D, 297 valid tokens fit the 320-token Flash
tiles inside the 384-token bucket.

| 1J7D | Grid P50 (ms) | Grid total (ms) | End to end (s) | Model (s) |
| --- | ---: | ---: | ---: | ---: |
| Archived Flash | 0.778 | 1011.35 | 20.865 | 16.833 |
| Crop, 384 → 320 | 0.509 | 658.88 | 20.570 | 16.567 |

On 3VON, 514 valid tokens use a working size of 576 inside the 640 bucket.
Total Grid time decreased from 3819.02 to 2863.19 ms, and end-to-end time
decreased from 34.208 to 33.687 s. Of the nine benchmark targets, 1J7D and
3VON are the two whose valid prefix fits a smaller multiple of 64 with this
ablation.

All 15 paired comparisons across the two targets pass. The five 1J7D scores
are identical to archived Flash. The largest difference is on 3VON A,C,
0.002996858 DockQ, or 5.31% of that pair's sample range. Prediction and trace
used `da30eaa438`. End-to-end times are single warmed runs. The trace span
starts at the projection kernel and stops at the output kernel.

## Core alternatives

The BF16 tile sweep (`ee0dd864a3`) used 256 outer pair rows, four heads, and
head depth 32. With `Bq=128`, `Bk=32`, four warps and three pipeline stages,
the core matched Flash bitwise at 384, 640 and 2560 tokens.

| Tokens | Valid keys | Flash (ms) | Selected (ms) | Latency change |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 366 | 0.3473 | 0.3180 | −8.4% |
| 640 | 628 | 0.8339 | 0.7611 | −8.7% |
| 2560 | 2560 | 13.9449 | 12.3028 | −11.8% |

The original Flash tile led the sweep at 2048 tokens. The folded-Q-and-bias
Flash core was 5–18% slower across the measured scenarios. cuDNN with the
shared bias and prefix-length dispatch took 1.67–2.30× Flash latency.

The first signed INT4 QK and BF16 PV kernel ran successfully on A100
(`40754a858c`, library SHA-256
`1354cde54acde9ee856bca593b7af24c3c6c43184fe7b90e27de7789fc2cd7b5`).
At dense 2048 × 256 it took 33.975 ms with packing and 33.528 ms prepacked,
compared with Flash at 6.773 ms. The packed and end-to-end operator entry
points matched bitwise in all seven cases. These timings precede a PDB trial for
this INT4 implementation.

## Full PDB validation of the tuned BF16 route

Revision `a2529eea74` ran all nine targets on i1, using the archived Flash
inputs, weights, seeds, 10 recycles and five diffusion samples. PXMeter matched
150 sample-level DockQ scores across 31 reference interfaces. Every absolute
difference was strictly below that interface's range across the Flash samples.
Five bilateral interface omissions on 6P1H are recorded separately. Its two
alternative reference mappings were retained and scored on the corresponding
aligned samples. All 15 aligned 6P1H scores passed and the largest delta was
0.000270215 DockQ. The cohort's worst pair was 1AIE A.1–A.3 at sample 2, with
delta 0.013861969 and ratio 0.976525 to the Flash range. These results use one
seed per target.

| Target | Flash end to end (s) | Tuned end to end (s) | Latency change |
| --- | ---: | ---: | ---: |
| 1AIE | 11.782 | 12.050 | +2.28% |
| 1F41 | 26.975 | 27.119 | +0.54% |
| 1J7D | 20.865 | 20.542 | −1.55% |
| 1KLN | 36.575 | 36.654 | +0.22% |
| 1S1Q | 16.033 | 16.192 | +0.99% |
| 3AHP | 20.487 | 20.575 | +0.43% |
| 3VON | 34.208 | 33.520 | −2.01% |
| 6P1H | 242.869 | 242.816 | −0.02% |
| 9Y18 | 22.478 | 22.643 | +0.74% |

The end-to-end measurements are single warmed runs. The geometric-mean
latency change is +0.17%. Static cropping reduced the profiled Grid span on
1J7D and 3VON as documented above. The separate 6P1H trace spans 1360 calls
and measures 98.174 s, versus 98.132 s for archived Flash. The 1993 valid
tokens still occupy the 2048-token working bucket for this route.

## Async INT4 and fused-projection INT8 core results

The A100 results for `0086b7a90b` use 256 outer rows at length 384 and
larger and four heads of depth 32. All three async INT4 schedules match the
scalar INT4 kernel bitwise across seven cases. The four-warp double buffer
is the fastest of these schedules in every tested case.

| Tokens | Valid keys | Flash (ms) | Scalar INT4, prepacked (ms) | Async INT4, prepacked (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 384 | 384 | 0.3340 | 0.8967 | 0.4206 |
| 2048 | 2048 | 6.7774 | 33.9512 | 9.4139 |
| 2560 | 2304 | 13.1229 | 50.1779 | 13.6094 |

The async schedule reduces dense-2048 kernel time by 72.3% relative to
scalar INT4. It remains 38.9% slower than Flash before packing. For Pallas
INT8 at 2048 tokens and 1993 valid keys, Flash took 7.419 ms, the prepacked
core took 9.519 ms, and the standalone preparation plus core took 10.027 ms.
The standalone timings do not include projection. Pallas INT8 has yet to
run in the full PDB harness.

## Async INT4 QK on small PDB targets

Revision `15ffefe6ca` used the four-warp double buffer with signed INT4 QK
and BF16 PV at head depth 32. Depth 16 used Flash. The A100 library SHA-256
was `c26471d6ed14ee0c86666d173f155add9e7267b94bc0aa1f19846886f0a8a487`.
Both targets ran 10 recycles and five diffusion samples with the reference
seed. Every expected interface score was available.

| Target | Bucket | DockQ comparisons passing | Worst DockQ delta | Flash range of that pair | Ratio | Flash / INT4 end to end (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1AIE | 128 | 29 / 30 | 0.028132279 | 0.027544021 | 102.14% | 11.782 / 12.366 |
| 1S1Q | 256 | 5 / 5 | 0.000344045 | 0.0128464 | 2.68% | 16.033 / 16.544 |

The 1AIE A–A.2 interface in sample 2 exceeds its sample range by 0.000588258
DockQ. The combined result is 34/35 comparisons passing, with one interface
outside the strict criterion. The latency comparison uses one warmed run per
target and route.

## 6P1H outer-row clipping

The `rowclip` route in `0086b7a90b` retains the 2048-token query/key storage
but launches the core for 1993 valid outer pair rows. It reuses the original
projection and fills the excluded rows with zero in the epilogue. Across 1360
Grid spans, CUPTI measured 95.736 s compared with 98.132 s for archived Flash
(−2.44%). One warmed end-to-end run took 240.016 s versus 242.869 s (−1.17%).

All 15 paired 6P1H DockQs pass. The largest absolute difference is 0.000294340
at A,D. The largest ratio to a chain pair's Flash sample range is 0.0108701
at B,C. The intact reference mappings give the same five bilateral omissions as
the archived Flash self-comparison.

## Static key prefix and INT4 hardware counters

The BF16 static-prefix core removes masking from complete key tiles and
shortens the final partially valid tile. In `15ffefe6ca` it matched Flash
bitwise across all five timed A100 inputs. At 2048 queries and 1993 live keys,
it took 6.992 ms versus 7.941 ms for Flash (−11.9%). At 384/366 it took
0.303 versus 0.344 ms, and at 640/514 it took 0.602 versus 0.797 ms. Those
are core-only times with 256 outer rows. A separate interpreted-CPU test
showed one BF16-ULP difference at one output among ten prefix lengths.

Nsight Compute profiled the async INT4 mode at 2048 × 256 with 1993 live
keys. The selected launch took 9.10 ms with unlocked clocks. It used 95
registers per thread and 21.76 kB of dynamic shared memory per block.
Achieved occupancy was 31.05%. The measured compute and DRAM throughput
were 74.54% and 31.44% of peak. The report shows 1.89 eligible warps per
scheduler and 25.27% of cycles with no eligible warp. This profile points to
instruction throughput and scheduling as priorities for this INT4 version.

The static-prefix PDB route in `968d686073` has passed all 135 aligned
DockQ scores on the eight targets below the 2048 bucket. Its worst delta is
0.003519571 on 3AHP A,B sample 0, or 19.14% of that interface's Flash
sample range. On 3VON, a single warmed end-to-end run fell from 34.208 to
32.917 s (−3.77%), and on 1J7D it fell from 20.865 to 20.571 s (−1.41%).
The 6P1H run used separate staged prediction and profiling jobs. The sum of
1360 CUPTI Grid spans fell from 98.132 to 87.915 s (−10.41%). One warmed
end-to-end run fell from 242.869 to 233.092 s (−4.03%). The geometric mean
end-to-end latency across all nine targets fell by 0.52%.

Across the cohort, all 149 co-observed DockQ comparisons pass automatic
mapping. For 6P1H sample 1, PXMeter maps predicted chain D to reference E
for Flash and reference D for static-prefix BF16. This leaves two one-sided
omissions. The fixed-mapping audit scores all five samples from each route
under both assignments. All 15 comparisons pass under each assignment.
Across both audits, B,C sample 3 is closest to its Flash sample range
(0.004140342 vs 0.004224466, or 98.01%). The largest absolute difference is
0.054291087 for A,E sample 1 against its range of 0.068624348. The original
automatic-mapping report and both fixed-mapping comparisons are retained in
the 6P1H results.

## BF16 prefix launch and layout sweep

Revision `47ac30368d` timed 15 warmed, synchronized JAX calls per variant
with 256 outer rows. The fastest observed configuration for each shape was:

| Tokens / live keys | Flash P50 (ms) | Prefix P50 (ms) | Query/key tile | CTA order | Stages |
| --- | ---: | ---: | --- | --- | ---: |
| 384 / 366 | 0.346 | 0.304 | 128 × 32 | legacy | 3 |
| 640 / 514 | 0.846 | 0.629 | 128 × 64 | row-local | 3 |
| 2048 / 1993 | 7.736 | 6.881 | 128 × 32 | head-fast | 3 |
| 2560 / 2560 | 14.172 | 11.401 | 64 × 64 | row-local | 2 |

At 2048 / 1993 the row-local 128 × 64 variant was within 0.003 ms of
the head-fast 128 × 32 variant. All same-tile checks of CTA ordering and
K/V layout match bitwise. Matched Nsight Compute launches for the 64 × 64
Flash and static-prefix kernels took 6.77 and 6.04 ms. Both used 128
registers per thread and achieved about 24.9% occupancy. DRAM throughput
rose from 59.85% to 68.24% of peak. Full-model timing and DockQ results
above use the earlier `968d686073` route.

Revision `20fd87f67b` runs the row-local 128 × 64 BF16 core at the
640- and 2048-token work sizes for depth 32. On 1KLN, the warmed latency
was 36.483 s versus 36.571 s for the original static-prefix route.
On 3VON, the work size is already cropped from 640 to 576, so the new
tile was ineligible and the second run repeated the original tile
(32.956 vs 32.917 s). All 25 DockQ comparisons across the two targets
pass against Flash. The worst is 1KLN A,C sample 3 at 0.005977094, or
14.59% of the Flash sample range for that pair.

The staged 6P1H `prefix128` run recorded 78.634 s of CUPTI Grid spans
across 1360 calls, down 19.87% from Flash and 10.56% from the 64-query
static-prefix run. Grid P50 and P95 were 58.701 and 60.552 ms. Summed
attention-kernel time fell from 75.831 to 67.884 s relative to the 64-query
run. One warmed end-to-end run took 220.778 s, down 9.10% from Flash and
5.28% from the 64-query route.

All 15 comparable 6P1H DockQ scores pass under the automatic chain mapping,
with the same five bilateral omissions as the Flash self-comparison.
The largest absolute difference is 0.000163646 (A,B sample 2). The largest
ratio to the corresponding Flash sample range is 1.535% (B,C sample 2).
The prediction run is `75b7842f-729a-4376-b366-e8cf54d47407` and the
CUPTI run is `5199e4c6-c740-4e30-9220-60c9b41d87a4`, under revision
`20fd87f67b`.

The combined cohort uses the 128-query runs for 1KLN and 6P1H and
the original static-prefix runs for the other seven targets. All 150
automatically mapped comparisons across 31 chain pairs pass, with no
one-sided missing entries. The largest absolute difference is 0.005977094
(1KLN A,C sample 3). The tightest margin is 3AHP A,B sample 0 at 19.14%
of its Flash sample range. The geometric mean of the nine warmed
end-to-end latency ratios is 0.9886. The scored sample inventory and run
provenance are under `grid-a100-results/verified-prefix-cohort`.

## Query-tail specialization

Revision `d52dcaf865` compares attention on the cropped work sizes with
the query tile clipped for the final live block. Timings are warmed
synchronized JAX-call P50 for 256 outer rows.

| Tokens / live keys | Static prefix (ms) | Clipped queries (ms) | Full-width key tail (ms) |
| --- | ---: | ---: | ---: |
| 320 / 297 | 0.242 | 0.242 | 0.244 |
| 576 / 514 | 0.577 | 0.564 | 0.582 |
| 640 / 628 | 0.741 | 0.740 | 0.736 |
| 2048 / 1993 | 7.180 | 7.110 | 7.508 |

Clipped queries match the static-prefix output bitwise on the live
rectangle in all four A100 workloads. The repeat sweep includes the
actual 320 and 576 work sizes and three new 64 × 64 launch orders. It
preserves bitwise parity across all matched order and K/V-layout checks.
The fastest measured variant at 576 / 514 was row-local 64 × 64 at
0.567 ms, versus 0.702 ms for Flash in that sweep. At fully dense 2560
with 256 outer rows, the legacy 64 × 64 prefix core took 10.497 ms,
versus 14.187 ms for Flash.

On 3VON, the query-tail prediction passed 10/10 DockQ comparisons, with a
maximum ratio of 6.01% to the Flash sample range. The warmed end-to-end
latency was 33.301 s against 32.917 s with the original static-prefix route
and 34.208 s with Flash. The operator gain did not translate to a gain
over the original prefix in this run.

On 1J7D, the query-tail variant passed 5/5 DockQ comparisons, with a
maximum ratio of 1.96%. Its end-to-end latency was 20.649 s, versus
20.571 s for the original prefix and 20.865 s for Flash.

## Wide tiles at 2048 and 2560

Revision `1db9da10a4` timed 21 configurations at each shape, with 256
outer rows. At 2048 / 1993 live keys, 64 × 64 row-fast produced the lowest
P50 (6.618 ms vs 6.785 ms for the end-to-end 128 × 64 configuration and
7.617 ms for the Flash core) in the synchronized JAX harness. On fully dense 2560, legacy
64 × 64 was again fastest at 10.264 ms versus 14.078 ms for Flash.
The 256-query and 128-key variants all ran but were slower. The matched
CTA-order and K/V-layout checks remained bitwise equal.

On 6P1H, the same-campaign Flash rerun took 241.999 s end to end and
98.031 s summed over 1360 Grid spans. It reproduced all 15 archived
Flash DockQ scores exactly. The 64 × 64 row-fast variant took 234.980 s
end to end and 89.350 s across the same number of Grid spans, slower
than the 128-query route at 220.778 s and 78.634 s. All 15 row-fast
DockQ comparisons pass, and the highest ratio to the Flash sample
range is 1.47%. The baseline rerun used `1db9da10a4` and the row-fast
run used `6700aca1d7`.

## Shape-based selection

The `adaptive` mode selects the Grid route on the host from the validated
sequence-mask prefix. In revision `d9ecb85`, it uses the original prefix route when the bucket
can save at least 64 tokens, the measured 128-query route at bucket 2048
and the uncropped 640-token bucket, and Flash for the remaining inputs.
Independent modes remain available for ablations.

Run the cohort from the cluster MCP project root. The launcher packages the
chosen Git revision and writes the job identity, parameters, timings, and
predictions under `.local/flash-pairformer/grid-a100-results/<revision>/`.

```sh
.cluster-mcp/.venv/bin/python -B ../af3-grid-triangle-attention-a100/scripts/launch_grid_triattn_a100.py \
  d9ecb85 --mode adaptive --job predict --job trace \
  --case 1aie --case 1f41 --case 1j7d --case 1kln --case 1s1q --case 3ahp --case 3von --case 9y18 \
  --job large-prepare --job large-predict --job large-profile
```

Timings use one warmed prediction and a separate CUPTI run with 1360
Grid calls per target. The table compares with the archived Flash
prediction and trace for each of the same prepared inputs, weights
and seeds. Runs use 10 recycles and five samples per target.

| PDB | Adaptive route | Flash end to end (s) | Adaptive end to end (s) | Flash Grid (s) | Adaptive Grid (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1AIE | Flash | 11.782 | 11.992 | 0.104 | 0.103 |
| 1F41 | Flash | 26.975 | 27.226 | 2.094 | 2.105 |
| 1J7D | Prefix | 20.865 | 20.489 | 1.011 | 0.579 |
| 1KLN | 128-query prefix | 36.575 | 36.387 | 3.848 | 3.424 |
| 1S1Q | Flash | 16.033 | 16.229 | 0.377 | 0.378 |
| 3AHP | Flash | 20.487 | 20.682 | 1.017 | 1.017 |
| 3VON | Prefix | 34.208 | 33.299 | 3.819 | 2.334 |
| 6P1H | 128-query prefix | 242.869 | 220.755 | 98.132 | 78.644 |
| 9Y18 | Flash | 22.478 | 22.646 | 1.027 | 1.033 |

The geometric mean of the nine latency ratios is 0.8580 for Grid
and 0.9901 end to end. Summed Grid time falls 19.57% from 111.429 to
89.618 s. The three smaller targets routed to the prefix save 42.76%,
11.00%, and 38.88% of Grid time for 1J7D, 1KLN, and 3VON respectively.
The five Flash fallbacks each vary by less than 0.7% in Grid time.
For 6P1H, the separate Flash rerun gives 241.999 s end to end and
98.031 s in Grid, improvements of 8.78% and 19.78% with adaptive.

All 150 DockQ comparisons across 31 chain pairs pass. The tightest
margin is the Flash fallback for 1AIE, where the A.1,A.3 sample 2
delta of 0.013842170 occupies 97.51% of the Flash sample range.
Adaptive 1J7D reproduces all five Flash values. Adaptive 6P1H reproduces
all 15 DockQ values from the independent 128-query run, with a maximum
delta of 0.000163646 and a worst ratio to sample range of 1.535%.
The paired scores, prediction manifests, device traces, and
`cohort_timing.csv` are under `grid-a100-results/d9ecb85d58`.

## Interleaved query groups

Revision `847bfaa9fa` sweeps the number of adjacent query tiles
issued for each pair row. With 2048 storage tokens, 1993 live keys,
and 256 outer rows, the 128 × 64 tile at group size eight takes
6.521 ms P50 versus 6.885 ms for row-local 128 × 64 in the same
sweep. At fully dense 2560, the fastest grouped route is 64 × 64
with two query tiles per group at 10.572 ms. Every group output
matches its same-tile row-local reference bitwise.

Nsight Compute on the original 128 × 64 row-local kernel at 2048/1993
reports 5.46 ms, 222 registers per thread, 57.34 kB dynamic shared
memory per CTA, 12.44% achieved occupancy, 94.31% L2 hit rate and
64.97% sustained SM throughput. The NCU report is under
`grid-a100-results/847bfaa9fa/prefix128-ncu/default`.

On full 6P1H, `432733d418` grouped query tiles in sets of eight for
head depth 32. The summed Grid time is 78.104 s, 0.69% below the
row-local adaptive trace, and the summed attention-kernel time is
67.315 s versus 67.892 s. End-to-end latency is 221.040 s versus
220.755 s in the corresponding warmed runs. All 15 DockQ comparisons
pass. The highest ratio to Flash sample range is 1.087%, and the
largest absolute delta is 0.000294340.

The updated adaptive selector uses the grouped schedule for live
prefixes of 1985–2047 in bucket 2048. Selection for the other PDBs
follows the same rules as the completed cohort above. The row-local
128-query schedule remains available via `--mode prefix128`.

## Verified final route

The adaptive rerun at `2bc10df031` selects the grouped core for 6P1H.
Its CUPTI trace contains 1184 grouped launches at head depth 32 and
176 standard prefix launches. Compared with the fresh Flash run,
Grid time falls from 98.031 to 77.588 s (20.85%) and warmed end-to-end
time falls from 241.999 to 220.641 s (8.83%). Compared with the
original adaptive row-local route, Grid time falls 1.34%. The dedicated
grouped ablation independently measured a 0.69% Grid reduction.

The final cohort combines this 6P1H rerun with the eight measurements
from `d9ecb85d58` whose route selection is unchanged. Across the nine
targets, the geometric mean of the latency ratios is 0.8567 for Grid
and 0.9900 end to end. The sum of the Grid times falls 20.52% from
111.429 to 88.562 s. All 150 paired DockQ scores pass. The 15 scores
on 6P1H are identical to Flash in the final run, and the limiting
1AIE comparison remains at 97.51% of its Flash sample range. The
revision-specific inputs for each target are listed in
`grid-a100-results/2bc10df031/cohort_timing.csv` and
`grid-a100-results/2bc10df031/pxmeter/adaptive-final-cohort/provenance.json`.

To rerun the final route, use `2bc10df` in the cohort command above.
To rerun only the changed target, use the three `large-*` jobs and
`--mode adaptive`.

## Default-bucket autotune

The search reads all 15 default bucket sizes from AF3's `--buckets`
declaration. Each bucket is benchmarked at the full query and key
length with up to 256 outer rows, four heads, and head depths 16 and
32. Candidate configurations vary the query and key tiles, warp count,
pipeline stages, CTA order and optional query grouping. Each
configuration runs once for numerical diagnostics. A warmed timing
sweep selects four finalists, and their median is measured again
alongside the pinned Flash configuration. The per-bucket reports
retain the raw timings, candidate configurations and diagnostics.

Run the search from the cluster MCP project root, then build the
table from the downloaded reports.

```sh
.cluster-mcp/.venv/bin/python -B ../af3-grid-triangle-attention-a100/scripts/launch_grid_triattn_a100.py \
  5d10649 --job autotune
python3 -B ../af3-grid-triangle-attention-a100/scripts/build_grid_triattn_a100_autotune_table.py \
  .local/flash-pairformer/grid-a100-results/5d10649720 \
  --output ../af3-grid-triangle-attention-a100/mod/grid_triattn_a100_autotune.json
```

`--mode autotuned` looks up the bundled table by bucket, head count
and head depth on SM80 BF16. The runtime mask controls valid rows
and keys after selection. The AF3 model bucket also serves as the
Grid storage length. The lookup uses the existing Flash route when
an entry is absent or Flash won the search.

The campaign ran on one A100 80 GB PCIe with JAX 0.10.2. Its 30
shape and head-depth entries all selected a prefix configuration
ahead of Flash. The geometric mean of the P50 ratios is 0.7798,
with a range of 0.5817–0.9616. These timings describe the dense
attention kernel calls and exclude the model prologue, epilogue,
and other inference work.

The 9Y18 prediction at revision `24978b48d2` verifies the runtime
lookup with 366 effective tokens in bucket 384. Both head depths
use 64 × 64 tiles with two query tiles per group. All 25 DockQ
comparisons pass, with the largest ratio to the Flash sample
range at 0.694%. The single warmed prediction took 22.913 s versus
22.478 s for archived Flash. This prediction verifies table
dispatch and structure quality for one target.
