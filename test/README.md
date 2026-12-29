# 测试、性能分析与验收

[测试分析](analysis/README.md) · [逐批次结果](analysis/matrices.md) · [实板验收](../handbook/validation.md) · [实验协议](../handbook/experiments.md) · [技术文档](../docs/README.md)

从仓库根目录运行。[主工程](../yolo_run/CMakeLists.txt)引入[测试目标](CMakeLists.txt)，复用同一份原生运行库、系统 OpenCV 和 Rockchip SDK。已有 CSV 就能[复算汇总](#汇总与持续更新)，无需启动硬件。

| 位置 | 职责 |
|---|---|
| [cpp](cpp/) | C++17 算法、调度、DMA 租约、超时、设备故障与精度契约 |
| [python](python/) | Python 单元测试、原生命令行验证、文件协议、HTTP 和文档回归 |
| [support](support/) | 独立测试入口、参考像素计算、采集夹具以及仅测试程序链接的故障注入 |
| [tools](tools/) | 独立基准、实板对照、WebKit 检查、视频与精度分析、报告导出 |
| [tools/trace](tools/trace/README.md) | 单路 Trace、线程与租约分析、专项性能实验及离线 HTML |
| `fixtures/` | 本机输入。`traffic` 为交通录像逐帧 JPEG，`long` 为定速长回放，`handoff` 为受控双路交接，`trace` 为格式回归样例 |
| `results/` | 本机测试输出。将本轮批量实验放入新的运行根目录，与日常工作台分开 |
| [analysis](analysis/README.md) | 场景对比、逐批次明细、长测趋势和带原始条件的历史专题 |
| [handbook/results](../handbook/results/) | 经过筛选的 CSV、JSON 和派生报告，供离线复核和工作台读取 |

## 日常回归

```bash
bash scripts/dev.sh test
ctest --test-dir yolo_run/build-rk3588 -N
ctest --test-dir yolo_run/build-rk3588 -L cpu -R 'dual_|web_frames|assignment' --output-on-failure
bash scripts/dev.sh --role system python -m unittest test.python.test_workbench
```

`check` 和 `test` 共用流程。系统 Python 只发现 `test/python/test_*.py`，需要真实应用参数的 `*_test.py` 由 CTest 或对应的运行入口调度。标定拟合另用已安装的 vision 环境。CPU 用例不打开摄像头、NPU 或 DMA 设备。测试中的构造序列只核对行为。

原先在 `test/` 内使用 `cmake --preset rk3588-release` 的工作流仍可用，可执行文件位于其构建目录的 `bin/`。一般开发只需根目录的统一入口。纯部署构建可在 `yolo_run/` 使用独立构建目录和 `-DBUILD_TESTING=OFF`。

## 实板回归

先检查设备是否空闲并设置对应的 UVC 视频节点。需要板端使用的 USB 设备支持项目的 800 × 600 MJPEG 与 YUYV 规格。[回放用例](python/replay_backpressure_test.py)建议至少提供 48 帧。MediaMTX 用例只在本机回环进行推流。测试按顺序运行，设备接入、采集失败和跳过应分别报告。

```bash
export YOLO_TEST_CAMERA=/dev/video10
export YOLO_TEST_MJPEG="$PWD/test/fixtures/traffic/manifest.jsonl"
export YOLO_TEST_HANDOFF="$PWD/test/fixtures/handoff"
export YOLO_TEST_H264="$PWD/test/rknn_video_compare_20261018_002d290d/video/002d290d-90f2bab2.mov"
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u DISPLAY -u WAYLAND_DISPLAY \
  ctest --test-dir yolo_run/build-rk3588 -L hardware -j1 --output-on-failure --no-tests=error
```

完整用例还依赖原有 SDK 测试图、MediaMTX、FFmpeg 和本地 BDD 视频包 `test/rknn_video_compare_20261018_002d290d/`。这些私有文件和大型素材不会随源码发布。部分可选素材缺失时，CTest 用返回码 77 标为跳过。全新检出可用 [媒体导入](../handbook/workbench.md)准备自有回放，按具体用例选择匹配的输入。

## 场景与输入

用 `bash scripts/dev.sh lab list` 查[场景](../configs/scenarios/catalog.json)，用 `bash scripts/dev.sh lab matrices` 查[矩阵](../configs/scenarios/matrices.json)。矩阵固定公共参数，按 `grid` 展开或按 `cases` 给定的次序执行。重复时偶数轮逆序。预热、定速、时钟、解码器、模型、预览、Web、录制、亲和性与队列容量都会影响比较，按最终 `params` 核对。全部程序与输入映射见[原生入口](../docs/README.md#从场景找到原生入口)。

以下是本机 `test/fixtures/` 下的 MJPEG 清单。共 13 份，分辨率均为 800 × 600。帧数按条目计，帧率为清单声明值。输入时间以各帧 `timestamp_ms` 为准。

| 清单目录 | 条目数 | 标称 FPS | 复用时的限制 |
|---|---:|---:|---|
| `traffic` | 1,210 | 30.107 | 原图 1280 × 720 拉伸，按源帧还原坐标。评估整段时不要拿裁短的版本替代 |
| `short`、`trace-audit` | 960、150 | 30 | 用于短窗口或追踪校验，保留各自时间线 |
| `long`、`split-soak` | 183,600、18,066 | 30、30.107 | 各循环引用 1,210 个图像路径。后者约 600 秒，不够 10 秒预热加 600 秒计量 |
| `annotated` | 205 | 5 | 202 个标注时刻的源序号间隔为 6，随后 3 帧用于排空。只对标注时刻评分 |
| `benchmark`、`camera`、`camera-8` | 900、90、8 | 30 | 历史实采，各存在源序号缺口。不能用末序号加一代替清单行数 |
| `handoff/a`、`handoff/b` | 各 180 | 30 | 分别反复使用 2、3 个 JPEG 路径，供受控交接，读至 EOF |
| `shake`、`shake-clean` | 各 180 | 30 | 清单文本相同，图像内容不同。核对 JPEG 序列摘要，再做防抖对照 |

另有 `multi/` 的独立视频与 `trace/` 的短日志样例。夹具定位与受信评测工具入口见 [paths.py](tools/paths.py)。[媒体导入](../handbook/experiments.md#从自有素材开始)可创建新清单，[长测输入](tools/trace/README.md#准备连续回放)需覆盖完整窗口。原图、设备标识、带本机路径的清单与评测包均保留在本机。

## 独立执行一组实验

下面以两份足够长的输入跑 4 轮正反序的双路调度，共 16 次。先确认回放可用、预热和测试时长足够、板端空闲。前两条命令只创建新的结果目录，`--dry-run` 用于检查计划。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/board.XXXXXXXX)
bash scripts/dev.sh lab --runs "$out/runs" batch dual-schedule --repeat 4 --dry-run
```

计划符合预期后执行。以下命令沿用同一终端的 `out`。每个批次可选择 `--keep-going` 记录单项失败后继续执行。

```bash
bash scripts/dev.sh lab --runs "$out/runs" batch dual-schedule --repeat 4 --keep-going > "$out/schedule.json"
bash scripts/dev.sh lab --runs "$out/runs" history
/usr/bin/python3 -B -m test.tools.matrix_evidence "$out/schedule.json" \
  --runs "$out/runs" --output "$out/schedule.csv"
/usr/bin/python3 -B -m test.tools.summarize_metrics "$out/schedule.csv" --output "$out/schedule.md"
```

可将 `--clip "$A" --clip "$B"` 加在矩阵名之后，指定两路素材。完整矩阵、重复顺序、标注和 P99 回归见[实验手册](../handbook/experiments.md)。同一份工程中，各运行根目录分别加锁。CLI 实验、Web 实验和模型探针另共用一把[原生执行锁](../edgevision/locking.py)。直接执行二进制和 CTest 需自行避免并行占用设备。

## 汇总与持续更新

1. **保留原件**。每次新建目录，保留 `runs/_batches/<batch>.json`、`runs/<run_id>/run.json`、命令、配置、日志、输出、Trace、标注与输入摘要。评分需用相同源帧和几何。若有评分，完成评分后再做[批次导出](tools/matrix_evidence.py)。可用批次 JSON 代替上例的 `schedule.json`。用 `bash scripts/dev.sh web --runs "$out/runs" --read-only` 查看。
2. **选对统计命令**。完整且条件可比的重复实验可用 `bash scripts/dev.sh lab --runs "$out/runs" summarize "$BATCH_ID"`。部分完成、混用节拍或实摄的批次逐次查 `report`，也可以导出后用[通用汇总](tools/summarize_metrics.py)列出各组与异常。受控调度、输入提交、ReID 与 PTQ 另有更严格的专用检查。
3. **生成候选报告**。只把独立批次的 CSV 一起输入，同名文件、重复批次、重复运行编号、计量矛盾或缺列会报错。输入为 `matrix_evidence` 的 schema 1。该命令不解析 `lab export`、Trace 专用 CSV 或 10 月的 JSON。它校验表内关系，核对日志哈希和样本仍需原始目录。
4. **更新可分发结果**。先审查实验发布范围与脱敏结果。需要纳入的新增批次使用全新文件名，放入 `handbook/results/`。生成到临时目录，核对差异后更新派生的 `test/analysis/matrices.md`、受影响的图和分析页。引用具体实验时用 `matrices.md#batch-<批次编号>`，同名矩阵再次运行也能定位到原批次。不要覆盖原有数据。全量测试会复算表和长测图。

下面的离线检查只读既有数据，生成器拒绝覆盖已有输出。新增 CSV 后先生成并检查候选版本，更新派生文件后再跑 `--check`。

```bash
review=$(mktemp -d)
/usr/bin/python3 -B -m test.tools.summarize_metrics handbook/results/*.csv --output "$review/matrices.md"
diff -u test/analysis/matrices.md "$review/matrices.md"
/usr/bin/python3 -B -m test.tools.summarize_metrics handbook/results/*.csv --check test/analysis/matrices.md
/usr/bin/python3 -B -m test.tools.soak_chart handbook/results --output "$review/soak.svg"
cmp test/analysis/soak.svg "$review/soak.svg"
bash scripts/dev.sh --role system python -B -m unittest test.python.test_summarize_metrics \
  test.python.test_soak_chart test.python.test_audit_evidence test.python.test_docs
```

## 专项脚本

| 任务 | 入口 | 先确认 |
|---|---|---|
| 采集、DMA、长测 | [采集回归](tools/validate_capture.py)、[DMA 对照](tools/benchmark_dma_capture.py)、[相机](tools/camera_soak.py)、[推流](tools/stream_soak.py) | 本机设备、格式、空闲状态和时长，实摄与回放单列 |
| MJPEG 与模型 | [清单采集](tools/live_fixture.cpp)、[实时校验](tools/validate_camera_live.py)、[吞吐](tools/benchmark_split_models.py)、[精度](tools/compare_split_precision.py) | 预热与排空、序号映射、可见域、阈值和缺帧计分 |
| 本地文件 | [固定视频](tools/benchmark_video.cpp)、[检测与跟踪](tools/compare_rknn.py)、[LK](tools/compare_lk_rga.py)、[长测](tools/soak_test.py)、[多路](tools/benchmark_multi_video.py)、[多路参考](tools/multi_reference.cpp) | 同源视频、处理时钟、限频、同步或异步、录制和退役参数，见[文件测量](analysis/video.md#复测入口) |
| 模型与时序 | [张量检查](tools/model_probe.cpp)、[准备好 RGB](tools/dual_inference_bench.cpp)、[媒体时钟](tools/timing_scenarios.py) | 权重和布局、三核分工、帧率与时间戳 |
| 质量与交接 | [交接夹具](tools/handoff.py)、[同源行人](tools/paired_bdd.py)、[身份拆分](tools/identity_breakdown.py)、[框数组比较](tools/compare_detections.py) | 原图坐标系、真值版本、通道与源编号、置信度和 IoU |
| 运行与发布 | [原始对照](tools/board_compare.py)、[工作台参考](tools/reference.py)、[长测图](tools/soak_chart.py) | 二进制、输入、资源样本和摘要齐全，避免把重复导出视为独立轮次 |

## 独立复查

- [运行记录复核](tools/audit_evidence.py)对照批次、预测流、采样文件和原生输出，逐次重算有效读数。见[本机命令与缺失数据](analysis/evidence.md#哪些文件可复算)及[两种跟踪评分口径](analysis/evidence.md#同一份轨迹的两种评分口径)。
- [DMA 链路](cpp/dma_chain_test.cpp)在测试程序内用链接包装检查从出队包到 RKNN 的缓冲身份、RGA 同步提交和输入注册。可用 `ctest --test-dir yolo_run/build-rk3588 -R '^dma_chain_' -j1 -V` 查看逐来源的计数。
- [双路 SDK 调用](cpp/dual_bindings_test.cpp)在两种调度下比较实际核掩码、线程、缓冲身份与注册回收，使用 `YOLO_TEST_HANDOFF` 目录中的 `a/manifest.jsonl`、`b/manifest.jsonl`。提供两段约 6 秒、含清晰行人的 800 × 600 MJPEG，能触发 OSNet 才能验收。
- [H.264 输出校验](cpp/h264_source_test.cpp)对 `YOLO_TEST_H264` 实际运行 MPP 和 OpenCV，逐帧检查显示方向、色差、尾帧和首帧租约。选择至少 24 帧、明确 BT.601 有限范围的[单轨 AVC1](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)。
- [录制复查](tools/recordings.py)用系统 ffprobe 解码已有多路 MJPG AVI，比较分辨率、帧数、帧率、重复数和时长。使用 `/usr/bin/python3 -B -m test.tools.recordings --runs "$out/runs" "$RUN_ID"`，可附加多个开启录制并已完成的运行号。
- [重复实验汇总](tools/pipeline_report.py)从 `matrix_evidence` 生成的 CSV 重算调度、输入绑定与 OSNet 表。使用 `/usr/bin/python3 -B -m test.tools.pipeline_report handbook/results/matrices.csv --output "$out/pipeline.md"`，输出文件须为新路径。
- [PTQ 汇总](tools/ptq_report.py)核对 18 项三核基准的条件，按模型摘要与带标注的精度报告关联。[复现步骤](../handbook/validation.md#ptq-吞吐的独立重测)会生成 JSON 与 SVG。
- [量化与跳帧](tools/ptq_coverage.py)核对单路逐帧和双路定速下相同源帧的行人框与得分。实验需要真实的 BDD 标注和导入清单，详见[按源帧比较召回](../handbook/validation.md#量化与缺帧各影响多少召回)。
- [长测分段](../handbook/experiments.md#长测分段)按源帧时间或到达时间切分单路与双路的实际检测、P99 和资源样本。
- [Trace 查询](tools/trace_pages.py)对照工作台临时索引与单独扫描，核对首帧、中间帧、末帧和最慢检测帧，另测 101 次索引查询。使用 `/usr/bin/python3 -B -m test.tools.trace_pages --runs "$out/runs" "$RUN_ID"`，选择已完成且开启 Trace 的单路实验。
- [实板对照](tools/run_board_compare.sh)使用冻结的旧程序和新程序。[交错测量](tools/dual_series.py)轮换版本与 JPEG 发布开关，逐轮保留各路统计。
- [浏览器检查](tools/browser.py)使用 WebKitGTK 和临时回环服务。`--first-run` 可独立检查空历史。采集真实相机时不保存画面截图。
- [源码分发检查](tools/distribution.py)按 Git 工作树重建临时源码副本，再验证构建、依赖和模型。输出目录、私有素材与未经授权的记录留在板端。
- [README 读数核验](python/test_readme_evidence.py)检查调度负载、提交时延、检测帧率和 PTQ 图表数据。另有[分组复算](python/test_pipeline_report.py)检查错配的权重、摘要、时间窗和评分能否被拒绝。
- [当前验收报告](../handbook/validation.md)列出实际结果、缺失条件、同输入前后对照和复现命令。
