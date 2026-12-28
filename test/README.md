# 测试、性能分析与验收

从仓库根目录运行。源码、测试用工具和 CTest 注册都集中在本目录。[主工程](../yolo_run/CMakeLists.txt)引入[测试目标](CMakeLists.txt)，复用本次构建的同一份原生运行库、系统 OpenCV 和 Rockchip SDK。

| 位置 | 职责 |
|---|---|
| [cpp](cpp/) | C++17 算法、调度、DMA 租约、超时、设备故障与精度契约 |
| [python](python/) | Python 单元测试、原生命令行验证、文件协议、HTTP 和文档回归 |
| [support](support/) | 独立测试入口、参考像素计算、采集夹具以及仅测试程序链接的故障注入 |
| [tools](tools/) | 独立基准、实板对照、WebKit 检查、视频与精度分析、报告导出 |
| [tools/trace](tools/trace/README.md) | 单路 Trace、线程与租约分析、专项性能实验及离线 HTML |
| `fixtures/` | 本机输入。`traffic` 为交通录像逐帧 JPEG，`long` 为定速长回放，`handoff` 为受控双路交接，`trace` 为格式回归样例 |
| `results/` | 本机测试输出。将本轮批量实验放入新的运行根目录，与日常工作台分开 |
| `reports/`、`archive/` | 本机技术记录和历史源码，默认不参与编译和测试发现 |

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

## 让测试输出独立于工作台

```bash
mkdir -p test/results
out=$(mktemp -d test/results/board.XXXXXXXX)
bash scripts/dev.sh lab --runs "$out/runs" batch dual-schedule --dry-run
bash scripts/dev.sh lab --runs "$out/runs" batch dual-schedule --keep-going > "$out/schedule.json"
bash scripts/dev.sh lab --runs "$out/runs" history
batch=$(/usr/bin/python3 -c 'import json,sys;print(json.load(sys.stdin)["batch"])' < "$out/schedule.json")
bash scripts/dev.sh lab --runs "$out/runs" summarize "$batch"
/usr/bin/python3 -B -m test.tools.matrix_evidence "$out/schedule.json" \
  --runs "$out/runs" --output "$out/schedule.csv"
bash scripts/dev.sh web --runs "$out/runs" --read-only
```

可将 `--clip "$A" --clip "$B"` 加在矩阵名之后，指定两路素材。完整矩阵、重复顺序、标注和 P99 回归见[实验手册](../handbook/experiments.md)。同一份工程中，各运行根目录分别加锁。CLI 实验、Web 实验和模型探针另共用一把[原生执行锁](../edgevision/locking.py)。直接执行二进制和 CTest 需自行避免并行占用设备。

## 独立复查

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
