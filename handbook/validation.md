# RK3588 板端验收与复现

本文记录 2026-12-28 在视美泰 RK3588A 上的验收。报告中的“同源双路”指同一录像进入两个独立 MPP 解码器。时间戳来自清单，跟踪器、NPU 调度和 OSNet 在实板执行。两台真实摄像头的曝光偏差和不同视角下的身份识别需要另一套证据。

逐项结果可查[矩阵表](../test/analysis/matrices.md)，跨轮变化、长测趋势及排除原因见[测试分析](../test/analysis/README.md)。后续复测请保留原批次，按[更新流程](../test/README.md#汇总与持续更新)另建记录。

## 测试范围

| 条件 | 测量对象 | 结论边界 |
|---|---|---|
| V4L2 实摄 | 本板一台 USB UVC，视频节点 `/dev/video10`，800 × 600 MJPEG、YUYV | 能验证单路吞吐和缓冲归还。另一个节点仅提供 UVC 元数据 |
| 双路定速回放 | 同一交通录像、相同源序号和时间线，COCO640 INT8、OSNet x0.25 FP16 | 观察真实硬件的并发、配对和性能。媒体偏差与真实曝光偏差分别验收 |
| 交接夹具 | 受控 JPEG 序列，两个人、三张非空静帧，含镜像缩放 | 验证事件回填、不同人不合并、目标重现与源帧对齐。身份样本高度相关 |
| BDD100K MOT | 训练集 `002d290d-90f2bab2`，1,210 个视频帧、202 个标注时刻 | 用作部署回归。单一交通片段无法代表未知场景 |
| 纯模型基准 | RGB 预处理完成之后的三个单核 Context | 计取得输出和后处理，排除采集、解码和缩放 |
| 协议与故障注入 | C++ 断言、Python 协议测试、仅限测试进程的 ioctl 和 MPP 包装 | 验证状态机和异常清理，不能替代物理拔插、实摄精度或性能测试 |

原始运行文件留在板端 `test/results/visiontrack_20261228/` 。对照的旧程序来自改动前已构建的原生应用，Git 基线 `86850c2`，当时工作树另有两处采集注释。程序副本和 SHA-256 单独保留，未改写历史。实验数据的时钟、丢帧与精度统计定义见[测量协议](experiments.md#如何读数)。

## 运行测试

在已安装工程 SDK 的板卡根目录执行。硬件用例串行运行，先确认相机空闲。选择的 `YOLO_TEST_MJPEG` 是有效的 800 × 600 基线 JPEG 清单，建议至少 48 帧。未配置输入时，有条件的硬件检查报告跳过。[测试源码](../test/README.md)随仓库发布，实际素材与设备由运行环境提供。

```bash
bash scripts/dev.sh doctor
bash scripts/dev.sh models verify
bash scripts/dev.sh test

# 需要本地 Git 工作区与可容纳临时构建的空间
/usr/bin/python3 -B -m test.tools.distribution

export YOLO_TEST_CAMERA=/dev/video10
export YOLO_TEST_MJPEG="$PWD/test/fixtures/traffic/manifest.jsonl"
export YOLO_TEST_HANDOFF="$PWD/test/fixtures/handoff"
export YOLO_TEST_H264="$PWD/test/rknn_video_compare_20261018_002d290d/video/002d290d-90f2bab2.mov"
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u DISPLAY -u WAYLAND_DISPLAY \
  ctest --test-dir yolo_run/build-rk3588 -j1 -L hardware --output-on-failure --no-tests=error
```

[独立构建检查](../test/tools/distribution.py)按 Git 已跟踪与未忽略的新文件列表生成临时副本，重新执行编译、公开测试、权重核验、依赖检查和场景解析。临时副本不包含已有构建、私有素材、历史结果与 Git 元数据。输出的 SHA-256 对按路径排序的“相对路径、空字节、文件内容的二进制 SHA-256”序列计算，便于核对参与检查的工作区。

[异常注入用例](../test/cpp/camera_disconnect_test.cpp)使用真实 DQBUF 后的描述符，故障只在测试程序中改变返回值或帧描述。另有 [MPP 完成确认](../test/cpp/mpp_completion_test.cpp)、[回放时钟跳变](../test/python/replay_deadline_test.py)、[输出上限时的有序排空](../test/cpp/replay_ordered_stop_test.cpp)和[小池反压](../test/python/replay_backpressure_test.py)。它们不修改驱动，也不会把故障帧的数量填入应用性能表。

**本轮验收**　268 项 Python 测试、3 项标定测试、25 项 CPU CTest 和 [34 项板端硬件 CTest](results/hardware.json) 全部通过。硬件套件耗时 410.10 秒，未跳过用例。双路并发用例另以 GCC ThreadSanitizer 独立运行 3 次通过。按公开文件名单生成的独立源码副本通过 CMake 配置、Ninja 构建计划、权重核验和场景加载，Python 通过 267 项，跳过需要本机 Trace 归档的一项。原生编译和硬件运行使用本板工作树。

**编码失败时的资源处理**　`encoder_quarantine` 主动注入无法确认 DMA 完成及复位的故障。为防止在途写入已回收的内存，保留该编码器及固定缓冲到进程退出，同一进程拒绝新建编码器。本次 MPP 退出打印 `cleaning leaked buffer`。这一分支只能通过退出进程回收。详见[编码生命周期](architecture.md)与[故障注入](../test/cpp/encoder_timeout_test.cpp)。

### 如何核对 MPP、RGA、RKNN 之间的缓冲

```bash
export YOLO_TEST_CAMERA=/dev/video10
export YOLO_TEST_MJPEG="$PWD/test/fixtures/traffic/manifest.jsonl"
export YOLO_TEST_HANDOFF="$PWD/test/fixtures/handoff"
env -u LD_LIBRARY_PATH -u LD_PRELOAD \
  ctest --test-dir yolo_run/build-rk3588 -R '^(dma_chain_|dual_bindings_)' -j1 -V
```

[探针](../test/cpp/dma_chain_test.cpp)只链接进测试程序。它让两份独立的 COCO640 INT8 Context 都用 Core 0，同一输入先跑 FD 路径，再跑强制 CPU 上传的正对照。先后次序避免 CPU 读窗口掩盖直接路径缺少同步的问题。

1. 追踪 `VIDIOC_QBUF` 与 `VIDIOC_DQBUF` 的槽号。实摄还要确认 MPP 接收的压缩包与刚出队的分配相同，没有再次交给在途的驱动队列。MPP 可能复制 FD，按仍有效的设备号和 inode 核对。
2. 比对 MPP 输出和 NV12 租约。检查 RGA 读写句柄对应 NV12 与目标 RGB，二者应当不同。转换按 `IM_SYNC` 成功返回。
3. 核对 `rknn_create_mem_from_fd` 的 FD 与 RGA 目标一致，观察每帧的 `rknn_set_io_mem` 和最后一次 `rknn_destroy_mem`。应用在直接路径的监测窗口内不得发起 `DMA_BUF_SYNC_READ` 或 `rknn_inputs_set`。CPU 对照必须有完整的一对读同步和一次上传。
4. 按原顺序比较检测数与类别。分数绝对差至多 10⁻⁶，四个原图坐标各至多 0.001 像素。两种方式读取相同像素，仅比较输入提交方式。颜色变换和几何的独立验证另见 [RGA 预处理用例](../test/cpp/stabilization_test.cpp)。

[CTest 明细与四轮计数](results/hardware.json)中，前两轮检查 `imcheck_t` 的输入输出句柄与 RKNN 绑定。第三、四轮将测试包装移到本机 librga 1.10.6 的十参数 `improcess` 重载，直接核对成功返回的同步转换。回放与一台实摄各 24 帧，每组观察到 24 次 NV12 → RGB 同步提交、1 次输入注册、24 次绑定和 1 次注销。应用侧整帧读窗口与上传均为 0。四次回放各检出 157 个框，实摄四次分别为 0、12、0、0 个框。没有检出目标的片段只支持路径检查。

每帧 CPU 对照上传 640 × 640 × 3 字节。计数只覆盖应用在被测路径调用的同步和上传接口。示波器、总线流量或驱动内部存储活动未测。另有单路线程化回放的 `single_trace_live` 对照，90 个共同源帧的检测结果一致。

### 双路 Worker 与实际的 SDK 调用

[双路探针](../test/cpp/dual_bindings_test.cpp)调用生产的 `runDualLive`，观察应用传入 SDK 的实参和成功返回。输入为 `YOLO_TEST_HANDOFF` 下的 `a/manifest.jsonl` 和 `b/manifest.jsonl`。两段画面中需有足够大且连续可见的行人，以触发局部跟踪和 OSNet。每次 CTest 运行新进程。探针记录缓冲关联和线程身份，SDK 调用期间不持有探针锁。探针开销不进入性能报告。

- MPP 输出面按设备号和 inode 与 RGA 注册映射。RGA 读取此前已解码的 NV12，按线程记住刚写入的 RGB，下一次绑定必须导入这个 RGB 的同一分配。每个模型输入只注册一次。上次输出未释放时禁止覆盖。
- 查看成功的 `rknn_set_core_mask`、`rknn_run` 和 `rknn_outputs_release`，检查每个掩码只有一个调用线程，每次执行前都有对应的输入。检查与程序汇总中的任务数一致。OSNet 使用单独的 128 × 256 RGB 上传。
- 结束时检查每个 RKNN 输入注册与 Context 的销毁顺序和 RGA 句柄归还。此项能证明应用实际提交的掩码和线程关系，驱动内的工作分配不在观测范围。

2026-12-28 07:11 UTC 的[探针结果](results/hardware.json)如下。A、B 各 180 帧。每行的三个数字分别是 Core 0、1、2 所属线程的 YOLO 绑定次数，按解码线程标识还原输入来源。两种策略各有 2 条解码线程和 3 条 NPU 线程。

| 策略 | A → 各核 | B → 各核 | YOLO 输入注册 / 绑定 | OSNet 上传 / 执行 | 销毁 Context |
|---|---|---|---:|---:|---:|
| 共享 | 58 / 61 / 61 | 62 / 59 / 59 | 3 / 360 | 6 / 6 | 4 |
| 独占 | 139 / 0 / 0 | 0 / 135 / 0 | 2 / 274 | 6 / 6 | 3 |

每次 YOLO 绑定都有一次 NV12 → RGB 同步转换，YOLO 的 `rknn_inputs_set` 调用为 0。另有 6 次 NV12 → BGR 同步转换用于提取行人裁剪。探针检查 MPP 的下一次 `KEY_OUTPUT_FRAME` 提交和 RGB、BGR 两类 RGA 读窗口不重叠。6 次 OSNet 均由 Core 2 的 Worker 提交。这个夹具便于核对调用关系，负载对照另用同源交通录像。最终回归再次观察到共享时 359 次 YOLO FD 绑定、独占时 278 次，均与各自的 RGA 同步提交数相同。两轮都由 Core 2 执行全部 6 次 OSNet。

### H.264 解码与文件录制

[硬件文件解码](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)的独立验收对照同一份 BT.601 有限范围 AVC1 文件。MPP 输出 NV12，按容器方向由 RGA 纠正，再由测试代码转成 BGR，与单线程 OpenCV/FFmpeg 逐帧比较。1,210 帧均为显示方向 1280 × 720，平均每通道绝对差 1.500（像素值范围 0–255），最大帧均值 1.545，出现在第 504 号源帧。保留首帧租约到解码器退出后，内容仍一致。该结果验证此片段的解码与旋转，不说明所有 H.264 色彩格式均兼容。

四路共用同一个 BDD100K MOV，文件帧率约 30.107 FPS。每路独立解码，三个单核 Context 运行交通 10 类 INT8 模型，800 × 608，关闭预览。下表摘自[实验矩阵](results/matrices.csv)，每项一次、请求 10 秒，FPS 均为四路合计。进程 CPU 按单核 100% 折算。

| 解码与输出 | 实际检测 FPS | 不重复画面 FPS | 重复帧 | 进程 CPU | 运行状态 |
|---|---:|---:|---:|---:|---|
| 软解每路 1 线程 | 38.58 | 47.53 | 721 | 428.56% | 未覆盖完整窗口 |
| 软解每路 2 线程 | 52.87 | 119.77 | 5 | 565.76% | 完成 |
| MPP | 59.44 | 120.28 | 0 | 47.60% | 完成 |
| MPP + 录制 | 58.16 | 120.31 | 0 | 324.45% | 完成 |
| MPP + 录制，每路限检 8 FPS | 31.88 | 120.33 | 0 | 303.38% | 完成 |

[修正输出时钟前](results/multi-initial.csv)，`multi-decode` 的两次 MPP 运行各输出 1,208 帧，解码迟到计数均为 0，仍重复了 38、28 帧。调整后仅推进已有源时间确认的输出时刻，本次 MPP 复测中未记录重复帧。两组录制共产生 8 个 AVI，[逐文件解码](results/recordings.json)各得到 302 帧。画面输出包含跟踪预测，四路逐帧检测仍未达到输入帧率。

```bash
movie=test/rknn_video_compare_20261018_002d290d/video/002d290d-90f2bab2.mov
for group in multi-decode multi-avc; do
    bash scripts/dev.sh lab batch "$group" --repeat 1 --keep-going \
        --input "$movie" --input "$movie" --input "$movie" --input "$movie"
done
```

**完整性**　本轮公开矩阵包含 32 组共 185 次运行、145 份评分。180 次完成并通过运行后核对，其中独占调度有 8 次未达性能门槛。除上表的单线程软解外，先前的 `multi-output` 单线程软解有 3 次时长不足、1 次录制写入滞后超过 250 ms 而失败。以上 5 次均保留在表内，未计入完整运行。

## 媒体时钟、双路配对与过早结束

[复现程序](../test/tools/timing_scenarios.py)从同一段 BDD 实际录像抽取画面，按指定时间轴重新封装，旧版和新版各执行一次抽帧边界检查。详见[输入摘要、运行号与逐通道计数](results/timing.json)。只有时间戳与容器时基受控。检测和预览均运行在本板，预览使用 Qt 离屏插件。

| 输入与时长 | 实际观测 |
|---|---|
| 两路各 180 帧，30 FPS，B 延后 8 ms，容差 20 ms | 配成 180 对，偏差 P50、P95、P99 均为 8 ms。两路实际检测 180、179 帧，离屏预览各 175 帧 |
| 同样素材，容差 5 ms | 0 对，360 帧均未进入检测。没有有效配对时偏差分位数留空 |
| 1 FPS，定长 0.5 秒 | 原版预读 2 帧、检测 1 帧。新版读取、检测和输出各 1 帧 |
| 180 帧，约 30.107 FPS，检测限 30 FPS | 原版主动跳过 89 帧，检测 91 帧。新版主动跳过 1 帧，检测 129 帧。原生输出均为 180 帧 |
| 同一 30 FPS 文件，1、2、3、4 路各跑 3 秒 | 每路均读入和输出 90 帧。各组实际检测总数 68、125、179、167。仅 4 路开启离屏预览，不宜据此比较扩展效率 |
| 9 帧与 180 帧文件同时请求 3 秒 | 只共同覆盖 0.3 秒，实验标为 `partial` |

`decoded_minus_rate_skipped` 是解码数减主动跳过数。它可能包含老程序已预读但没有发布的帧。实际推理另看 `inference_count`。固定采样时间格能减少无意跳帧，单路最多一个在途检测和一个待处理项的限制仍然生效。

```bash
out=$(mktemp -d)
bash scripts/dev.sh --role system python -B -m test.tools.timing_scenarios \
  test/rknn_video_compare_20261018_002d290d/video/002d290d-90f2bab2.mov \
  "$out/clocks" --offscreen --before "$OLD_BIN/yolo_multi"
```

可以用至少 180 帧的自有视频替换输入。没有旧版程序时省略 `--before`。`--offscreen` 使用本板已有 Qt 离屏后端，需要测量屏幕绘制时请另做物理显示验收。

## 检测一致性与模型精度

[模型张量实查](results/rk3588-20261228.json)包含全部 12 份 RKNN。另有[六种 COCO 模型的同图结果](results/coco-bus-20261228.json)与[七个行人裁剪的跨精度余弦对照](results/osnet-cosine-20261228.json)。单图没有独立真值，裁剪余弦也不是现场 ReID 正确率。

交通模型用 800 × 608、RGA 等比补边、候选下限 0.001、同步逐帧推理。对同一段 MOV 解码后的 1,210 帧按顺序逐帧比较 `detections`，核对分辨率、终态、标注摘要和预测摘要。旧应用同时做跟踪，新应用使用纯检测模式。该项只比较模型结果，处理速度不参与判断。

| 模型 | 候选数 | 变化帧 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| [FP16](results/accuracy-yolo26s_800x608_fp16.json) | 354,922 | 0 | 0.488320 | 0.243050 |
| [INT8](results/accuracy-yolo26s_800x608_int8.json) | 276,911 | 0 | 0.282747 | 0.099930 |
| [混合](results/accuracy-rk_kl_divergence_hybrid_13.json) | 363,000 | 0 | 0.470723 | 0.232319 |

4,400 个有效标注框参与评分。10 类输出中按 BDD 声明的 8 类评分。`train` 和 `motor` 的有效真值数为 0，因此只在汇总 F1 时计入其误报。mAP 对下表 6 类等权平均。混合方案在这段录像上比 INT8 版更接近 FP16。

| 类别 | 标注框 | FP16 AP50 | 混合 AP50 | INT8 AP50 |
|---|---:|---:|---:|---:|
| person | 2,587 | 0.5299 | 0.5184 | 0.2667 |
| rider | 61 | 0.2061 | 0.1999 | 0.1672 |
| car | 497 | 0.6501 | 0.6408 | 0.3593 |
| truck | 1,064 | 0.7360 | 0.7150 | 0.4473 |
| bus | 117 | 0.3536 | 0.3485 | 0.0725 |
| bike | 74 | 0.4543 | 0.4018 | 0.3836 |

三份文件的候选数量、数组对照和两列 AP 均为本轮板端运行所得。2026 年较早阶段的结果另列于[历史基线](history.md)。

```bash
bdd=test/rknn_video_compare_20261018_002d290d
bash scripts/dev.sh lab run video --input "$bdd/video/002d290d-90f2bab2.mov" \
  --set model=yolo26s_800x608_fp16 --set video_tracking=false --set video_model_async=false \
  --set detect_fps=0 --set conf_threshold=0.001 --set stride_mode=fixed
# 使用 run 命令返回的新 RUN_ID。另两轮更换模型，三份对照写入同一个新目录
scores=$(mktemp -d)
model=yolo26s_800x608_fp16
bash scripts/dev.sh lab evaluate "$RUN_ID" --mode detection --truth "$bdd" --candidate-floor 0.001
/usr/bin/python3 -B -m test.tools.compare_detections "$OLD_EVENTS" "$OLD_SCORE" \
  "runs/$RUN_ID" "runs/$RUN_ID/quality/$SCORE_FILE" > "$scores/accuracy-$model.json"
```

`SCORE_FILE` 对应该次运行 `quality/` 中使用上述参数生成的检测评分文件名。没有旧版逐帧输出可在 `lab evaluate` 后停止，仍能获得精度。旧版日志缺少内置的源文件哈希和部分配置，须另核对输入、模型和冻结的配置文件。新版评分按摘要绑定录像和预测记录。

模型文件、独立标注与旧日志必须按[评分流程](models.md#交通模型的逐帧对照)准备。对照程序在检测数组变化时以非零退出，并返回首个差异位置。检测精度报告对照旧程序的本地评估配置，须维持同一候选下限与张量契约。

### 文件跟踪与检测频率

同一 BDD100K 片段，置信度 0.25。下表是单次文件处理，计入解码、预处理、推理、跟踪和结果输出。检测与预测帧按文件模式互斥统计，未以实时时钟限速。同步逐帧、固定跨帧、动态异步和不同 LK 尺寸的配置见 [tracking 与 dense-tracking](../configs/scenarios/matrices.json)。

| 方案 | 检测 / 预测帧 | 处理秒数 | IDF1 | MOTA | ID 切换 |
|---|---:|---:|---:|---:|---:|
| FP16，逐帧检测 + ByteTrack | 1,210 / 0 | 257.30 | 0.4158 | 0.2970 | 289 |
| 混合，逐帧检测 + ByteTrack | 1,210 / 0 | 80.48 | 0.4176 | 0.2623 | 364 |
| INT8，逐帧检测 + ByteTrack | 1,210 / 0 | 72.01 | 0.2796 | 0.0555 | 210 |
| FP16，逐帧检测 + ByteTrack + LK | 1,210 / 0 | 349.90 | 0.4002 | 0.2859 | 358 |
| FP16，4 FPS 固定间隔 + LK | 152 / 1,058 | 148.62 | 0.3468 | 0.2389 | 353 |
| FP16，4 FPS 动态异步 + LK | 170 / 1,040 | 95.53 | 0.3323 | 0.1836 | 353 |
| FP16，4 FPS 动态异步 + 半尺寸 LK | 192 / 1,018 | 61.93 | 0.3210 | 0.1645 | 356 |

4 FPS 是检测策略的目标，动态模式还会触发补检。半尺寸方案的处理更快，片段上的 IDF1 更低。单看 ID 切换数也会漏掉大量未匹配目标。在独立的 `preprocessing` 两轮纯检测中，FP16 等比补边与拉伸的 F1 为 0.6054 与 0.5851。

[同配置跟踪差异](results/tracking.json)对照本轮 04:15 和 07:34 UTC 的两个开发版本。两版逐帧 27,493 个检测候选完全一致，跟踪数组自第 524 号源帧起有差异，共 673 帧。IDF1 从 0.4045 降至 0.4002，MOTA 从 0.2873 降至 0.2859，ID 切换从 348 增至 358。两个版本之间修改了匹配约束等逻辑，没有分离各项改动的因果影响。此项只对照两个开发版本，原始 Git 版本的基准另列。

```bash
for group in detection-vs-tracking preprocessing tracking dense-tracking; do
    bash scripts/dev.sh lab batch "$group" --input "$MOVIE"
done
bash scripts/dev.sh lab evaluate "$RUN_ID" --mode tracking --truth "$BDD"
```

### PTQ 吞吐的独立重测

![量化权重在检测精度、三核模型吞吐和体积之间的取舍](results/ptq.svg)

| 权重 | 三核总 FPS 中位数 | 6 次最小–最大 FPS | 相对 FP16 | Core 0 / 1 / 2 平均 `rknn_run` 耗时（ms） |
|---|---:|---:|---:|---:|
| FP16 | 13.275 | 12.80–14.60 | 1.00× | 218.76 / 217.57 / 217.93 |
| 混合量化 | 52.125 | 50.85–52.60 | 3.93× | 53.76 / 55.29 / 55.34 |
| INT8 | 61.475 | 60.60–62.30 | 4.63× | 46.25 / 47.30 / 47.13 |

[18 个窗口的 CSV](results/ptq.csv)和[汇总及输入指纹](results/ptq.json)使用同一版基准程序。这里的每核耗时描述并行压力下单个请求所等待的时间，三核总吞吐按相同墙钟区间计算。不能用吞吐的倒数代替一帧请求的延迟。每个权重的精度与吞吐来自两个独立实验，通过模型 SHA-256 对应。

[基准程序](../test/tools/dual_inference_bench.cpp)在三个线程中各持有一个模型 Context 和独立的输入张量，分别指定 NPU 掩码 1、2、4。每个 Context 预处理同一张 800 × 600 交通图一次，等比补边到 800 × 608，阈值 0.25。精度实验逐帧读取 1280 × 720 视频，筛选候选下限为 0.001。两组数据只按相同权重并列对照。三个线程共用单调时钟和一个起止区间，预热 2 秒，按推理完成时刻统计半开区间内的 20 秒。吞吐为三核完成数之和除以 20。`mean_run_ms` 只包括 `rknn_run` 的主机侧调用，吞吐同时计入了绑定、取回、浮点转换与后处理。每项结束退出进程，释放所有 Context 后才开始下一项。

同一组的三份权重都跑完再换顺序。第一轮按三组循环排列运行，第二轮反向。共 18 项，覆盖三种权重的六个排列，每种权重在每个位置各出现两次。中位数由 6 个窗口计算，另列极值范围。各核平均调用耗时按完成帧数加权。每项的独立 P50、P95、P99 存在 CSV 的 `cores.summary[].run_ms` 中，桶宽 0.1 ms。没有对不同窗口的分位数求平均。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/ptq.XXXXXXXX)
bash scripts/dev.sh lab --runs "$out/runs" batch ptq --repeat 2 \
  --input test/fixtures/traffic/0.jpg --keep-going >"$out/ptq.json"
/usr/bin/python3 -B -m test.tools.matrix_evidence "$out/ptq.json" \
  --runs "$out/runs" --output "$out/ptq.csv"
/usr/bin/python3 -B -m test.tools.ptq_report "$out/ptq.csv" \
  --accuracy handbook/results --output "$out/ptq-summary.json" --plot "$out/ptq.svg"
```

替换 `--input` 可用自己的图片测吞吐。上面的 `--accuracy handbook/results` 引用本次已收录的 BDD 精度。要替换准确率，先按上一节生成三份同条件的 `accuracy-模型ID.json`，指向新目录。[对照工具](../test/tools/ptq_report.py)核对权重摘要、视频与标注、基准输入图、程序、计时窗口和运行顺序。换图后的吞吐与原图结果应分开解释，后处理开销与图中候选分布有关。

## 调度、绑定与身份关联的成组复现

[重复测量表](results/pipeline.md)只从[批次 CSV](results/matrices.csv)提取相同输入、参数和权重可比较的分组。相机画面未锁定。CSV 中单元格为 JSON 的列包含每路结果、阶段分位数、计数器、运行条件与评分摘要。无法回放图像时仍能核对以下汇总。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/pipeline.XXXXXXXX)
/usr/bin/python3 -B -m test.tools.pipeline_report handbook/results/matrices.csv --output "$out/summary.md"
diff -u handbook/results/pipeline.md "$out/summary.md"
/usr/bin/python3 -B -m test.tools.reference handbook/results --output "$out/reference.json"
diff -u handbook/results/reference.json "$out/reference.json"
```

[工作台归档对照](results/reference.json)由[导出工具](../test/tools/reference.py)从同一组 CSV、逐帧召回分解和 PTQ 记录生成。对照表保留各次读数、运行号和来源文件摘要。浏览器访问 `/api/reference` 只读取这份公开摘要，标示测量日期并允许下载。新运行写入单独的实验历史。对比中的输入提交、模型吞吐与双路实际检测各用自己的统计范围。

### 重跑调度与输入提交

本机 `test/fixtures/traffic/manifest.jsonl` 来自该片段拉伸至 800 × 600 的旧 MJPEG 清单，约 30.107 FPS。权重为 COCO 640 INT8，启用 ReID 时使用 OSNet x0.25 FP16。双路调度保持 2 秒预热、10 秒计量，依次运行共享关、共享开、独占关、独占开，再倒序运行，整体重复一次。输入提交实验使用单路、两个 YOLO Worker、8 个输出面，关闭预览、防抖、编码和 Web，开启 Trace。每项 3 秒预热、20 秒计量。实摄只使用空闲的 UVC 视频节点。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/schedule.XXXXXXXX)
run_batch() {
  bash scripts/dev.sh lab --runs "$out/runs" batch "$@" --keep-going
}
run_batch dual-schedule --repeat 4 >"$out/dual-schedule.json"
run_batch dma-replay --repeat 4 >"$out/dma-replay.json"
run_batch dma-camera --repeat 4 --input "$CAM_A" >"$out/dma-camera.json"
/usr/bin/python3 -B -m test.tools.matrix_evidence "$out"/*.json --runs "$out/runs" --output "$out/results.csv"
/usr/bin/python3 -B -m test.tools.pipeline_report "$out/results.csv" --output "$out/summary.md"
```

缺少交通清单时，可给 `dual-schedule` 增加两次 `--clip "$clip"`，给 `dma-replay` 增加一次。确保素材至少覆盖预热和计量。没有摄像头可省略实摄命令。`npu_input` 取自单路 [Trace 区间](../yolo_run/model/yolo_engine.cpp)。直接路径包含注册或复用、输入绑定。CPU 对照包含读同步、逐行复制、读同步结束和 `rknn_inputs_set`，两者均不含 `rknn_run`。固定帧率供给下，即使提交耗时缩短，吞吐也可能受输入速率限制。

计量窗口按各自的时钟选帧。单路的检测、输入提交耗时和 FPS 排除预热，进程 CPU 取全程的 `getrusage` 差值，包含预热。双路的进程 CPU、NPU 和温度按窗口内资源样本统计。进程 CPU 的 100% 对应一个逻辑核。

### 有效供帧相同，为什么只用两个核会掉帧

每个 10 秒窗口每路输入 301 帧。[16 个窗口](results/pipeline.md)中，共享模式的 8 次全部通过既定门槛。独占模式的 8 次都完整结束，但覆盖率和检测 FPS 均未达标。判定按**每路**执行，要求检测至少 29.5 FPS、覆盖率至少 99%、校正数与检测数一致、检测 P99 不超过 150 ms 且没有日志丢失。

启用行人关联时，4 轮共享模式 A 路实际检测 301、300、301、301 帧，B 路每轮 301 帧。4 轮独占模式分别为 A 路 229、229、231、234 帧，B 路 230、224、227、229 帧。两台解码器的输入、观察时钟和计量窗口不变。独占将检测限制在各自的单个 Worker 上，Core 2 只提取特征。Core 2 负载均值的跨次中位数为 0.20%。此时每路等候检测的槽位仍只有一个，后到帧会覆盖旧帧。共享模式让 Core 2 接走两路检测，负载升至 71.45%。

共享的代价包括多一个 YOLO Context 和更多检测。RSS 峰值的跨次中位数为 140.85 MiB，独占为 111.10 MiB。每轮包含预热的 OSNet 实际调用也从独占的 19 次变成共享的 24 次。共享开关 ReID 的检测 P99 跨次中位数分别为 67.62 与 70.09 ms，单次波动大于二者差值。不能据此推断增加 OSNet 可以让检测更快。

### 连续十分钟回放

`dual-soak` 使用与调度短测相同的 1,210 张交通 JPEG，按原顺序循环，时间轴重建为 30 FPS，序号连续。两路独立解码，共用相同时间戳。COCO640 INT8 与 OSNet FP16，启用 `shared`，派发间隔 100 ms，裁剪队列每路 8 槽，关闭 Web 和预览。预热 10 秒，计量 600 秒。窗口从第一个源时间戳加预热时长开始。

| 来源 | 有效输入 | 实际检测 | 检测 FPS | 检测 P99（ms） | 待检帧被替换 |
|---|---:|---:|---:|---:|---:|
| A | 18,000 | 17,968 | 29.95 | 73.47 | 32 |
| B | 18,000 | 17,967 | 29.95 | 74.29 | 33 |
| 合计 | 36,000 | 35,935 | 59.89 | 73.94 | 65 |

替换计数读取全程计数器。窗口内覆盖率 99.82%，检测 P50 / P95 为 54.68 / 63.97 ms。按窗口内完成检测的源帧统计，Core 0 / 1 / 2 分别处理 12,009 / 12,002 / 11,924 帧。三个核的驱动负载均值为 69.43% / 71.21% / 72.78%，进程 CPU 为 76.72%。采样峰值温度 49.92 °C，进程 RSS 峰值 143.15 MiB，首末样本相差 +2.00 MiB。[逐分钟分段](results/dual-soak.json)中合计检测为 59.82–59.95 FPS，各分钟检测 P99 为 70.91–78.31 ms。一次十分钟测量不能排除长期泄漏或热降频。

**计数范围**　全程含预热。18,300 个帧对的时间差都是 0 ms，没有解码池耗尽或配对丢弃。三个核实际 YOLO 执行次数为 12,211 / 12,202 / 12,122，Core 2 还执行了 A 路 2,048、B 路 2,047 次 OSNet。两路分别有 6,814 和 7,024 份等待裁剪被替换，还有 1,365 和 1,362 份排队过期。每次行人裁剪有自己的队列和时限，不能用帧覆盖率代替身份分配成功率。该片段循环处会出现画面跳变，不用于评估轨迹和身份精度。

复现可使用自有清单，也可按下列命令从本地原片准备长测输入。`--prepare-only` 复用 Trace 工具的定速时间轴生成器。为兼容不限速实验，缺省生成 183,600 条记录并用链接复用 JPEG。计量只读取本次需要的部分。源文件和生成目录均须保留。按此方法重建的清单与本次实测清单逐字节一致，SHA-256 为 `9cfa0e21f8bef30c6cf37b1ba7075b2f09aaeb53d01bbd64e9eb5734a95b73ef`。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/soak.XXXXXXXX)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/live_fixture \
  video "$MOVIE" "$out/traffic" 1210
replay=$(/usr/bin/python3 -B test/tools/trace/benchmark.py "$out" --prepare-only \
  --fixture "$out/traffic/manifest.jsonl")
bash scripts/dev.sh lab --runs "$out/runs" batch dual-soak \
  --input "$replay" --input "$replay" > "$out/dual.json"
run_id=$(/usr/bin/python3 -c 'import json,sys;print(json.load(sys.stdin)["results"][0]["run_id"])' < "$out/dual.json")
bash scripts/dev.sh lab --runs "$out/runs" intervals "$run_id" --seconds 60
```

### 单台 USB 摄像头连续十分钟

`single-soak` 使用本机唯一的 UVC 视频节点 `/dev/video10`，800 × 600 MJPEG。COCO 640 INT8、Core 0 和 1 各一个 Context，进程限定在 A76 上，防抖开启。包队列 FIFO，待推理队列为深度 1 的最新帧，8 个解码面。开启 Trace，每秒采一次资源。关闭预览、Web 帧和编码。预热 10 秒，按帧到达时间计量 600 秒。

| 窗口计数 | 帧数 | FPS | 到达至完成 P50 / P95 / P99（ms） |
|---|---:|---:|---:|
| 有效输入 | 18,003 | 30.005 | — |
| 实际检测和校正 | 18,003 | 30.005 | 64.25 / 65.71 / 67.52 |
| 含非空轨迹预测的帧 | 514 | 0.857 | — |
| 流水线画面输出 | 18,003 | 30.005 | 23.19 / 24.44 / 26.31 |

画面输出使用当时已有的跟踪快照，不等待同帧检测。18,003 次快照预测中仅 514 帧有非空轨迹，输出时间不衡量同帧检测延迟。[每分钟读数](results/single-soak.json)显示每分钟检测 1,800–1,801 帧，检测 P99 为 65.55–71.44 ms。窗口内进程 RSS 峰值 125.12 MiB，首尾采样差 0 MiB，SoC 温度最高 50.85 °C。全程进程 CPU 为 136.42%，窗口内系统 CPU 均值为 22.24%，NPU 0 / 1 / 2 均值为 49.07% / 50.98% / 0%。

含预热全程共出队 18,304 帧，驱动序号有 1 个缺口。核对输出帧事件，首次序号从 0 跳至 2，相隔 216.0 ms，发生在预热期间。应用层无损坏包、时间戳回退、池耗尽或队列替换。压缩包 CPU 复制字节计数为 0。Trace 共 1,264,247 条事件，未闭合帧和丢失事件均为 0。有效输入检测覆盖率 100% 与传感器连续性是不同指标。现场运行时存在少量文档整理和低优先级核验任务，未并行运行第二个推理进程。

```bash
out=$(mktemp -d)
bash scripts/dev.sh lab --runs "$out/runs" batch single-soak --input "$CAM_A" > "$out/single.json"
id=$(/usr/bin/python3 -c 'import json,sys;print(json.load(sys.stdin)["results"][0]["run_id"])' < "$out/single.json")
bash scripts/dev.sh lab --runs "$out/runs" verify "$id"
bash scripts/dev.sh lab --runs "$out/runs" intervals "$id" --seconds 60
/usr/bin/python3 -B -m test.tools.trace_pages --runs "$out/runs" "$id"
```

[Trace 索引核对](results/trace-pages.json)读取 60,683,880 字节原始文件，首次建索引 26.67 秒。对首帧、中间帧、末帧和检测最慢帧分别独立全扫，四次结果与索引一致。均匀选取 101 个位置，工作台进程内查询 P50 / P95 为 14.01 / 14.65 ms，不含网络与浏览器渲染。临时索引 49,133,787 字节，关闭工作台后文件句柄已释放。原运行的 Trace 摘要在修正采集前 DQBUF 区间归属之前生成，复核使用原始二进制重新解析。

### 重跑 OSNet 派发、队列和精度

按[双路行人标注](models.md#bdd-同源双路行人身份压力检查)先生成 `clip` 和 `truth.json`。这里采用等比补边的新版导入清单，覆盖视频首尾，适用于原图真值回映。它与上一节的拉伸清单在几何上有差异。两路用同一清单，各自执行解码、检测与跟踪。

```bash
truth="$out/truth.json"
mkdir -p test/results
work=$(mktemp -d test/results/identity.XXXXXXXX)
for name in dual-osnet-rate dual-osnet-queue dual-osnet dual-ptq; do
  bash scripts/dev.sh lab --runs "$work/runs" batch "$name" \
    --clip "$clip" --clip "$clip" --repeat 2 --keep-going >"$work/$name.json"
done
/usr/bin/python3 -B - "$work" "$truth" <<'PY'
import json
from pathlib import Path
import sys
from edgevision.experiments import evaluate_run
work, truth = map(Path, sys.argv[1:])
for batch in sorted(work.glob('dual-*.json')):
    for run in json.loads(batch.read_text())['results']:
        for mode in ('detection', 'tracking', 'global'):
            evaluate_run(run['run_id'], truth, runs=work / 'runs', mode=mode, allow_missing=True)
PY
/usr/bin/python3 -B -m test.tools.matrix_evidence "$work"/dual-*.json --runs "$work/runs" --output "$work/scores.csv"
/usr/bin/python3 -B -m test.tools.pipeline_report "$work/scores.csv" --output "$work/summary.md"
```

窗口从首帧到 EOF，不设预热。Web 帧对发布上限为 8 FPS，未连接浏览器。`dual-osnet-rate` 固定队列 8 槽，`dual-osnet-queue` 固定 50 ms，两组均为 FP16。`dual-osnet` 固定 100 ms、8 槽。比较每组内部的唯一变量。不同批次中同名参数可能重复出现，保留原轮次。

`dual-ptq` 固定共享调度、OSNet FP16、100 ms、8 个裁剪槽，改用 COCO 640 split 的三种检测权重。`--repeat 2` 覆盖全部六种排列，逐次记录检测帧数、检测 P99、行人检测召回率与 F1、局部与全局 IDF1。所有标注时刻都要计分，缺少检测输出按空预测记入。因而速度不足造成的跳帧也会影响身份和召回分数。需要脱离实时性单独比较网络精度时，应使用同一组逐帧输入，参考[交通模型协议](#检测一致性与模型精度)。

### 量化与缺帧各影响多少召回

沿用上一节的输入、真值和 `dual-ptq` 批次。再用 `dense-coco` 对每份检测权重单独跑一遍不限速回放。启用 FIFO 反压和按序提交，关闭防抖与 Web，要求每个源帧都有检测结果。两条路径的压缩序列、MPP 解码、RGA 处理、权重、类别表、0.25 阈值、0.5 IoU 和忽略区都要对齐。

```bash
/usr/bin/python3 -B -m test.tools.paired_bdd "$bdd" "$manifest" "$work/single.json" --single
bash scripts/dev.sh lab --runs "$work/runs" batch dense-coco --clip "$clip" > "$work/dense-coco.json"
/usr/bin/python3 -B - "$work" <<'PY'
from edgevision.experiments import evaluate_run
from pathlib import Path
import json, sys
work = Path(sys.argv[1])
for run in json.loads((work / 'dense-coco.json').read_text())['results']:
    evaluate_run(run['run_id'], work / 'single.json', runs=work / 'runs', mode='detection')
PY
batch_id() { /usr/bin/python3 -B -c 'import json,sys;print(json.load(sys.stdin)["batch"])' < "$1"; }
/usr/bin/python3 -B -m test.tools.ptq_coverage --runs "$work/runs" \
  --dense "$(batch_id "$work/dense-coco.json")" --dual "$(batch_id "$work/dual-ptq.json")" \
  --single-truth "$work/single.json" --dual-truth "$truth" --output "$work/coverage.json"
```

[复核工具](../test/tools/ptq_coverage.py)读取已绑定哈希的预测，按相机和源帧号匹配标注时刻。两路共用同一素材，故将单路逐帧结果按真值各记一次。只在实际有检测记录的时刻比较回映至原图的行人框、分数与顺序。执行了检测但没有行人框的帧仍算覆盖。`TP` 指同一标注框最多匹配一次的正确检测数。

$$
\mathrm{TP}_{\mathrm{dual}} =
2\,\mathrm{TP}_{\mathrm{dense}}
- \mathrm{TP}_{\mathrm{missing}}
+ \Delta \mathrm{TP}_{\mathrm{common}}
$$

中间的减项只统计双路缺少检测记录的相机和时刻，在单路逐帧对照中原本能匹配的行人数。最后一项是双路与逐帧对照在共同帧上的 TP 差，有正负之分。三项都以原始观测计算。该分解用于解释检测召回，不能用于替换跟踪轨迹或推断未执行的 OSNet 匹配。

本次对照的[逐帧与缺失分解](results/coverage.json)按单路 2,587 个行人真值框、双路 5,174 个行人真值框计算。各检测器的逐帧和双路实测，共 21 次。覆盖列是 6 次的最小值与最大值，每轮最多 404 个相机标注时刻。双路召回与身份指标见[双路量化对照](results/pipeline.md#双路-coco-检测器量化对照)。

| COCO 640 | 单路逐帧 TP | 单路召回 | 双路覆盖标注时刻 | 缺帧损失的 TP | 共同帧的 TP 差 |
|---|---:|---:|---:|---:|---:|
| FP16 | 1,009 | 39.00% | 99–118 | 1,432–1,545 | 0 |
| 混合 | 744 | 28.76% | 404–404 | 0 | 0 |
| INT8 | 742 | 28.68% | 404–404 | 0 | 0 |

FP16 在双路的行人召回为 9.14%–11.33%。18 次双路实验的共同标注帧均未观察到行人框数组变化。混合量化的 6 次运行一共跳过了 3 个源帧，这 3 帧都没有标注。全局 IDF1 两种量化方案的范围相交，不能据此认定混合量化必然改善身份关联。

### 为什么检测帧覆盖率高，身份仍会缺失

对 22 次同源双路测量，每次另做检测、局部跟踪、全局关联三次标注评分。19 次实际推理 2,420 帧，3 次推理 2,419 帧。**帧覆盖率回答有多少帧做过推理。它不能说明每帧里有多少行人被找到了。**

以派发间隔批次的首项 `20261228-064522-dual-replay-c0432e861c` 为例。间隔 100 ms、队列 8 槽、OSNet FP16。双路分别对全部 1,210 帧做 YOLO，按 404 个标注帧中的 5,174 个行人框计，检测 TP 1,484、召回率 28.68%。局部跟踪 IDF1 为 0.2293，全局 IDF1 为 0.0993。该片段行人密集且有大量遮挡，受控静帧交接成绩不能外推到这里。

[按尺寸与遮挡复核](results/identity-by-size.json)只使用相同时刻同一个人的关系。每个标注框在每路记一次，去掉交汇等重复引用，按推进最远的一步归类。下表所有标注时刻两路都有检测帧。分组尺寸由原标注投影到 JPEG 的 `[0,74,800,450]` 内容区得到。小框表示宽小于 16 **或**高小于 32。真正的 OSNet 准入检查用算法给出的框，并检查分数、可见面积、跟踪状态和队列。仅凭这个分组不能断言该人已被准入规则拒绝。

| 标注分组 | 标注框 | 无合格检测框 | 缺局部 ID | 缺全局 ID | 一对一冲突 | 有 GID 且帧内匹配 |
|---|---:|---:|---:|---:|---:|---:|
| 较大，未遮挡 | 672 | 440 | 42 | 117 | 0 | 73 |
| 较大，遮挡 | 2,664 | 1,516 | 118 | 558 | 36 | 436 |
| 小框，未遮挡 | 358 | 330 | 6 | 15 | 0 | 7 |
| 小框，遮挡 | 1,480 | 1,344 | 70 | 54 | 0 | 12 |
| 合计 | 5,174 | 3,630 | 236 | 744 | 36 | 528 |

无合格框要求在置信度 0.25、IoU 0.5 下找不到匹配行人候选。已有全局 ID 且帧内匹配仍可能跨镜认错人。第一轮 6,628 项关系检查中，有 146 项正确、81 项错误、6,401 项缺少至少一个端点。每个端点的原因保存在评分文件 `links` 内，工作台“事件日志 → 标注核验”可分别查看两路原始帧。异人重叠、前后换序和标注重现可重复引用同一框，直接加总关系端点会重复计数。

```bash
# 先按上一节运行和评分，选用自己的 RUN_ID 与同一份真值
/usr/bin/python3 -B -m test.tools.identity_breakdown "$RUN_ID" --runs "$work/runs" --truth "$truth"
```

### 缩短间隔与队列的代价

- **间隔**。队列上限 8 份时，100 ms 的两轮 OSNet 完成 258、259 次，50 ms 完成 445、443 次，20 ms 完成 451、450 次。50 ms 的检测 P99 为 70.3、70.3 ms，首次分配 P50 为 512.7、523.6 ms。缩短到 20 ms 仍要满足检测优先级和局部采样冷却，其全局 IDF1 低于 50 ms 的两轮。
- **深度**。固定 50 ms，1 槽首次分配 P50 为 225.8、227.4 ms，8 槽为 508.4、514.2 ms。1 槽没有排队或推理完成时过期的样本，但满队替换达 2,881、2,899 次。两轮误判分别为 251、156，缺失 5,946、5,937。8 槽误判 104、147，缺失 6,134、6,150。替换数量和失去身份的人数没有一一对应关系，后续帧可能再次提交同一个人。
- **权重**。固定 100 ms、8 槽，两轮 FP16 的全局 IDF1 为 0.1010、0.1137，INT8 为 0.1097、0.1138，混合量化为 0.1193、0.1102。此处换的是行人外观模型，检测器始终为 COCO INT8。每项只有两轮，共享同一段录像，观察到的差异不足以在真实多视角场景中选定最优权重。

保留默认 100 ms、8 槽作为兼容配置。密集场景要先检查目标大小、遮挡、检测类别与召回率，再对比派发、过期、错误与缺失。另保留[增加可配队列前的 14 次试验](results/reid-before.csv)，当时固定 8 槽，缺少部分过期和端点分类字段，未并入新版统计。它是开发中的中间版本，前后对照基线另用 `86850c2`。

## 单路回放、过载与输出

这一节每个设置只执行一次，用于检查行为、暴露瓶颈和确定值得复测的候选。各批次的独立运行编号、参数、硬件读数和分位数见[实验 CSV](results/matrices.csv)。定速输入由 MJPEG 时间戳驱动，不限速输入由流水线和反压共同决定推进速度。两者分开读。

### 单 Context 多核与多个单核 Context

`cores` 采用单路 COCO INT8、8 个解码面、最新帧策略，防抖和 Trace 开启。预热 2 秒、计量 10 秒。每行各有一次定速和一次不限速回放。NPU 列为不限速时的驱动采样均值，进程 CPU 的 100% 表示约一个逻辑核。

| 掩码 | Context | 定速检测 FPS | 不限速输入 FPS | 不限速检测 FPS | 不限速检测 P99（ms） | NPU 0 / 1 / 2（%） | 进程 CPU（%） |
|---|---:|---:|---:|---:|---:|---|---:|
| 默认 | 1 | 24.3 | 50.6 | 24.1 | 139.78 | 79.1 / 0 / 0 | 199.43 |
| `1` | 1 | 24.3 | 55.9 | 24.3 | 128.99 | 79.8 / 0 / 0 | 194.72 |
| `3` | 1 | 22.6 | 47.3 | 22.9 | 164.22 | 74.35 / 7.83 / 0 | 192.44 |
| `7` | 1 | 22.5 | 55.7 | 23.3 | 129.72 | 75.17 / 6.58 / 6.90 | 199.75 |
| `1,2` | 2 | 30.1 | 55.4 | 46.1 | 126.83 | 78.33 / 80.33 / 0 | 216.61 |
| `1,2,4` | 3 | 30.1 | 55.2 | 55.0 | 111.13 | 62.48 / 67.75 / 66.67 | 227.25 |

`7` 是一个 Context 设置多个核的掩码。`1,2,4` 则有三套独立执行资源，可以同时处理不同帧。在这份模型和当前固件上，限定输入 30.1 FPS 时，后两项跟上了来源。解除限速后，三套单核 Context 处理了近乎全部的输入，同时消耗了更多 CPU。该结果不代表各网络在不同掩码下具有相同的伸缩性。

### 为什么要把检测、预测和输出分开

`precision` 用同一份清单、三个单核 Context，保持防抖和 Trace，关闭预览、Web 和推流。从首帧起计 10 秒。每轮均有 302 帧进入统计，输出均为 302 帧。表中预测指画面具有非空预测轨迹。画面和检测分支可在同一帧号上同时产生记录，不能将两列相加。

| 网络 | 权重 | 检测帧 | 预测帧 | 实际检测 FPS | 检测 P99（ms） |
|---|---|---:|---:|---:|---:|
| COCO 640 | FP16 | 166 | 297 | 16.6 | 234.44 |
| COCO 640 | 混合 | 302 | 301 | 30.2 | 68.34 |
| COCO 640 | INT8 | 302 | 301 | 30.2 | 63.95 |
| 交通 800 × 608 | FP16 | 147 | 296 | 14.7 | 258.46 |
| 交通 800 × 608 | 混合 | 302 | 301 | 30.2 | 72.02 |
| 交通 800 × 608 | INT8 | 302 | 301 | 30.2 | 68.23 |

`e2e` 换成同一 COCO 模型族内两种输出接口。FP16、混合、INT8 的 split 版分别检测 167、302、302 帧，图内 Top-K 版分别检测 124、252、228 帧。输出处理不同，评估时需要分别检查张量契约。这里没有同一真值上的两种输出精度对照。

### 小池过载与反压

`overload` 在不限速回放、单核 Core 0、3 个解码面、同一份 1,210 帧清单上请求 10 秒。配置、权重、标签和清单指纹已核对。[调整前记录](results/overload-before.csv)来自本轮开发中间版本。前两列的分母分别是各次窗口实际进入的有效输入帧。

| 推理队列 | 调整前检测 / 输入 | 当前检测 / 输入 | 解码池丢帧（前 → 后） | 当前等待帧 / 超时帧 | 当前检测 P99（ms） |
|---|---:|---:|---:|---:|---:|
| latest · 1 | 242 / 481 | 245 / 577 | 0 → 0 | 0 / 0 | 127.42 |
| FIFO · 4 | 9 / 1,210 | 249 / 249 | 1,201 → 0 | 244 / 0 | 274.47 |
| oldest · 4 | 12 / 1,210 | 241 / 241 | 1,198 → 0 | 236 / 0 | 304.06 |

调整前，FIFO 和 oldest 在解码面不足时仍持续耗尽输入，记录为 `partial`。不能用请求的 10 秒给这些未完成样本计算吞吐。现在[解码线程](../yolo_run/camera/single/live_pipeline.cpp)在不限速模式下保留当前压缩包，等待空闲槽或停止通知。本配置单次等待上限为 1,000 ms。FIFO 和 oldest 的全程等待总量分别约为 5,955 和 5,924 ms，最终三项均跑满 10 秒。`latest` 的 332 个未检测帧发生在待推理队列替换处。需要降低等待、保证逐帧完整或限制尾延迟时，选型依据不同。

实摄和定速回放保持无空闲解码面时的丢帧策略。单独的定速 `queues` 对照中，latest 1 槽、oldest 4 槽及 FIFO 1、4、8、16 槽均完成 302 次检测。`packet` 对照的 latest、FIFO、SPSC 各配默认调度或进程绑定 A76，也全部完成 302 次检测。单次观测不足以决定默认策略。

### 帧池、线程和输出成本

以下是板端定速交通回放。每种组合仅一次，适合查找值得复测的开销。单路为 COCO 640 INT8、三个单核 Worker、最新帧队列、10 秒计量。`buffers`、`threads`、`output` 与 `preview` 从首帧开始统计。所有轮次原生检测均为 302 / 302 帧，输出与推理线程分别统计。

| 输出条件 | 进程 CPU（%） | 到检测 P99（ms） | 到输出 P99（ms） | 输出帧数 |
|---|---:|---:|---:|---:|
| 全关 | 39.57 | 50.07 | 7.11 | 302 |
| Trace | 41.64 | 58.31 | 7.84 | 302 |
| 防抖 | 126.54 | 73.03 | 34.44 | 302 |
| 防抖 + Trace | 113.27 | 66.67 | 25.78 | 302 |
| H.264 / UDP | 39.46 | 58.32 | 6.01 | 302 |
| H.264 / UDP + Trace | 42.08 | 57.65 | 7.72 | 302 |
| 防抖 + H.264 / UDP | 159.26 | 88.24 | 49.14 | 302 |
| 防抖 + H.264 / UDP + Trace | 131.81 | 72.27 | 29.81 | 302 |

- 画面线程可用上次校正后的预测结果，因而画面可以先于该帧检测完成。启用防抖的四项平均防抖耗时为 15.79–23.36 ms。Trace 开关与 CPU、尾延迟变化没有一致方向。
- 本机回环 UDP、2 Mbit/s。按编码线程全程统计，四轮各完成 303 帧，编码 30.00–30.06 FPS，缓冲池丢弃、队列替换和发送错误均为零。未把入队、编码完成和接收端解码混为同一时刻。
- 单独的 `preview` 实验保留防抖和 Trace。关闭预览时进程 CPU 为 111.37%，输出 P99 为 29.43 ms。Qt 离屏预览时为 158.57%、40.03 ms，输出队列替换 3 帧，输出 299 帧。该项不含实体显示器扫描输出。
- `threads` 分别测 Worker 绑核开关及结果按序提交开关。检测 P99 在 63.07–70.16 ms。`buffers` 对照 3、6、8、12 个解码面，每种分别测试 FD 绑定和 CPU 上传。两组进程 RSS 峰值在 154.82–155.16、162.97–163.25 MiB。RSS 不能覆盖所有设备侧的 DMA-BUF 分配。

### Web 发布与真实检测

单路保留防抖和 Trace，双路使用共享调度及 OSNet。每项预热 2 秒，计量 10 秒。单路发布速率按整个运行时长计算，双路按计量窗口计算同步帧对。测试时没有 HTTP 消费者。

| 发布上限 | 单路发布（帧/s） | 单路检测 P99（ms） | 双路发布（对/s） | 双路实检帧数 | 双路检测 P99（ms） | 双路进程 CPU（%） |
|---|---:|---:|---:|---:|---:|---:|
| 关闭 | — | 66.69 | — | 601 / 602 | 66.35 | 59.43 |
| 8 | 8.03 | 62.64 | 8.00 | 602 / 602 | 58.22 | 58.68 |
| 15 | 14.98 | 64.45 | 15.00 | 602 / 602 | 59.33 | 61.04 |
| 30 | 29.88 | 62.50 | 30.00 | 602 / 602 | 58.02 | 64.62 |

单路四项各检测 301 帧。两种管线均未观察到发布队列替换或取消。即使启用 Web 的单次 P99 更小，也不能据此推出打开 Web 能缩短延迟。下节用交错顺序单独复测双路 8 对/秒的开销。

```bash
for group in buffers threads single-web dual-web output; do
    bash scripts/dev.sh lab batch "$group"
done
QT_QPA_PLATFORM=offscreen DISPLAY=:0 bash scripts/dev.sh lab batch preview
```

`output` 的推流项会向 `127.0.0.1:12340` 发送画面。复现时应确认本机端口和素材适合该测试。完整轮次及设置见[矩阵数据](results/matrices.csv)。

## 工作台验收

使用 WebKitGTK 离屏浏览器访问板端回环服务。桌面 1536 × 1024 和窄屏 390 × 844 均检查了回放、模型筛选、量化报告、实验对比和监控。窄屏实验分页与选择器改为分行后，监控各视图宽度复测为 390 像素。首次使用另在空目录检查只读提示。关闭原图后检查事件缩略图不再请求 JPEG。

- [文件视频](screenshots/video.png)与[双路回放](screenshots/workbench.png)检查播放、暂停、丢失画面后的恢复、逐帧与目标联动。受控交接截图使用[隐藏原图模式](screenshots/handoff.png)。
- [量化对照](screenshots/reference-ptq.png)按公开汇总复核，分别检查模型 FPS、mAP、文件大小、双路召回与单路逐帧召回。
- [派发时间线](screenshots/dispatch.png)从 Core 2 的行人特征任务跳转到对应帧对。单路 Trace 定位首帧、末帧、前后帧与第 16,637 号最慢检测帧，故意延迟首个请求时最终显示最后选择的帧。

启动双路回放后检查了漏收结束状态时的恢复，以及从监控页返回工作台取消任务。批量交接四项完成后在浏览器联选对比。单路 USB 实摄通过 Web 取流，隐藏原图后仍可连续查看第 1 至第 4 帧的元数据。实摄取流检查没有保存到公开截图。WebKitGTK 的结果不能替代实际手机、跨网段传输或其他浏览器验收。[复查工具](../test/tools/browser.py)的 `--help` 列出输入和操作开关。

## 双路重测协议

[重构前后对照表](results/comparison.md) · [逐轮结果与程序 SHA-256](results/comparison.json)

两版均使用共享调度、开启 OSNet、关闭 Web 和本地预览，相同的双路清单每路 30 FPS。每轮预热 3 秒、计量 20 秒，以下为三轮中位数。

| 程序 | 合计检测 FPS | 检测覆盖率 | A / B 检测 P99（ms） | 峰值 RSS（MiB） |
|---|---:|---:|---:|---:|
| 重构前 | 60.00 | 100.00% | 72.33 / 67.48 | 149.43 |
| 本轮 | 59.80 | 99.67% | 78.36 / 76.58 | 142.91 |

本轮吞吐低 0.20 FPS，两路尾延迟上升，峰值 RSS 低 6.51 MiB。计量窗口内两版都执行检测的 3,581 个源帧，类别、分数和坐标全部相同。单路防抖回放的 541 个共同帧中，497 帧裁剪区域一致且检测结果相同，其余 44 帧裁剪区域与结果均有差异。两版分时测量，温度和系统背景负载有变化，不能确定波动的单一原因。

[短时对照](../test/tools/run_board_compare.sh)保留交接事件、双路三轮、单图、单路回放和 USB 实摄，另测 Web 限频。两版应使用完全相同的输入、模型、系统库和工作目录，各写到新路径。相机画面随时间变化，只可用于确认运行与粗略趋势。

```bash
out=$(mktemp -d)
export YOLO_TEST_CAMERA=/dev/video10
export YOLO_TEST_REPLAY="$PWD/test/fixtures/long/manifest.jsonl"
export YOLO_TEST_HANDOFF="$PWD/test/fixtures/handoff"
export YOLO_TEST_IMAGE="$PWD/test/fixtures/traffic/0.jpg"
bash test/tools/run_board_compare.sh before "$OLD_BIN" "$out/before"
bash test/tools/run_board_compare.sh after yolo_run/build-rk3588 "$out/after"
/usr/bin/python3 -B -m test.tools.board_compare "$out/before" "$out/after" \
  --output "$out/summary.json" --markdown "$out/summary.md"
```

2026-12-29 的[双路调度复测](../yolo_run/deploy/DUAL_NPU_SCHEDULING.md#实板复测)使用[交错对照](../test/tools/dual_series.py)，与上表分开记录。B 是改动前程序，A 是新程序且关闭 Web，W 是新程序且 Web 发布上限 8 对/秒。六轮穷举 B、A、W 的排列，每种条件在开头、居中和末尾各出现两次。预热 10 秒，按源时间计量 60 秒。报告保留每一轮，不把各轮 P99 平均成总体 P99。Web 发布测试只覆盖原生 JPEG 分支，不含浏览器、网络或显示器。

```bash
/usr/bin/python3 -B -m test.tools.dual_series collect "$out/series" \
  --before "$OLD_BIN/camera_multi_live" --manifest "$YOLO_TEST_REPLAY"
/usr/bin/python3 -B -m test.tools.dual_series report "$out/series" \
  --output "$out/series.json" --plot "$out/series.svg"
```

## 现场仍需验证

1. **两台真实摄像头与时钟**。使用两条独立的 USB 设备路径。录入设备型号、USB 拓扑、格式、光源和曝光方式。通过同一可见时间参考核对曝光偏差，并与记录的最近邻配对偏差分别报告。
2. **真实身份与地面标定**。采集带授权、有人为真值的双视角交汇、遮挡、离开、重现和异人负例。按 `camera_id + source_sequence` 对齐。对每路做独立地面标定，用未参与拟合的点验证误差。仅对绑定该次运行的有效标定启用地面图。
3. **现场稳定性**。在现场有代表性的负载下验证 USB 中断恢复、重复启停、真实显示窗口关闭、板端散热和长时间内存变化。网络接收端需分别确认可解码性、网络延迟和可接受的丢包率。
4. **模型开发主机**。缺少原始 OSNet 工程、训练集、检查点及匹配的 Toolkit2 主机。训练、微调、重导出及独立验证集的精度需要按[主机指南](models.md#独立-linux-主机上的模型开发)复跑。

```bash
v4l2-ctl --list-devices
bash scripts/dev.sh lab plan dual-camera --input "$CAM_A" --input "$CAM_B"
bash scripts/dev.sh lab run dual-camera --input "$CAM_A" --input "$CAM_B" \
  --set schedule=shared --set reid=true --set warmup_seconds=10 \
  --set benchmark_seconds=60 --set web_fps=8 --set reconnect_attempts=2
bash scripts/dev.sh lab run dual-camera --input "$CAM_A" --input "$CAM_B" \
  --set warmup_seconds=10 --set benchmark_seconds=600 --set web_fps=0
bash scripts/dev.sh lab evaluate "$RUN_ID" --mode global --truth /data/site/people.json
bash scripts/dev.sh lab report "$RUN_ID"
```

[双摄部署](../yolo_run/deploy/DUAL_CAMERA.md) · [工作台与标定](workbench.md) · [问题排查](troubleshooting.md) · [回到项目](../README.md)
