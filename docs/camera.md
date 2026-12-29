# 相机流水线与逐帧排查

[技术文档](README.md) · [缓冲所有权](buffers.md) · [检测与跨镜算法](../handbook/architecture.md) · [实板验收](../handbook/validation.md)

排查时先确定入口和运行段，再沿源帧查找各分支的结果。**一张画面可能早于同帧检测完成，一对已同步的帧也可能只有一侧得到检测。** 线程间传递帧描述与租约，队列允许在不同位置独立丢帧。

## 入口与启动顺序

下表区分直接执行原生程序时的默认值与 [场景配置](../configs/scenarios/catalog.json)。场景还会经过 [参数校验和命令组装](../edgevision/scenarios.py)，以 `lab plan` 输出、实际运行的 `run.json` 和事件首行核对。回放与实摄共用对应的 MJPEG 程序。

| 原生入口 | 启动顺序与默认行为 | 实验场景的主要差异 |
|---|---|---|
| [camera_run](../yolo_run/camera/single/main.cpp) | 单个 YOLO 引擎 → 预处理器 → YUYV 源 → 同步循环。800 × 600，请求 15 FPS，交通 INT8。按处理帧数限帧，默认不限 | `camera-yuyv` 默认处理 150 帧 |
| [camera_live](../yolo_run/camera/single/live_cli.cpp) | 建立可选 Trace → 打开源，实摄已开流 → [runLive](../yolo_run/camera/single/live_pipeline.cpp) 建立各 Worker 的引擎、预处理器、解码器和输出分支。实摄请求 30 FPS，默认交通 INT8、防抖和预览开，推流、Web 与 Trace 关 | `single-camera`、`single-replay` 默认 COCO640 INT8、关闭预览、开启 Trace，计量 10 秒 |
| [camera_multi_live](../yolo_run/camera/dual/dual_live_main.cpp) | 核对两台不同设备或两份清单 → [runDualLive](../yolo_run/camera/dual/dual_live.cpp) 建输出、Context、每路解码器 → 分别打开源。默认 COCO640 INT8、OSNet FP16、共享调度，预览和 Web 关 | `dual-camera`、`dual-replay` 默认计量 10 秒、Web 上限 8 对/秒。`dual-handoff` 读至 EOF，上限 12 对/秒 |

单路两个原生程序省略 `--config` 和 `--model` 时选交通 INT8。显式传入 [交通配置](../yolo_run/config.yaml) 或 [COCO640 配置](../yolo_run/config/camera_coco640.yaml) 而省略 `--model` 时则沿用文件中的 FP16。双路原生入口即使换配置，仍默认加载 COCO640 INT8，需用 `--model` 指定其他兼容权重。双路要求 letterbox、640 × 640、80 类、类别 0 为 person、双输出 `split`。单路 MJPEG 另有[单输出 E2E 配置](../configs/models/coco_e2e.yaml)。

相机侧线程的创建顺序影响首帧等待。单路先启动日志与可选 Web 写线程，再依次启动校正、推理、解码、采集线程。双路在日志和可选 Web 写线程后，逐路创建采集、解码、跟踪、可选裁剪线程，最后调用 [DualNpu::start](../yolo_run/npu/dual_npu.cpp)。第一包何时成功出队取决于驱动和线程调度，不能从创建顺序推出各线程的首个完成时刻。

## 源帧、时间和计量窗

实摄共享 [V4L2 序号扩展](../yolo_run/camera/common/v4l2_sequence.h)。首个序号沿用驱动值，之后只接受在 1 至 2³¹−1 范围内的无符号差，允许 32 位自然回绕。差值减一记入 `driver_sequence_gaps`。重复和倒退计入 `sequence_dropped`，不推进水位。驱动给出单调时钟标志时采用驱动时间，否则用主机出队时间。负数、未来、重复或倒退的帧时间会被拒绝。

| 标识或时刻 | 如何定位 |
|---|---|
| [Stamp](../yolo_run/image/decoded_frame.h) 的 `frame_id` | MJPEG 实摄从 1 起按成功出队编号。坏包也消耗编号。回放按实际交付的包编号。双路分别编号，跨运行还须区分运行号和重连段 |
| 单路 `sequence`、双路 `source_sequence` | 扩展驱动序号或清单序号。MJPEG 解码也用此值核对 PTS。单路 `frame.frame_index` 从 0 起只数画面输出，不能替代源序号 |
| `timestamp_ms`、`arrival_ms` | 前者是映射到主机单调时钟的源时间，用于配对、跟踪和预测。后者记录本机出队或回放读包完成时间。`raw_timestamp_ms` 保留原始时间，先核对 `timestamp_clock` |
| `pair_id`、`dispatch_order` | 双路分别按配对成功次序和各路检测派发次序编号。前者从 1 起，两路共享。后者从 0 起，每路独立。单路内部 `Stamp.dispatch` 则从 1 起，用于可选的按序交付 |

[ReplaySource](../yolo_run/camera/common/live_media.cpp) 要求清单序号和时间各自严格递增。单路把首帧映射至本机起点，双路在建立源前将共同起点设为当时单调时钟加 100 ms，以两份清单中较早的首帧为原点，保留相对偏移。单路不限速回放可能提前读到源时间晚于当前时钟的帧，仍按源时间跟踪。

[MJPEG 源计数](../yolo_run/metrics/source_stats.cpp)中的 `observed_source_fps` 表示源节拍。实摄以首末两个有效时间戳为界，用 `dequeued − sequence_dropped + driver_sequence_gaps` 的区间增量除以相隔秒数，区间内损坏的包仍占周期。回放用已交付的包数减一，除以原清单时间跨度。核对实时性时还要看以下处理指标。

- **YUYV** 的[逐帧记录](../yolo_run/metrics/camera_stats.cpp)用 `frame_index` 和 `sequence` 定位。`latency_ms` 从该帧时间计到推理、后处理和本帧统计完成，未含写日志和首帧截图。截图使用模型输入画布，需给原图坐标的检测框重新应用缩放与补边。
- **单路 MJPEG** 按首个有效包的到达时间确定起点。定时实验中，[实验指标](../edgevision/metrics.py)按 `arrival_ms` 选取预热后的左闭右开窗口，检测延迟为 `completed_ms − arrival_ms`。首个窗外边界包仍可能送入后续分支。[原生摘要](../yolo_run/metrics/live_stats.cpp)的 `inference_count`、`frame_count` 和各阶段分布覆盖全程，其中原生结果年龄和输出延迟在定速时从源时间计，不限速时从到达计。
- **双路**按共同起点和每路 `timestamp_ms` 划窗。有效源帧在配对前计数，窗内帧可在窗后完成。对照 [DualLiveStats](../yolo_run/metrics/dual_live_stats.cpp) 的 `counted`、`full_window` 和定长回放的 `replay_covers_window`。配对、队列替换、解码、核心累计数和 OSNet 总数包含预热，不可直接用来相减还原窗内丢帧。

## 单路如何在检测未返回时画框

```mermaid
flowchart TD
    S["实摄或回放"] --> P["压缩包单槽"]
    S -.->|可选抽样| W["Web 复制 JPEG"]
    P --> D["MPP 解码与可选防抖"]
    D --> I["采样后进入推理队列"]
    I --> N["1 至 3 个独立 Worker"]
    N --> R["结果 FIFO"]
    R --> T["唯一的 ByteTrack 校正线程"]
    T --> H["最近 64 份快照"]
    D --> O["单槽画面队列"]
    H -.->|按源时间取副本| M["主线程预测与画框"]
    O --> M
    M --> E["可选 H.264 编码线程"]
    T --> J["JSONL 写线程"]
    M --> J
```

1. 解码线程用 [FrameStabilizer](../yolo_run/video/frame_stabilizer.cpp) 为当前帧固定 ROI。排除运动目标时先找不晚于**上一张灰度图**的跟踪快照，再预测到上一帧时刻。用 `mask_source_timestamp_ms`、`mask_target_timestamp_ms` 检查引用关系。防抖后的框属 800 × 600 画布，叠回原始 JPEG 时按该帧 `stabilization.roi` 反变换，见[坐标和失锁](../yolo_run/deploy/STABILIZATION.md)。
2. [FrameSampler](../yolo_run/camera/common/frame_sampler.h) 在解码、防抖之后限制检测频率。0 表示不主动限频。非零时从首个送入采样器的源时间起分桶，每桶取首帧，边界提前量为 `min(0.5, 20 / FPS)` ms，以容纳同频小抖动。错过的桶不补发。画面支路独立接收当前帧，但推理 FIFO 满时会先阻塞解码线程。
3. Worker 竞争同一推理队列，出队才分配派发序号。每个 Worker 独占预处理器、模型输入和 Context。默认 [split](../yolo_run/config/camera_live.json) 用三个单核 Context，掩码分别为 1、2、4。`all` 是一个掩码 7 的 Context，`default` 是一个由 Runtime 选核的 Context。显式 `--core-masks` 决定 Worker 的数量和绑定。`worker_affinity` 只绑各 Worker 到 CPU 4+i，`a76` 则用 `taskset` 限制整个进程到 CPU 4–7。
4. Worker 将 `Completed` 交给唯一校正线程，保留源帧信息、检测结果、完成时刻、Worker 编号和防抖信息。默认仅对已就绪的一批按源时间排序，源序号或时间未超过上次校正值时拒绝迟到结果。定时运行另写 `late_detection`，普通运行看 `late_results_dropped`。`--ordered-results on` 让 Worker 等前序结果入队，可减少乱序拒绝，也会占住等待中的 Worker。
5. 主线程在锁内复制时间不晚于画面的最新 [TrackerSnapshot](../yolo_run/tracking/byte_tracker.h)，在锁外预测和画框。无快照时 `corrected_from_sequence=-1`。有快照时用该序号查 `detection.sequence`，用 `frame_id` 查当前图本身的检测。关闭预览仍执行画面转换和输出。

| 输出字段 | 时间差或判定 |
|---|---|
| `prediction_ms` | 画面源时间减快照源时间。正值只表示引用较早快照，`tracks` 仍可为空 |
| `correction_age_ms` | 主线程完成画面处理的时间减快照对应帧的源时间。不限速时改减该帧到达时间 |
| `tracks[].last_match_age_ms` | 画面源时间减该目标上次真实匹配时间。预测不更新匹配时间，默认超过 500 ms 后不再显示。业务行未给出该目标上次匹配的源序号 |
| `stream_submitted` | 当前帧成功进入编码等待槽。后续仍可能被替换，编码、发包与播放各需独立证据 |

### 从真实 Trace 复查快照

以下是[历史实摄样例](../test/tools/trace/validation.md)中相邻两帧，COCO640 INT8、split、防抖开、预览和推流关。使用本地 `test/fixtures/trace/camera/trace.bin`，SHA-256 前 12 位为 `d0c77b0e06c0`。如有该夹具，在仓库根目录只读复算。

```bash
bash scripts/dev.sh lab trace test/fixtures/trace/camera --frame-id 1
bash scripts/dev.sh lab trace test/fixtures/trace/camera --frame-id 2
```

| frame_id | sequence | snapshot_id | 画面完成（ms） | 检测完成（ms） | 校正完成（ms） |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 空 | 6.254 | 51.524 | 51.663 |
| 2 | 2 | 1 | 4.924 | 53.727 | 53.767 |

[解析器](../edgevision/traces.py)逐帧以 Trace 的 `Capture` 事件为零点。第 2 帧输出时引用第 1 帧快照，等到第 2 帧自身检测返回时，画面早已交付。第 2 帧的 `spans` 依次涉及压缩包池资源 1、解码面资源 0、RGB 池资源 3。这里的 3 是 [Worker0 轨道号](../yolo_run/metrics/trace.h)。这些局部时间和资源编号用于追踪因果顺序，性能比较应使用完整窗口和对应版本。

## 双路如何从帧对追到全局身份

双路额外维护配对、按路校正及跨路关联三种顺序。下图按查日志的顺序连接记录，适用于 Web 和 ReID 均开启的运行。虚线表示可能缺失的记录。

```mermaid
flowchart TD
    P["frames/pairs.jsonl 中的 pair_id"] --> A["相机 0 的 frame_ids[0]"]
    P --> B["相机 1 的 frame_ids[1]"]
    P -.->|抽样和落盘| J["按 pair_id 和相机号命名的 JPEG"]
    A -.->|相机号和帧号| D0["events.jsonl 中的 detection"]
    B -.->|相机号和帧号| D1["另一路 detection"]
    D0 --> X["遍历 detections 的 det_id"]
    X -.->|相机号、帧号和检测索引| G["同次运行的 association"]
    G --> L["核对 local_id、源时间、框和分数"]
    L -.-> H["按 global_id 查另一相机的观测"]
```

1. **看配对。** [FramePairer](../yolo_run/camera/dual/frame_pairer.h) 在配对锁内每路最多留两个压缩包。若两队首相差超过默认 20 ms，先丢较早者。容差内等待较早一路的新候选，在目标时刻前后选更近者，等距取早帧。任一队首自到达起已等 50 ms 时可用现有候选。无对端则按超时或对端 EOF 丢弃。查看 `sync_drop_reasons` 区分溢出、超差、被取代、超时、EOF 和取消。配对只验证时间戳关系，曝光同步需独立测量。
2. **看派发。** [DualScheduler](../yolo_run/npu/dual_scheduler.h) 每路留一个最新待检项、两个派发后尚未校正完成的名额。结果按 `order % 2` 放入对应槽，跟踪线程以 `takeResult` 按序读取，完成校正和候选处理后才 `finishResult` 归还名额。共享模式下任一可派发项等满 33 ms 时，Core 2 下一次领取优先做检测，仍按轮询游标选路。这个门槛不抢占在途推理。核与 Context 的对应关系见[双路调度](../yolo_run/deploy/DUAL_NPU_SCHEDULING.md)。
3. **看裁剪。** 仅从匹配到局部轨迹的真实行人检测筛选，每路每帧最多 4 个。[候选门槛和关联方法](../handbook/architecture.md#4--从-l-到-g)适用于同次运行。观察 `crop_frame_replaced` 判断整批原图是否被替换，`crop_queue_replaced` 判断小图是否被替换。两路共享 [OSNet 派发间隔](../yolo_run/npu/dual_schedule_options.h)，默认 100 ms。每个局部 ID 的 1 秒采样间隔另按已派发裁剪的源时间检查。等待和执行都消耗从源帧起算的 500 ms 有效期。
4. **看批次。** [FeatureBatches](../yolo_run/tracking/person_reid.cpp) 按源时间分成 100 ms 批，最多保留 32 批。即使没有行人，跟踪也要推进水位。待裁帧、已排队小图、活动任务共享 `CropLease`，最后一个持有者离开才表示该批无未完成裁剪。两路水位均越过该批且批次标记已释放即可结算，也可在批末加 500 ms 后结算。已关闭批次拒绝迟到特征。特征超龄或迟到检查 `osnet_stale`，无效向量检查 `osnet_invalid`。
5. **查日志。** 开启 Web 且日志完整时，`frames/pairs.jsonl` 记录全部已配对帧，未发布图片的帧对也在其中。按 `pair_id` 得到两路 `frame_ids`，再用 `(camera_id, frame_id)` 查 `events.jsonl` 中的 `detection`。在该帧内用 `det_id` 唯一定位框，接回异步 `association`，同时核实源序号、时间、局部 ID、框和分数。[回放索引](../edgevision/replay.py) 不依赖两条记录的写入先后。本地双路预览只显示相同 `pair_id` 的画面，每路从最近 8 份快照中查找不晚于该帧的一份，预测上限为 500 ms。

分析慢帧时，在[同一条检测事件](../yolo_run/metrics/dual_live_stats.cpp)上沿时间戳相减。各阶段的 P99 可能对应不同帧，不能将这些分位数直接相加。

| 计量区间（ms） | 包含的工作 |
|---|---|
| `paired_ms − arrival_ms` | 本路到达后至配对成功。实摄还含出队后的包检查与重新排队 |
| `queued_ms − paired_ms` | 配对后交付、等待解码、MPP 解码与进入待检槽之前的处理，`decode_ms` 是其中一部分 |
| `queue_ms` | `dispatched_ms − queued_ms`。查 [Worker](../yolo_run/npu/dual_npu.cpp) 领取时刻，包含等待前序校正释放名额的时间 |
| `detected_ms − dispatched_ms` | 预处理、RKNN 调用和后处理等。`capture_to_detection_ms` 另从 `timestamp_ms` 起算，到 `detected_ms` 为止 |
| `reorder_ms`、`track_ms` | 分别为完成检测至开始局部校正、局部校正自身的时间。前者包含按序交付和跟踪线程可用性带来的等待 |
| 关联行的 `association_age_ms` | 源时间至主线程结算。减去 `completed_ms − timestamp_ms` 可观察特征已完成到结算的间隔，含批次等待和主线程处理 |

## 从等待位置定位丢帧

| 观察点 | 容量与过载处理 | 优先检查 |
|---|---|---|
| YUYV [同步采集](../yolo_run/camera/single/v4l2_camera.cpp) | 每轮最多取实际槽数个已就绪帧，归还旧帧，保留最新有效帧 | `stale_dropped` 与设备缺号分开看 |
| [单路压缩包](../yolo_run/camera/single/packet_channel.h) | 1 槽，默认替换旧等待项。`--packet-fifo on` 或不限速回放会等待空位。`--packet-spsc on` 也等待，用单生产者单消费者的原子标记与 50 μs 休眠。实验入口对应 `packet_policy=fifo` 与 `packet_policy=spsc` | `packet_pending_dropped`、`source.packet_pool_dropped`、`source.driver_sequence_gaps`。等待可能将积压传回驱动 |
| 解码面 | 实摄和定速回放无空闲面即丢。单路不限速回放持包等待，期限取 `inference_timeout_ms`，两分支归还后通知，写前重新申请 | 单路 `decoded_pool_dropped`、`surface_wait`，双路 `decode_pool_dropped` |
| [单路检测与画面](../yolo_run/camera/common/live_media.h) | 检测 `latest` 仅深度 1，`oldest` 支持 1–16 并在满时丢队首，`fifo` 满时阻塞。画面 1 槽，不限速时改为等待。不限速仍须单独设置检测策略 | `detect_rate_skipped`、`inference_pending_dropped`、`output_pending_dropped`，另查 `*_shutdown_discarded` |
| 单路结果与日志 | FIFO 容量分别为 3 和 64，各自等空间最多 250 ms，超时报错并停止 | `result_queue_peak`、`json_queue_peak`、标准错误。250 ms 只约束入队等待 |
| 双路配对之后 | 每路压缩包、预览、待裁帧各 1 槽。事件、配对与资源采样共用 256 项日志队列 | `capture_queue_replaced`、`preview_queue_replaced`、`detection_queue_replaced`。日志有替换即判错 |
| [Web 写线程](../yolo_run/camera/common/web_frames.cpp) | 1 个待写帧或帧对，按单路或相机 0 的源时间抽样，落盘后保留至多 120 帧或帧对、JPEG 合计至多 128 MiB | `web.rate_skipped`、`queue_replaced`、`queue_cancelled`。以 `frames/latest.json` 为提交标志，索引和事件日志另占空间 |

## 停止时哪些工作仍会完成

| 情形 | 单路 MJPEG | 双路 MJPEG |
|---|---|---|
| EOF 或定时收尾 | 采集、解码逐级 `finish`，排空等待项。最后一个 Worker 关闭结果入口，校正线程消费剩余结果 | 两路配对结束后关闭压缩包与 Web 入口。解码结束调用 `finishInput`，校正结束关闭待裁队列，最后一个裁剪线程调用 `finishCrops`。正常排空后结算剩余批次 |
| 主动停止 | `--max-frames` 达到画面上限时丢弃等待帧，保留已派发序号，防止按序交付时等待缺号。信号、关窗或故障可中止等待中的 Worker | 信号、关窗或故障触发 `cancel`，关闭配对器和相机侧队列，清空调度器待检、结果及裁剪等待项。取消后不再强制结算余下批次 |
| 回收 | 等采集、Web、解码、各 Worker、校正线程退出。清理 SPSC 残留和防抖、渲染访问，停止编码，再显式停源。运行错误时可能取消待写行，查标准错误中的摘要 | 等相机侧与 Web 线程、NPU Worker 退出，收尾事件写线程，读取源计数并逐路停源。最后以重命名发布 `summary.json` |

单路[推流](../yolo_run/camera/single/stream_output.cpp)有独立的收尾策略。即使正常读到 EOF，`StreamOutput::stop` 也会丢弃尚未开始编码的等待项，等待编码线程退出。查看 `stream.shutdown_discarded`。编码线程抛错只会关闭该分支，须单独检查 `stream.status` 与 `stream.error`。主线程向编码输入槽转换图像时抛错则会使主流水线报错。

实摄连续三次 1 秒轮询超时、连续 12 次坏帧或断开会报采集错误。定时实摄在窗口末保留 [3500 ms 采集余量](../yolo_run/camera/common/capture_error.h)，避免将断流当作正常结束。停流失败时单列 `shutdown_error`，保留首个运行故障。单独的停流错误归入 `capture_shutdown`，不自动重试。[实验执行器](../edgevision/experiments.py) 对可重试的采集故障按 `reconnect_attempts` 新建运行段，默认 0。不要把新段的轨迹编号接到旧段。设备访问尚未确认完成时的处理见[故障与释放](buffers.md#故障与释放)。

从仓库根目录运行以下 CPU 用例，覆盖队列关闭、采样、配对、顺序、身份结算及 Web 发布。摄像头与 SDK 故障注入见[实板回归](../test/README.md)。

```bash
bash scripts/dev.sh build
ctest --test-dir yolo_run/build-rk3588 -L cpu \
  -R '^(source_timing|live_core|dual_live_core|dual_timing|dual_concurrency|dual_tracking|web_frames)$' \
  --output-on-failure --no-tests=error
```
