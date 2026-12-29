# RK3588 双路 YOLO 与 OSNet 的实时调度

目标是两路各 30 FPS。每路统计从源时间戳到检测后处理完成的 P99，另核对检测覆盖、按序校正和日志完整性。默认使用 YOLO26s COCO640 INT8 和 OSNet x0.25 FP16。

[启动与验收](DUAL_CAMERA.md) · [双路 60 FPS 的优化过程](#双路-60-fps-的优化过程) · [实板复测](#实板复测) · [逐帧排查](../../docs/camera.md#双路如何从帧对追到全局身份)

## 三个 NPU 核如何运行四个 Context

| NPU 核与掩码 | 默认 `shared` | 对照 `dedicated` |
|---|---|---|
| Core 0 · 1 | 两路轮询做 YOLO | 只检测相机 0 |
| Core 1 · 2 | 两路轮询做 YOLO | 只检测相机 1 |
| Core 2 · 4 | 同一 Worker 串行调用 YOLO 和 OSNet | 只做 OSNet，关闭 ReID 时不创建 Worker |

[DualNpu](../npu/dual_npu.cpp) 通过各引擎的 `rknn_set_core_mask` 绑核。每个 YOLO Context 独占预处理器、RGB 目标和输出缓冲。同步 RGA、RKNN、取输出、后处理和回调都在调度锁外执行。关 ReID 时，RGA 读完即可放下该 Worker 持有的 NV12 租约。开启时，原图随结果到达跟踪线程，行人裁剪也使用这一帧。[缓冲交接与上限](DUAL_CAMERA.md#一对画面的生命周期)

## 从派发到按序校正

1. **[Worker 领帧](#worker-从哪里领帧)。** 每路留一个最新待检帧和两个已派发未校正名额。按路轮询跳过已满的通道，领取后才分配连续的 `dispatch_order`。
2. **选任务。** 只要有可派发的检测帧已等满 33 ms，Core 2 本次先做检测，仍按轮询选路。否则可领取到期的 OSNet 任务，两路共用 `--osnet-interval-ms`，默认 100 ms，可设 20–500 ms。已运行的任务不可抢占。
3. **收结果。** 每路跟踪线程按 `dispatch_order` 读取结果。完成 ByteTrack 校正并交出裁剪候选后，`finishResult` 才归还本路名额。[乱序完成时序图](../../handbook/architecture.md#3--三核调度与轨迹)
4. **退出。** 正常结束按输入、检测、校正、裁剪的顺序排空。取消时清空等待项，同时唤醒 Worker 和两路跟踪线程。执行中的调用保留租约直到完成，所有线程退出后再释放设备。[满载排空测试](../../test/cpp/dual_timing_test.cpp) · [并发与租约测试](../../test/cpp/dual_concurrency_test.cpp)

## 双路 60 FPS 的优化过程

**为什么 `rknn_run` 的 P99 几乎没变，检测 P99 却下降了 32.4%？** 看 [`DualNpu::runWorker`](../npu/dual_npu.cpp#L51-L72) 的循环。执行完 `rknn_run`，同一个线程还要取回输出、在 CPU 上筛选检测框并提交结果，之后才能领取下一帧。缩短这段时间，既让当前帧更早完成，也减少了下一帧等待 Worker 的时间。

### Worker 从哪里领帧

YOLO 的工作队列就在 [`channels_[camera].waiting`](../npu/dual_scheduler.h#L163-L167)。[两路相机](../npu/dual_scheduler.h#L239-L242)各有一个 `std::optional<DetectionJob>`，每路最多存一张待检帧。默认 `shared` 模式下，三个 Worker 共用这两个槽。

```text
源帧 → 时间戳配对 → 两路 MPP 分别解码
  ↓
YOLO 待检队列（每路只保留最新帧）
  A 路 putFrame(0, …) → channels_[0].waiting
  B 路 putFrame(1, …) → channels_[1].waiting
  ↓
Worker 领帧 → scheduler_.take(core) → takeLocked() 选路、移走帧并清空该槽
  ↓
RGA 预处理 → 绑定输入 → rknn_run → 取回输出 → CPU 后处理
  ↓
记录 detected_ms → 执行检测回调 → 提交到本路结果槽
  ├─ Worker 可以领取下一项任务
  └─ 跟踪线程按派发顺序校正 → 交出裁剪候选 → 归还本路检测名额
```

- **入队。** [解码线程](../camera/dual/dual_live.cpp#L234-L243)通过 [`npu.scheduler()` 返回的引用](../camera/dual/dual_live.cpp#L86-L88)调用 [`putFrame`](../npu/dual_scheduler.h#L43-L51)。新帧只会替换同路槽里尚未被领走的旧帧。
- **取帧。** [Worker 循环](../npu/dual_npu.cpp#L51-L59)调用 [`take(core)`](../npu/dual_scheduler.h#L90-L104)。`takeLocked` 在同一把锁内[轮询选路](../npu/dual_scheduler.h#L198-L207)、[移走任务并清空待检槽](../npu/dual_scheduler.h#L229-L236)，保证一帧只交给一个 Worker。`work_ready_` 只负责唤醒等待任务的线程。

[队列测试](../../test/cpp/dual_timing_test.cpp#L133-L145)给了一个例子。Worker 领帧前，A 路先后写入第 10、11 帧，B 路写入第 21 帧。此时两个槽里分别是 A11 和 B21，A 路记录一次替换。

两路各 30 FPS，每秒共需完成 60 次检测。三个 Worker 每秒合计有 3,000 ms 的工作时间，平摊为每次检测 **50 ms**，其中还要给 Core 2 的 OSNet 和提交结果留时间。这个平均预算用来估算吞吐余量。单帧偶尔超过 50 ms，其他 Worker 仍可能及时接手新帧。

### 检测延迟看哪几段

下表取自[实板复测](#实板复测)中关闭 Web 的两次 **600 秒长测**。每列合并两路计量窗口内的检测事件，按[逐帧时间戳](../metrics/dual_live_stats.cpp#L149-L158)分别计算各项 P99。

| 阶段 | `events.jsonl` 字段或计算式 | 原版 P99（ms） | 新版 P99（ms） |
|---|---|---:|---:|
| 采集至入队，含配对与解码 | `queued_ms - timestamp_ms` | 3.60 | 4.06 |
| 等 Worker 或本路名额 | `queue_ms` | 22.60 | **6.57** |
| `rknn_run` 调用 | `rknn_run_ms` | 37.38 | 37.38 |
| 取回输出 | `output_get_ms` | 2.35 | **0.75** |
| CPU 后处理 | `postprocess_ms` | 18.13 | **1.12** |
| Worker 领帧至检测完成，含 RGA 和输入绑定 | `detected_ms - dispatched_ms` | 58.24 | **40.28** |
| **源时间戳至检测完成** | `capture_to_detection_ms` | **73.31** | **49.57** |

最后两行的时间范围有重叠，各阶段最慢的帧也可能不同。整帧 P99 要先对每帧计算 `detected_ms - timestamp_ms` 再取分位数，不能把分段 P99 相加。检测完成后的 `reorder_ms` 和 `track_ms` 单独计量。

逐帧排查时，入队前偏慢先查 `pair_skew_ms` 和 `decode_ms`，排队偏慢查 `detection_queue_replaced`。若 Worker 领帧后耗时变长，还可对照 `rga_ms` 和 [`input_bind_ms` 等分段计时](../model/yolo_engine.cpp#L254-L295)定位预处理与输入绑定的开销。

### 1. 让 RKNN 直接返回 INT8 分数

默认模型的 `boxes[1,4,8400]` 继续取 FP32 坐标。`scores[1,80,8400]` 每帧有 672,000 个分数，原版通过 `want_float=1` 让 Runtime 全部转成 FP32。现在[引擎初始化](../model/yolo_engine.cpp#L147-L172)时检查张量，符合[量化与布局条件](../model/yolo_postprocess.cpp#L187-L192)的分数用 `want_float=0` 取回，其余合法输出沿用 FP32。

每个 YOLO Context 的分数缓冲从 **2,688,000 B 减为 672,000 B**，缩小 75%。按 60 FPS 折算，两路每秒返回的分数数组合计从 161.28 MB 减为 40.32 MB。这是输出数组的逻辑数据量，实际 DDR 带宽需另测。[实板探针](../../test/cpp/dual_bindings_test.cpp#L282-L296)会检查两份输出的类型、预分配标志与容量。

### 2. 先比较整数，再筛选和排序

本次模型的分数张量共用 `zp = -128`、`scale ≈ 0.00386143`。按 `score = (q - zp) × scale` 还原，`q = -64` 得到约 0.2471，`q = -63` 得到约 0.2510。两者刚好分处 0.25 阈值两侧。正的比例系数保证大小顺序不变，因此可以直接在 INT8 上找出每个候选的最高分。[完整适用条件](../../handbook/models.md#split-scores)

[`decodeSplit`](../model/yolo_postprocess.cpp#L122-L174) 仍然扫描全部分数。每个类别的 8,400 个位置在内存中连续，板端 GCC 将下面的 INT8 比较编译为 ARM NEON `smax`，一条向量指令可并行比较 16 对分数。

```cpp
// INT8 路径。best 初值为 -128，best[i] 保存位置 i 在已扫描类别中的最高分。
for (int cls = 0; cls < c.num_classes; ++cls) {
    const auto* class_scores = scores + size_t(cls) * anchors;
    for (size_t i = 0; i < anchors; ++i)
        best[i] = std::max(best[i], class_scores[i]);
}
```

1. 还原 8,400 个最高分。最高分低于所有可用阈值的候选直接跳过，其余按最高分选前 300 个。
2. 只还原这些候选的各类分数，最多 `300 × 80 = 24,000` 个。再从候选与类别的组合中选前 300 项，最后应用各类别阈值。同分沿用原始顺序。

第二轮允许同一位置贡献多个类别。例如[排序回归](../../test/cpp/dual_live_test.cpp#L99-L139)中只剩一个位置，两个类别的分数恰好等于各自的阈值 0.25 和 0.125，两个框都应保留。若用第一轮剩余的位置数限制第二轮的框数，就会漏掉一个框。

### 3. 只唤醒能按序取结果的跟踪线程

原版的三个 Worker 和两路跟踪线程共用 `changed_`。每次完成检测都会广播，其他等待线程也可能醒来争锁。现在 Worker 等 `work_ready_`，每路跟踪线程只等自己的 `result_ready`。

以相机 A 的派发序号 10 和 11 为例。[提交结果](../npu/dual_scheduler.h#L114-L140)时先写槽，再决定是否唤醒。

```cpp
channel.results[order % channel.results.size()].emplace(std::move(result));
if (order == channel.next_result) channel.result_ready.notify_one();
```

若 11 先完成，它留在槽中。10 到达时唤醒 A 路跟踪线程，按 10、11 的顺序校正。B 路独立推进。若两个名额都已用完，跟踪线程调用 [`finishResult` 归还名额](../camera/dual/dual_live.cpp#L294-L298)时发现还有待检帧，就唤醒 Worker，保证输入结束时的[最后一帧也能派发](../../test/cpp/dual_timing_test.cpp#L190)。

有新任务可领时，调度器仍用 `work_ready_.notify_all()` 唤醒等待中的 Worker。独占模式按相机分核，且只有 Core 2 可以领裁剪，若只唤醒一个 Worker，可能碰巧唤醒了无法处理该任务的线程。

实测同时启用了三项改动，取输出和后处理的改善可从计时直接观察，唤醒策略的独立收益没有单独测量。

### 同次提交的工程精简

- **构建。** 33 处重复的编译告警配置合并到[运行时构建入口](../CMakeLists.txt#L7)和[独立测试入口](../../test/CMakeLists.txt#L3-L18)。日常构建中的测试直接继承运行时选项。
- **参数。** Web 帧率、OSNet 间隔和队列深度共用[整数解析逻辑](../camera/dual/dual_live_main.cpp#L107-L120)，各参数保留自己的范围校验。
- **回归。** 配对、乱序和队列排空集中在[时序测试](../../test/cpp/dual_timing_test.cpp)。跨镜交接和特征过期集中在[跟踪测试](../../test/cpp/dual_tracking_test.cpp#L152)。后处理用例沿用[独立的排序对照](../../test/cpp/dual_live_test.cpp#L47)。

## 队列深度、过期和首次分配

每路最多排队 `--osnet-queue-depth` 份 RGB 裁剪，范围 1–8，默认 8。原图与小图通过批次租约衔接。排队或执行中的同一路局部 ID 会去重，派发后的采样冷却按源时间计 1 秒。距源帧时间超过 500 ms 的裁剪会在查重、入队或领取时清掉，推理完成还要复核年龄。身份关联按源时间分成 100 ms 批次，与派发限频独立。[关联和批次结算](../../handbook/architecture.md#4--从-l-到-g)

两路一直有任务、交替派发且无替换或过期时，第 $D$ 份裁剪从本路第 1 份获派起至少还要等 $2(D-1)T$，其中 $T$ 为两路共用的派发间隔。取 50 ms 时，深度 8 对应 700 ms，深度 4 对应 300 ms。缩短队列也会挤掉同帧较早入队的其他人。调参要同时查首次分配年龄、替换、漏关联和误关联。[队列与间隔对照](../../handbook/validation.md#缩短间隔与队列的代价) · [复测命令](../../handbook/validation.md#重跑-osnet-派发队列和精度)

## 实板复测

2026-12-29 在视美泰 RK3588A 上对照原版 `7e0ec5e` 与新版 `6b06260`。两路独立 MPP 回放同一份 800×600 交通清单，每路 30 FPS。固定 `shared`、ReID 开、OSNet 间隔 100 ms、每路裁剪队列 8、预览关。每次预热 10 秒，先按[交错协议](../../handbook/validation.md#双路重测协议)轮换三种条件，再按[长测协议](../../handbook/validation.md#连续十分钟回放)各跑一次 600 秒。

| 条件 | 检测帧数 / 源帧数 | 合计 FPS | 合并 P99（ms） | A / B P99（ms） | 进程 CPU | 峰值 RSS（MiB） |
|---|---:|---:|---:|---:|---:|---:|
| 原版 6 × 60 秒 | 21,563 / 21,600 | 59.89 | 73.99 | 74.65 / 73.32 | 75.52% | 141.68 |
| 新版 6 × 60 秒 | 21,600 / 21,600 | 60.00 | 49.55 | 49.57 / 49.62 | 37.97% | 137.34 |
| 新版 6 × 60 秒，Web 8 对/秒 | 21,600 / 21,600 | 60.00 | 45.40 | 45.39 / 45.42 | 37.05% | 138.30 |
| 原版 600 秒 | 35,931 / 36,000 | 59.885 | 73.31 | 73.07 / 74.08 | 76.56% | 141.33 |
| **新版 600 秒** | **36,000 / 36,000** | **60.00** | **49.57** | 49.53 / 49.65 | 40.53% | 137.11 |

合并 P99 汇集同一窗口内两路源帧的逐帧耗时，按最近秩计算。六轮行的帧数取总和，其余列取六轮中位数。进程 CPU 以一核为 100%。仅第三行开启本机 JPEG 发布，后台负载和频率会变动，不能据此推断开启 Web 会降低延迟。

**延迟与结果。** 关闭 Web 的六轮中，排队 P99 从 22.52 降至 6.62 ms，取输出从 2.33 降至 0.94 ms，后处理从 17.91 降至 1.42 ms。`rknn_run` 为 37.34 / 37.47 ms。逐轮按相机和源序号核对，短测 21,563 帧、长测 35,931 帧的共同检测结果在类别、分数、坐标和框顺序上完全一致。

**连续十分钟。** 新版每分钟两路各检测并校正 1,800 帧，合并 P99 为 49.28–49.99 ms。检测队列替换从 69 次降至 0，配对丢弃与日志丢失均为 0。三核平均负载从 69.37% / 71.11% / 72.83% 变为 69.48% / 71.05% / 72.70%，采样峰温从 50.85 降至 49.92 °C。含预热，Core 2 执行 4,166 次 OSNet，仍有 14,069 份等待裁剪被替换、2,626 份在队列中过期。检测覆盖率不能代替身份关联质量。

![六轮逐路检测 P99。每轮新程序两路均低于改动前](../../handbook/results/dual-scheduling-20261229.svg)

**错时回放。** B 路从同一片段的第 300 号 JPEG 开始，源时间整体晚 8 ms。配对容差仍为 20 ms，关闭 Web。各计量 60 秒，改动前后分别检测 3,592 / 3,600 帧和 3,600 / 3,600 帧，合并两路 P99 从 104.33 降至 82.35 ms。两版均无配对丢弃。非零时间差使[配对器](../camera/dual/frame_pairer.h)等待下一候选帧，采集至检测入队的 P99 仍约 37 ms。这项回放无法验证双 USB 曝光同步或跨视角身份精度。

[2026-12-02 历史基线](../../test/analysis/capture.md#双路回放与身份交接) · [2026-12-28 长测及复现命令](../../handbook/validation.md#连续十分钟回放)
