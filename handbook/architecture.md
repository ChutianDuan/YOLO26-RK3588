# 一帧图像怎样成为轨迹

从双路 MJPEG 入口开始阅读。第一次只跟一帧的标识符与缓冲区，第二次再看调度、配对和异步事件。完整命令与窗口规则见[双摄运行手册](../yolo_run/deploy/DUAL_CAMERA.md)。对照源码时可直接查[相机时序](../docs/camera.md)、[缓冲所有权](../docs/buffers.md)和[文件视频](../docs/video.md)。

## 三个独立的执行环境

```mermaid
flowchart LR
    H["Linux 训练与转换主机<br/>标注 · 训练 · ONNX · 量化"] -->|候选权重和验证清单| R["登记表与板端张量检查"]
    R --> B["RK3588 原生程序<br/>C++17 / 现有 SDK"]
    S["场景和矩阵"] --> X["实验执行器<br/>参数校验 · 指纹 · 子进程"]
    X --> B
    B -->|事件 · 样本 · 摘要 · Trace| D[("runs/ 实验归档")]
    B -.->|可选限频 JPEG| P["有界画面缓存"]
    D --> A["分析、评分和回归"]
    D --> W["本机 HTTP 服务<br/>增量索引"]
    P --> W
    A --> W
    W --> U["浏览器<br/>画框 · 轨迹 · 时间轴"]
    U -->|授权的场景或停止请求| X
```

- [主机工具](../model_lab/)处理训练、转换和模型对照。板端 CMake 只链接现有系统库及 `Rockchip::RKNN/RGA/MPP`。主机候选权重须通过[模型验证](models.md)再登记。
- [场景解析器](../edgevision/scenarios.py)将模型、输入和参数解析成参数数组。[执行器](../edgevision/experiments.py)负责目录锁、超时、取消、分段恢复与退出后分析。CLI 和 Web 复用同一路径。
- [工作台](../edgevision/workbench.py)按需读取已发布的结果。浏览器通过 HTTP 请求页、单张 JPEG、目标观测和设备样本。无需窗口服务器即可运行原生推理和 HTTP 服务。网页断开不会持有摄像头、NPU Context 或 DMA-BUF。

## 标识符和时钟

| 字段 | 定义与用途 |
|---|---|
| `sequence / source_sequence` | 驱动序号或清单序号。按路检查缺号、重复和乱序。文件视频的 `frame_index` 从 0 起 |
| `frame_id` | 单路运行中的帧编号。回放源按有效包计数，显示时需区分源序号、帧号和时间轴位置 |
| `pair_id` | 配对器授予的一一对应编号。配对后推理仍可能独立丢帧，因此同一对可能缺一侧检测 |
| `dispatch_order` | 路内成功派发的检测任务顺序。只给实际派发的任务编号，跟踪线程不会等待一个已被替换的任务 |
| `det_id` | 该帧检测数组中的位置。跨线程追溯行人裁剪时要保留原始索引 |
| `local_id / global_id` | L 是单相机 ByteTrack 轨迹，G 是本次运行中的行人特征关联。单独的 L 数值在两路中可重复。重连后另建实验段 |
| `timestamp_ms` | 相机单调时钟或主机出队时间，回放为映射至本机的媒体时间。保留原始时间戳，检查 `timestamp_clock` |
| `arrival_ms` | 本机实际收到数据的时刻。不限速回放可能提前取得具有未来媒体时间的帧，此时延迟从到达开始算 |

`CLOCK_MONOTONIC` 用于差值。实验目录的 UTC 时间用于找记录。两个源的媒体时间戳相同，只能说明回放时间线一致。两台摄像头的曝光同步需要独立的测量依据。

## 1 · 采集、配对和解码

1. [CameraSource](../yolo_run/camera/common/live_media.cpp) 协商 800 × 600 MJPEG，分配固定压缩包池，在 V4L2 排入 4 个 DMA-BUF。`poll → DQBUF` 后检查槽号、有效长度、JPEG 结构、序号和时间戳。有效包移交前先用空闲缓冲换入同一驱动槽并 `QBUF`。下游仍在使用旧的分配。没有备用槽时按采集策略丢包并计数。
2. [FramePairer](../yolo_run/camera/dual/frame_pairer.h) 每路最多保留两个未配对压缩包。比较目标时间前后的候选，容差内选最近者，等距选早帧。容差默认 20 ms，单侧等待约 50 ms。一帧只参与一次配对。队列溢出、超时、被更近候选取代、超容差、对端 EOF 和取消分别统计。
3. 每路 [MPP MJPEG 解码器](../yolo_run/camera/common/live_media.cpp) 取未占用的 Surface，在输入包元数据中绑定输出帧。`decode_put_packet` 只提交任务。`decode_get_frame` 返回后核对原包、输出帧、MPP 缓冲、PTS、错误标志、格式、宽高和 stride。只有这一步完成后才把 NV12 帧交给各消费者。
4. 同一个解码线程内的错误路径保留输入和输出租约。返回标识不匹配或无法确认完成时先重置 MPP，重置成功后报错退出。无法确认设备停止时保留进程级故障保护。退出不能用重试次数来推定 DMA 已结束。

```mermaid
flowchart TD
    Q["V4L2 队列槽 i"] --> A["压缩包分配 A<br/>FD · mmap · MPP 导入"]
    Q -.->|DQBUF 后换入空闲 B| B["分配 B 排回驱动"]
    A -->|租约| M["MPP 读压缩数据"]
    A -->|可选租约| W["Web 线程 CPU READ<br/>复制有效 JPEG 后立即归还"]
    M --> S["NV12 Surface<br/>帧包装 · MPP 导入 · DMA-BUF"]
    S -->|owner| R["RGA 同步读"]
    S -->|owner| C["预览或行人裁剪"]
    R --> D["Worker 的 RGB DMA-BUF"]
    D -->|allocation| I["RKNN 的长期 FD 导入"]
    D -->|frame lease| T["本次 RKNN 任务"]
    T --> F["取输出、后处理、释放输出"]
    W -.-> J["磁盘 JPEG 环和提交标记"]
```

两个 USB 入口使用同一套[序号扩展规则](../yolo_run/camera/common/v4l2_sequence.h)。计算 32 位无符号差，差值在 1 至 2³¹−1 时才更新扩展序号。允许 `UINT32_MAX → 0` 回绕。重复、后跳、未来或倒退的单调时间戳各有丢弃计数，驱动序号缺口只在下一次有效推进时累加。重连后重新建段，不能把新设备的序号接在旧轨迹上。

本机 MPP 的 DMA 输入在 `decode_put_packet` 中可能等待输入任务归还。`MPP_SET_OUTPUT_TIMEOUT` 限制取帧阶段，无法覆盖同步提交内部的等待。由[实验进程](../edgevision/experiments.py)另行限定整体时长。无法确认硬件已经停止时，不把仍可能被写入的内存交还帧池。

单路不限速回放如果先用尽 NV12 输出面，会保留当前压缩包，在条件变量上限时等待。推理与输出分别在 RGA 同步读完后释放 Surface，最后一个读者完成后槽才可复用。等待上限沿用 `inference_timeout_ms`，到期计解码池丢帧，退出信号唤醒等待者。实摄和按源节拍回放继续按既有实时策略丢帧。H.264 送编前的三个固定槽也通过相同的槽租约管理，结束 Trace 租约后才允许再次申请。

[H.264 编码器](../yolo_run/camera/single/stream_output.cpp)的同步 `encode_put_frame` 可能在任务入队后等待输入归还时超时。若仍能从帧取回原 `KEY_OUTPUT_PACKET`，说明尚未移交。否则保留输入租约，禁止重试覆盖。在本板 SDK 上先复位，再限时等待归还到输入端口的帧，只有已交付给调用方的包装由调用方回收。未领取的输出包由编码线程退出时清理。正常路径收齐 EOI 后释放输入槽。无法确认复位或销毁时，保留整套对象直到本进程退出，停止推流并报告错误，禁止在该进程重新创建编码器，防止 DMA 覆盖其他帧或反复积累注册。详见[编码超时用例](../test/cpp/encoder_timeout_test.cpp)。

[ReusableSlot](../yolo_run/image/reusable_slot.h) 预先构造槽内对象。取得槽时原子地标记占用，读者复制同一租约。最后一个副本释放时用 release 存储归还，下一次成功 acquire 后才覆盖。槽所在的池可以先析构，外部租约继续持有实际分配。每次取得槽创建一个小的共享控制块，图像、FD、映射与 MPP 注册直接复用。Trace 开启时另有寿命事件，见 [Trace 写入](../yolo_run/metrics/trace.cpp)。

`Nv12FrameView.owner` 保护这一帧的内容，`dma` 保护底层分配。只保留 `dma` 不能阻止下一帧覆盖。以 NV12 为例，UV 起点由 `width_stride × height_stride` 给出，所需字节数为该乘积的 1.5 倍。实际画面是 800 × 600，不能默认用可见高度计算偏移。CPU 访问映射地址时，[CpuAccess](../yolo_run/image/dma_buffer.h) 成对执行 START / END。设备完成依赖 MPP 返回、RGA 同步调用和 RKNN 输出获取或等待。

## 2 · 预处理与 YOLO26

[预处理](../yolo_run/image/image_processing.cpp) 使用模型尺寸、颜色空间和对齐约束。设源图宽高为 `W,H`，输入为 `w,h`。等比缩放比例取 `min(w/W, h/H)`，有效宽高按代码取整后居中，记录实际比例和偏移。800 × 600 到 640 × 640 得到 640 × 480，有效区上、下各留 80 行，像素值为 114。去补边后的框端点分别用 `(x-left)/scale_x` 和 `(y-top)/scale_y` 还原，再按原图边界裁剪。

- 双路走 NV12 → RGB，单路防抖先确定当前 ROI。YUYV 路径跳过 MPP，使用单独的转换约定。图片和普通文件视频使用 OpenCV 解码为 BGR，再上传到对齐的 DMA 暂存。多路文件可选 [MPP AVC1](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)，通过外部 NV12 池共享解码输出。带旋转的输入会经过一次同步的 RGA 方向纠正，压缩包内部仍有复制。预览、LK、JPEG 复制与行人裁剪仍有 CPU 访问。
- [YOLO 引擎](../yolo_run/model/yolo_engine.cpp) 查询 RKNN 的输入、输出、布局、类型、量化和容量。持久 FD 注册与[本帧租约](../yolo_run/image/frame_lease.h)分离。任务完成前 Worker 不得覆盖自己的输入。输出通过作用域守卫归还。
- [后处理](../yolo_run/model/yolo_postprocess.cpp) 按接口处理。COCO split 在 640 × 640 下为 `[1,4,8400]` 与 `[1,80,8400]`，执行两级 Top-K。单输出 E2E 使用独立校验和解析。不要把另一代 YOLO 的 NMS、坐标或量化约定移植到未验证模型。
- 提交前布局不合法会返回可定位错误。已提交的 RGA 同步操作若无法确认完成，或 RKNN 在清理阶段仍无法确认任务结束，进程可能故障即停，避免驱动仍占用时复用内存。此类记录可能缺少摘要，无法作为已完成的性能实验。

## 3 · 三核调度与轨迹

```mermaid
sequenceDiagram
    participant D as 解码线程 A
    participant S as 双路调度器
    participant N0 as NPU 0
    participant N2 as NPU 2
    participant T as 跟踪线程 A
    participant C as 裁剪线程 A
    participant G as 批次结算
    D->>S: 提交 A 帧 i
    S->>N0: A 第 k 次派发
    D->>S: 提交 A 帧 i+1
    S->>N2: A 第 k+1 次派发
    N2-->>S: k+1 完成，等待前项
    N0-->>S: k 完成
    S->>T: 先 k 再 k+1
    T-->>G: 更新本路时间与 L
    T->>C: 原图租约、检测索引与批次标记
    C->>S: 128 × 256 RGB
    S->>N2: OSNet 任务
    N2-->>G: 已归一化的特征与完成时间
    G->>G: 两路时间推进且无在途裁剪，或超时
```

图示为可能的乱序完成。实际运行由 [DualScheduler](../yolo_run/npu/dual_scheduler.h) 仲裁。共享模式在三个单核 Worker 上各放一个 YOLO Context，Core 2 在同一个线程里串行切换到独立 OSNet Context。独占模式为每路分配一个 YOLO 核，启用 ReID 时 Core 2 处理 OSNet。每路 1 个待检测槽和最多 2 个已派发未校正的任务。轮询时优先避免一路长期得不到服务。共享 Core 2 若有待检任务已等待至少 33 ms，优先处理检测。两路 OSNet 的派发间隔默认 100 ms，`osnet_interval_ms` 可在 20–500 ms 内调整。源时钟的 100 ms 特征分批保持不变。详细取舍见[调度说明](../yolo_run/deploy/DUAL_NPU_SCHEDULING.md)。

每路一个 [ByteTrack](../yolo_run/tracking/byte_tracker.cpp) 实例，按源时间推进 Kalman 状态。高分框用于主要关联，低分框可恢复部分遮挡下的已有轨迹。[矩形分配](../yolo_run/tracking/assignment.h)保留真实检测索引。首轮代价为 `1 − IoU × 置信度`，门限 0.8。次轮代价为 `1 − IoU`，门限 0.5。未确认轨迹再用 0.7 门限匹配余下的高分框。不同类别或超过门限的边统一按未匹配代价 `门限 + 0.001` 参与求解，输出时舍弃。这样即使有两条略超门限的边，也不会抵消唯一可行的匹配。移除整行、整列都无候选的项后，矩形求解无需增加空白列。[回归用例](../test/cpp/assignment_test.cpp)用枚举最优部分分配复核转置、边界相等和无解的情形。渲染预测读取快照，不回写跟踪器。相机 A 的 L3 与 B 的 L3 可能是两个人。

[文件视频](../yolo_run/video/video_inference.cpp)的三条路径共用帧读取、检测和写入。关闭跟踪时只写检测。逐帧 ByteTrack 模式每帧只用本帧检测进行一次校正，无灰度图和光流。默认启用 LK 时先从相邻两帧光流估计运动，再用到达的检测校正。因此即使都设置逐帧检测，轨迹也可能不同。稀疏异步模式只允许一个待完成推理，结果由运动历史补偿到当前帧。历史丢失时丢弃该结果并请求重新检测。

## 4 · 从 L 到 G

[双路主循环](../yolo_run/camera/dual/dual_live.cpp)只从已匹配的行人检测中取候选。类别为 COCO person，分数至少 0.30，保留可见比例至少 0.50，宽高至少 16 × 32。每路每个检测帧最多选 4 个候选。相同 L 有采样间隔和重复排队保护。

[裁剪与关联](../yolo_run/tracking/person_reid.cpp)使用该次检测的原图，准备 128 × 256 RGB。每路有 10 个预分配裁剪槽，覆盖最多 8 个待推理、1 个写入与 1 个在途。`osnet_queue_depth` 单独限制队列中待推理的个数，默认 8，最小 1。超龄图在去重、入队和派发前回收。OSNet 返回 512 维向量，做有限性校验和 L2 归一化。每条局部轨迹保留最近 3 个且年龄不超过 3 秒的样本，合并后再次归一化。两条特征的余弦相似度为单位向量点积，匹配代价为 `1 − similarity`。低于 0.65 的边禁用，Hungarian 分配保留不匹配选项。

| 事件 | 含义 |
|---|---|
| `retained` | 延续同一 L 已有的 G |
| `gallery` | 和另一相机近期已绑定的轨迹匹配，同时避免占用本路仍活跃的 G |
| `peer` | 两路本批待分配轨迹互配 |
| `new` | 没有合格关联，创建新的运行内 G |

跨镜历史匹配按候选观测的源时间检查另一相机最后可见时刻和每条外观样本，最多相隔 3 秒，超时样本剔除后重新归一化。检测到人但无法有效裁剪，只能刷新可见时刻。同路仍有持有者时，最后可见距候选不超过 1 秒就不能让出该 G。例如 1.010 秒提交特征、1.600 秒只更新检测、4.510 秒在另一相机出现，虽然目标离场不足 3 秒，外观已过期。若 1.600 秒也提取了可用特征，才可继续比较相似度。

先按源时间放入 100 ms 批次。两路跟踪都已越过批末，且该批所有待裁帧、排队裁剪和在途 OSNet 的标记都已释放，才可提前结算。每帧即使没有候选也推进本路水位。另一条路径为批末加 500 ms 到期。正常 EOF 排空后结算剩余批次。上限 32 批，已关闭批次不再接受迟到特征。这个机制允许空闲时减少固定等待，仍需实测关联延迟及误匹配。

日志线程可能先写 `association` 再写 `detection`。[回放索引](../edgevision/replay.py)按 `camera_id + frame_id + det_id` 连接，复核源序号、时间、L、类别、框和分数。没有证据的观测保留局部身份。显示交接候选还要求跨路观测时间没有在 500 ms 内交叠，丢失与重现根据观测间隔推导。遮挡、漏检与真正离场需要结合原图和真值判断。

## 5 · 输出、观察和停止

双路本机预览只显示相同 `pair_id`，必要时舍弃落后帧。单路 [camera_live](../yolo_run/camera/single/live_pipeline.cpp) 让解码后的检测和画面输出并行，防抖 ROI 固定在当前帧，画面线程可以使用较早的轨迹快照。输出延迟可能小于检测延迟。单路 H.264 分支见[部署说明](native.md)。[文件多路](../yolo_run/video/MULTI_VIDEO.md)使用各自的解码时钟、轮询派发和单路独立轨迹。

- `web_fps=0` 时关闭 JPEG 发布。开启时 [WebFrameRing](../yolo_run/camera/common/web_frames.cpp) 的写线程复制有效压缩数据，归还租约后才写磁盘。成对文件先发布，最后原子替换 `latest.json`。最近最多 120 帧或帧对，JPEG 总量最多 128 MiB。过载可替换等待中的图片。单路在解码队列之前独立抽样，`published` 只统计落盘的原始 JPEG，`queue_cancelled` 记录退出取消的待写包。`latest.json` 中 `frame_ids` 与 `source_sequences` 分别来自应用帧号和源序号，缺少跟踪行的发布帧不补造结果。
- 双路事件、配对与采样共用容量 256 的日志队列。日志丢失会使实验不能通过。Trace 由单路 C++ 的线程缓冲区产生，[Trace 解析器](../edgevision/traces.py)重建事件、租约、阶段和终止原因。Web 请求没有权限进入原生队列。
- 正常 EOF 逐级 `finish`，等待已经提交的帧出队。取消使用 `close/cancel` 释放等待项并唤醒消费者。Worker 和裁剪线程结束后再销毁各自设备资源。只有明确的采集故障会进入有限次数重连，每段拥有自己的编号、摘要和时间线。
- 采集、检测、预测、画面输出、Web 发布和浏览器渲染是不同的计数。窗口、时钟和分位数规则见[实验与回归](experiments.md)。
