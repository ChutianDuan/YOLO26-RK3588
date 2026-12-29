# DMA-BUF 从分配到归还

[技术文档](README.md) · [相机线程与逐帧排查](camera.md) · [文件视频](video.md) · [板端链路实测](../README.md#零拷贝路径)

核对一个槽能否重写，先问谁仍能读这帧，再查读写设备的完成信号。**分配仍在、设备已注册、当前帧仍被占用，是三个独立状态。** 下面按相机路径列出持有者和交接点。

## 一帧使用多块独立内存

```mermaid
flowchart TD
    V["V4L2 驱动槽 i"] -->|"写入已排队的 FD"| P["MJPEG 压缩包"]
    P -->|"MPP 解码"| S["NV12 解码面"]
    P -.->|可选 CPU READ| W["Web JPEG 副本"]
    S -->|"RGA 读 ROI"| X["Worker 专用 RGB"]
    X -->|"绑定目标 FD"| Y["RKNN 检测与后处理"]
    S -->|"单路防抖"| G["缩小的 NV12，CPU 读 Y"]
    S -->|"RGA 转换"| B["Renderer 的 BGR"]
    B -->|"单路画框后 RGA 转换"| E["编码用 NV12"]
    E -->|"MPP 编码"| H["H.264 压缩输出"]
    B -->|"双路同帧行人裁剪"| C["独立 CPU RGB 小图"]
    C -->|"CPU 指针提交"| O["OSNet"]
```

箭头表示访问或变换，不代表所有节点共用同一个 FD。压缩包要由解码器读取，解码面可能同时被检测、显示或裁剪读取，模型输入又有独立的格式、补边和步长。独立目标允许各分支在同步读取后尽早交还源图。图中的预览和裁剪各有自己的 Renderer。YUYV 采集跳过 MPP，RGA 直接从 YUYV 读到独立 RGB。

| 要核实的状态 | 持有者和检查点 |
|---|---|
| 底层分配与映射 | [DmaBuffer](../yolo_run/image/dma_buffer.cpp) 打开 DMA Heap，`DMA_HEAP_IOCTL_ALLOC` 返回独立 DMA-BUF FD，随后关闭堆 FD。建立共享 `mmap` 和 RGA 导入句柄。映射地址、FD、设备句柄属于不同命名空间 |
| 设备注册 | [MppDmaBuffer](../yolo_run/image/mpp_dma_buffer.cpp) 用 `EXT_DMA` 导入 FD 和容量，保留分配引用。[ImportedInput](../yolo_run/model/yolo_engine.cpp) 缓存属于某个 RKNN Context 的输入注册。注册可跨帧复用 |
| 当前内容 | [Nv12FrameView](../yolo_run/image/image_processing.h) 的 `owner` 保留本次解码面占用。[TensorInput](../yolo_run/model/inference_types.h) 的 `owner` 保留本次 RGB 占用。只复制 `dma` 或 `dma.allocation` 仍可能在原地址读到下一帧 |
| CPU 缓存可见性 | [CpuAccess](../yolo_run/image/dma_buffer.h) 按读、写、读写模式成对调用 `DMA_BUF_IOCTL_SYNC` 的 START / END。正常路径显式 `finish()` 传播错误。底层同步重试 EINTR 和 EAGAIN，`DmaBuffer::sync` 失败后标记 `healthy=false` |
| 设备是否完成 | V4L2 看成功出队，MPP 解码看输出和绑定身份，RGA 看同步返回，RKNN 看输出获取或异常清理时的等待，MPP 编码看完整访问单元。应用未显式跨设备交换 fence FD。队列锁、引用计数和缓存同步各自都不能代替这些完成条件 |

## 池容量与像素布局

表中均按**每路**计。实摄总数已经包含驱动正在排队的 4 个 MJPEG 包。双路比单路每路多 2 个待配包，开启 Web 后每路再加 2 个，分别容纳等待写入和复制中的包。来源见 [CameraSource 和 ReplaySource](../yolo_run/camera/common/live_media.cpp)、[单路开关](../yolo_run/camera/single/live_cli.cpp)、[双路初始化](../yolo_run/camera/dual/dual_live.cpp)、[WebFrameRing](../yolo_run/camera/common/web_frames.h)。

| MJPEG 模式 | 实摄包槽 | 回放包槽 | NV12 解码面 |
|---|---:|---:|---:|
| 单路，Web 关 | 8 | 4 | 默认 8，可调 3–12 |
| 单路，Web 开 | 10 | 6 | 默认 8，可调 3–12 |
| 双路，Web 关 | 10 | 6 | 12 |
| 双路，Web 开 | 12 | 8 | 12 |

以事件首行每路的 `packet_pool_buffers` 核对实际数量。实摄先通过 `S_FMT / G_FMT` 和 `S_PARM / G_PARM` 核对格式和实际帧率，`REQBUFS` 使用 `V4L2_MEMORY_DMABUF`，MJPEG 要求正好返回 4 个槽。压缩槽申请容量为协商的 `sizeimage` 或清单的 `max_packet_bytes` 加 256 B，后者缺省按 960,000 B 再加尾部。实摄包长度为 `bytesused`，回放包长度为文件字节数，尾部清零区不计入有效码流。

| 图像或张量 | 数量和占用 | 布局约束与归还时机 |
|---|---|---|
| YUYV | [同步相机](../yolo_run/camera/single/v4l2_camera.cpp) 请求 4 槽，接受 2–4 槽，按实际 `sizeimage` 分配 | 单平面逐行 800 × 600，BT.601 有限范围。RGA 像素步长为偶数字节步长 `bytesperline / 2`。RGA 读完后归还，运行中才重新排队 |
| MJPEG 解码面 | 每个 Surface 预留 `800 × 608 × 4 = 1,945,600 B` | 实际格式为 800 × 600 NV12，按 JPEG BT.601 全范围处理。UV 偏移为水平步长乘垂直步长，容量至少为该乘积的 3/2。每帧核对两项实际步长、偶数对齐与容量 |
| 防抖灰度 | 单路按需 2 槽，每槽 320 × 240 NV12，115,200 B | [FrameStabilizer](../yolo_run/video/frame_stabilizer.cpp) 交替复用。CPU 借用 Y 平面，旧参考帧的 READ 区间覆盖下一次 LK 比对，停止时结束最后的访问 |
| YOLO 输入 | 每个 YOLO Worker 一块 RGB 目标，首次使用时创建 | UINT8 NHWC，每行 `3 × w_stride` B。容量取 RGB 步长布局、模型原生 `size_with_stride` 和 `size` 的最大值。最后一个 `TensorInput.owner` 释放后才可重写 |
| YOLO 输出 | 每个 Context 独占预分配数组。符合[量化条件](../handbook/models.md#split-scores)的 split 分数保留 INT8，其余统一取 FP32 | `is_prealloc=1`。后处理完成并调用 `rknn_outputs_release` 后才能复用，跟踪只接收独立的检测结果 |
| 显示或裁剪 BGR | 每个 [Renderer](../yolo_run/camera/common/live_media.h) 按需 2 槽，每槽 800 × 600 × 3 B | `cv::Mat` 借用映射。CPU 在 RW 区间内读写，调用 `finish()` 后终止访问。推流还需等同步 RGA 读完此图，双路预览另复制到拼接画布 |
| 行人 RGB | ReID 开启时每路固定 10 个 CPU 槽，每张 128 × 256 × 3 B | 最多 8 张等待，另有写入和执行各 1 张。调小 `osnet_queue_depth` 不缩减池。任务和 [OSNet](../yolo_run/model/osnet_engine.cpp) 的 `active_crop` 均归还后可重用 |
| 编码输入与输出 | 单路推流预分配 3 个 NV12 输入，另有 2 MiB 压缩输出 DMA-BUF 和预留 2 MiB 的 CPU 码流数组 | 输入可见 800 × 600，步长 800 × 608，单槽 729,600 B，BT.601 有限范围。输入槽等编码和本轮写出完成后归还，CPU 数组在下次编码时复用 |

以上是应用请求容量，未计系统页对齐、Runtime 内部分配和其他进程。估算时先按各池实际槽数相乘，避免把同一分配的映射、注册和租约重复相加。RSS 与 DMA-BUF 映射可能重叠。

## 交接过程

### 驱动槽和压缩包怎样分开归还

```mermaid
sequenceDiagram
    participant V as V4L2
    participant C as 采集线程
    participant D as 解码线程
    participant W as 可选 Web 线程
    V->>C: DQBUF 得到槽 i 中的包 A
    C->>C: CPU RW 校验并清尾，申请空闲包 B
    alt 包 A 合法且取得 B
        C->>V: 槽 i 改挂 B 后 QBUF
        opt 双路
            C->>C: 配对器选中包 A
        end
        opt 选中发布
            C-->>W: 共享 A 的读租约
        end
        C->>D: 移交 A 的租约
        par Web 选中且未被替换
            W->>W: READ 复制有效字节，归还 A 后写盘
        and 解码项未被替换
            D->>D: MPP 返回并核验后归还 A
        end
    else 可继续采集的拒收或池满
        C->>V: 原槽重排 A，计入相应丢帧
    end
```

图中展示的是包 A 成功交付时的占用关系，Web 与解码两路读取可以交错。双路包先留在配对器中，采集线程不会阻塞等待另一台设备。由持配对锁的采集线程或主线程移交配对成功的包。配对失败、队列替换和取消都会归还相应租约。

实摄 `poll` 的是视频节点。成功 `DQBUF` 后先核对索引、序号、标志和长度，再检查基线 JPEG 的 SOF0 位深、800 × 600 尺寸、采样、扫描头和结束标记。合法包在同一 RW 访问区间清零尾部。检查通过只说明可送入固定布局解码器，熵编码仍由 MPP 处理。无备用包时实摄归还原包并计数，回放取不到包则直接报告池耗尽。

[YUYV](../yolo_run/deploy/YUYV_CAPTURE.md) 的策略不同。出队帧引用 `State::Lease`，连同采集状态一起保活。上一次出队帧未还时拒绝再次 `next()`。[camera_run](../yolo_run/camera/single/main.cpp) 在同步 RGA 转换后、执行 RKNN 前释放源帧。此后即便仍在使用 RGB 做推理或截图，驱动也可重写该 YUYV 槽。单个应用循环仍按帧顺序执行。

### MPP 解码后谁仍可读 NV12

[MjpegDecoder](../yolo_run/camera/common/live_media.cpp) 选中 Surface 后为本包建立 `MppPacket`，设置有效字节数和源序号 PTS，用 `KEY_OUTPUT_FRAME` 绑定预建的输出帧。提交后继续持有输入和输出。取回时核对帧对象、MppBuffer、`KEY_INPUT_PACKET` 和 PTS，再检查错误、丢弃、格式变更、尺寸、NV12 及步长。成功后 `DecodedFrame` 复制本包的 `Stamp` 并持有 Surface 租约。临时包包装可释放，压缩包的另一读者此时仍可能在工作。

- **单路**向检测和画面队列各交一份只读描述。Worker 在 RGA 生成 RGB 后归还自己的源帧，主线程在 RGA 生成 BGR 后归还另一份。两个分支都释放后，解码器可在 NPU 仍处理该帧时写入下一帧。
- **双路**关闭 ReID 时 [Worker](../yolo_run/npu/dual_npu.cpp) 在预处理后清掉 `frame.image`，保留帧标识。开启时原图沿检测任务、重排结果到达跟踪线程，符合条件的帧另由 `CropBatch` 持有。裁剪线程先把同帧 NV12 转 BGR，再用 [OpenCV 裁剪](../yolo_run/tracking/person_reid.cpp)、缩放和转 RGB。排队的是独立小图，OSNet 无需继续占用原图。预览另有独立读租约。

[ReusableSlot](../yolo_run/image/reusable_slot.h) 用于压缩包、解码面、编码输入和行人小图。写者必须以 `tryAcquire()` 成功把 `busy` 从空闲改为占用。最后一个共享租约析构时以 release 语义清空标记，下次成功取得时以 acquire 语义接手。租约控制块保活槽状态，允许池对象先析构。`available()` 只供等待谓词观察，不能授予写权限。

[OSNet](../yolo_run/model/osnet_engine.cpp) 用 `rknn_inputs_set` 提交连续的 UINT8 NHWC RGB。输出使用 `want_float=1`，取到 512 个 FP32 后将 2,048 B 复制到独立向量，归还输出，再做 L2 归一化。Runtime 已负责将 INT8 变体的输出转成浮点，重复应用量化参数会改变余弦相似度。

启用单路 Trace 时，[租约包装](../yolo_run/metrics/trace.cpp) 在释放底层租约前发出 `Release`。以池名、槽号和本次 `span` 配对。实摄压缩包在排给驱动时可能还没有帧号，应在出队时结合 `CaptureSlot` 的驱动位置与 `PacketPool` 的资源号查找。复用后槽号相同，内容已变。

### RGB 可以反复绑定的条件

1. [图像预处理](../yolo_run/image/image_processing.cpp) 从 [RKNN 查询](../yolo_run/model/yolo_engine.cpp) 得到实际宽步长和所需容量。RGB 目标沿用已验证的 `system-uncached` 堆。首次分配或有效区域变化时 CPU 在 WRITE 区间填充 114，后续相同布局只重写有效区域。这样避开 RGA2 填色的地址限制。RGA 按任务选 RGA3，检查 ROI 偶数对齐、边界和目标布局，以 `IM_SYNC` 完成缩放与颜色转换。
2. 每个预处理器独占一个可写 RGB 目标，用弱引用观察本次 [FrameLease](../yolo_run/image/frame_lease.h)。上一帧租约仍在即拒绝覆盖。默认 FD 路径首次导入或更换描述时检查 `fstat` 容量。缓存命中要同时匹配共享所有者、FD、映射地址、容量、宽高和步长，防止复用的 FD 数字误命中。
3. 更换输入时先临时保留旧分配，撤旧注册，再以 `rknn_create_mem_from_fd` 导入新描述，避免导入同一底层分配后误撤新句柄。每帧仍调用 `rknn_set_io_mem`。应用交付 UINT8 NHWC RGB，`pass_through=0`，由 Runtime 处理模型输入转换。单路 `--cpu-copy on` 对照会另开 READ 区间逐行复制可见 RGB，跳过行尾填充，再用 `rknn_inputs_set` 提交。
4. 引擎锁覆盖绑定、阻塞式 `rknn_run`、`rknn_outputs_get` 和 [YOLO26 后处理](../yolo_run/model/yolo_postprocess.cpp)。取输出成功后清除设备在途标记，`OutputLease` 保证归还输出。成功完成后清空引擎的 `active_input`，调用方的局部输入可能仍在等待结果入队。最后的帧租约消失后才可重新预处理，长期注册仍可保留。

### 编码与 Web 各自传递什么

[单路编码](../yolo_run/camera/single/stream_output.cpp) 在 BGR 画框并结束 CPU 访问后，以 RGA 同步写独立 NV12。Y、UV 初值分别为 16、128。主线程只移交持有租约的 `StreamFrame`，不能把借用的 BGR Mat 留给异步消费者。编码等待槽只保留最新项，池无空槽时跳过本次提交。

编码 PTS 取 `round((源时间毫秒 − 首个编码帧源时间毫秒) × 90)`，须严格递增。编码器按固定输入 FD 缓存 MPP 导入，使用 `KEY_OUTPUT_PACKET` 提供压缩目标。MPP 的输入、输出超时取配置值，另从提交成功后开始检查 10 秒分片总期限。逐包核对 PTS 和累计长度，CPU 只在 READ 区间复制压缩字节。收到完整包或最后分片 EOI 后释放设备侧输入持有。Worker 的外层帧还要等当轮 MPEG-TS 写出结束。

**核验边界**　编码器提供了输出分配，但没有逐包核实 `mpp_packet_get_pos` 返回的地址是否落在该分配内。排查压缩输出异常时还应核验地址归属和可读区间，不能从 PTS 和长度一致推断地址一致。

进程内用 libavformat 封装 MPEG-TS。UDP 每块最多 1316 B，非阻塞发到本机，短发或失败计入 `stream.send_errors` 并请求下帧 IDR。转发用的 [FFmpeg 命令与 MediaMTX 服务](../yolo_run/deploy/STREAMING.md) 位于进程外。

[Web](../yolo_run/camera/common/web_frames.cpp) 另从原始压缩包抽样，先复制 JPEG、归还租约，再写临时文件。每张图关闭成功后重命名，最后原子替换 `latest.json`。中途写入失败会撤销本次已写入而未提交的图。单路用应用的 `frame_id` 作为发布键 `pair_id`，双路使用配对序号。磁盘 JPEG 不含应用画框，浏览器叠框要结合相应帧的坐标域。源统计中的 `compressed_copy_bytes` 只统计读入压缩包的复制，实摄此项为零也不能排除 Web 导出时的复制。

## 故障与释放

正常停止先使队列结束、等待消费者退出，再解除设备注册和底层映射，具体线程顺序见[相机停机路径](camera.md#停止时哪些工作仍会完成)。停止新任务不会撤销已提交的硬件操作。

启动中途出错时按已取得的资源清理。映射失败关闭 DMA-BUF FD，RGA 导入失败先解除映射。MJPEG 源只在 `STREAMON` 成功后才需要 `STREAMOFF`。解码器初始化失败会先销毁已建 Context，再释放已建的 Surface。[双路 Worker 启动](../yolo_run/npu/dual_npu.cpp)若只部分成功，先取消调度并等待已创建的线程退出，再向调用方报告失败。

| 故障位置 | 保留与释放策略 | 对应测试 |
|---|---|---|
| 实摄重新排队或停流失败 | MJPEG 重新排队失败在采集线程上报。YUYV 释放租约时保存首个错误，到 `next` 或显式 `stop` 报告。停流失败时先保持排队内存并关闭唯一视频 FD，若两者均失败则终止进程 | [重新排队与停流](../test/cpp/camera_disconnect_test.cpp) · [包池压力](../test/cpp/camera_dma_test.cpp) |
| MJPEG 取回失败、无输出、包或帧身份不一致 | 持有两侧租约先重置 MPP，重置成功后抛错。无法确认重置成功时终止进程。正常析构先重置并销毁 Context，再由 Surface 清理帧、注册和分配 | [完成返回值注入](../test/cpp/mpp_completion_test.cpp) · [回放背压](../test/python/replay_backpressure_test.py) |
| RGA 参数或执行错误 | 提交前 `imcheck` 失败可抛异常。已提交的同步调用无法确认完成时终止进程，避免栈展开后重用像素 | [布局与像素](../test/cpp/live_media_test.cpp) · [设备交接](../test/cpp/dma_chain_test.cpp) |
| RKNN 绑定或执行失败 | 引擎拒绝下一次推理，保留输入。设备尚在途时先 `rknn_wait`，再撤注册、销毁 Context、释放输入。等待或关键清理失败会终止进程 | [输入注册与等待](../test/cpp/hardware_test.cpp) · [双路 SDK 调用](../test/cpp/dual_bindings_test.cpp) |
| H.264 提交或取回超时 | 若提交失败且仍能取回原 `KEY_OUTPUT_PACKET`，应用清理未移交包装。否则保留输入，重置后仅回收确实交还到输入端口的帧。重置或销毁失败时隔离整套编码器直到进程退出，禁止进程内重建 | [编码超时与隔离](../test/cpp/encoder_timeout_test.cpp) |

最后一份分配引用释放时，`DmaBuffer` 依次撤销 RGA 导入、解除映射并关闭 DMA-BUF FD。MPP 导入对象先 `mpp_buffer_put` 再放开分配。用例中的故障注入能验证应用分支，实际拔插、驱动失去响应和端到端播放仍须分项验收。

**证据边界**　程序可以核对外部缓冲身份、SDK 调用和应用层的 CPU 复制。板端 MPP 源码 `20959ec` 中，`mpp/mpp.c` 对未提供 MppBuffer 的包有复制分支，`mpp/codec/dec/jpeg/jpegd_parser.c` 又按硬件能力选择内部复制策略。仅凭应用导入 FD 无法确认运行时 HAL 路径、驱动内存搬运、物理页布局或设备内部时间。实测方法及输入绑定对照见[板端链路](../README.md#零拷贝路径)。
