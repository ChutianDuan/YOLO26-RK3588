# 双摄实时检测、轨迹与跨镜 ReID

`camera_multi_live` 处理两路 800×600 MJPEG。两路独立运行 COCO 80 类检测与 ByteTrack，OSNet 只对行人做跨镜关联。默认 `shared` 由三个单核 Context 运行 YOLO，Core 2 上的同一线程还会串行执行独立的 OSNet Context。对照组 `dedicated` 固定 Core 0、1 各一路 YOLO，Core 2 只做 ReID。

[调度原理与历史实测](DUAL_NPU_SCHEDULING.md) · [原生入口](../camera/dual/dual_live_main.cpp) · [线程与退出流程](../camera/dual/dual_live.cpp) · [实验场景](../../configs/scenarios/catalog.json)

## 构建与预检

在仓库根目录操作。`check` 以系统工具链构建公共目标并执行 CPU 测试，使用仓库中的 [test/](../../test/README.md)。运行真实推理与回放仍需要 RK3588、MPP、RGA、RKNN 和可用的 DMA 堆。

```bash
bash scripts/dev.sh check
bin=yolo_run/build-rk3588
"$bin/camera_multi_live" --help
ctest --test-dir "$bin" -L cpu --output-on-failure -R 'dual_|web_frames|osnet_layout|prepared_bench'
```

[原生测试](../../test/CMakeLists.txt)覆盖时间容差、配对等待与丢帧、乱序完成、裁剪限频、目标交汇与遮挡、重现、误匹配门槛、一对一约束、异常输入和成对发布失败回滚。这些确定性算法用例不能评估真实跨镜准确率。`bash scripts/dev.sh test` 执行同一套 CPU 回归。

默认模型为 YOLO26s COCO640 INT8 和 OSNet x0.25 FP16。双路程序可用 `--config` 指定匹配的 COCO640 split 配置，统一实验入口会显式传入校验过的配置和权重。`--model` 限同尺寸、同标签顺序的 COCO640 split 模型，输出为 `[1,4,8400]` 和 `[1,80,8400]`。`--osnet-model` 可指定兼容的 OSNet RKNN。按[检测模型说明](../../yolo_model_rknn/yolo26s_coco/README.md)和 [OSNet 接口与校验](../../yolo_model_rknn/osnet_x0_25/README.md)核对实际文件。`--reid off` 不加载 OSNet，仍运行 ByteTrack。两种模式都使用原图，不启用单路 LK 防抖。

## 两台 USB 摄像头

用 `v4l2-ctl --list-devices` 区分采集和元数据节点。选用两台支持逐行 800×600、30 FPS、BT.601 full-range MJPEG 和 V4L2 DMA-BUF 导入的相机。按实际路径替换下面的 `cam0`、`cam1`，传参顺序决定 `camera_id`。运行后从 `events.jsonl` 的 `sources` 核对协商帧率和格式。

```bash
cam0=/dev/v4l/by-path/第一台摄像头的采集节点
cam1=/dev/v4l/by-path/第二台摄像头的采集节点
v4l2-ctl -d "$cam0" --list-formats-ext
v4l2-ctl -d "$cam1" --list-formats-ext
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_multi_live \
  --device "$cam0" --device "$cam1" --output-dir "$out/live" \
  --schedule shared --reid on --preview off --web-fps 8 \
  --sync-tolerance-ms 20 --warmup-seconds 10 --benchmark-seconds 60
```

`--output-dir` 必须是尚未创建的新目录，父目录已存在且可写。`--preview on` 需本机图形会话，只在同一对的两张画面都到齐时并排刷新。`L` 为本路跟踪 ID，`G` 为跨路全局 ID。可按 `q`、Esc 或 Ctrl+C 停止。没有图形会话时保持默认的 `--preview off`，浏览器只需读取输出文件。

## 离线回放与模型基准

可用 `bash scripts/dev.sh media import /path/to/clip.mp4 --frames 300` 导入自有录像，替换下方路径为 `media/<id>/manifest.jsonl`。两段录像需使用同一时间基准，手动对齐时给较晚开始的片段指定 `--offset-ms`。也可用以下板端已有的受控交接夹具。两段夹具只用于检查事件链。

```bash
clips=test/fixtures/handoff
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_multi_live \
  --replay "$clips/a/manifest.jsonl" --replay "$clips/b/manifest.jsonl" \
  --output-dir "$out/replay" --web-fps 12 --benchmark-seconds 0
cat "$out/replay/summary.json"
```

清单首行为 `type=mjpeg_fixture`、`width=800`、`height=600`，可给出 `max_packet_bytes`。其余每行含文件基础名 `file`、非负整数 `sequence` 及非负毫秒数 `timestamp_ms`。每路序号和时间都必须严格递增，图片为同目录可读的 800×600 基线 JPEG。回放前核验 JPEG 头、尺寸和结束标记，熵编码内容由 MPP 解码验证。两份清单中最早的时间平移到统一的本机单调时钟原点，按原间隔供帧并保留跨路偏移。同一份清单输入两次可测供帧与检测吞吐，不能据此评定双 USB 同步或 ReID 准确率。

预处理完成后的三核模型基准可选任意可读取的实图，以下使用板端已有交通夹具。此命令默认 COCO640 INT8。通过 `--config` 和 `--model` 还可以测交通 800×608 或同族 COCO640 双输出模型。程序先准备每核独占的 RGB 输入与 Context，预热 2 秒，再按完成时刻统计 `(0,600]` 秒的指定窗口。`total_fps` 覆盖输入绑定、RKNN、取输出及 CPU 后处理。`cores[].run_ms` 只统计 `rknn_run` 调用，不含采集、解码、预处理和跟踪。报告必须使用新路径。

```bash
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/dual_inference_bench \
  test/fixtures/traffic/0.jpg 15 "$out/prepared.json"
```

## 一对画面的生命周期

```mermaid
sequenceDiagram
    participant A as 两路采集线程
    participant P as 时间戳配对
    participant W as Web 写线程
    participant D as 两路 MPP 解码
    participant N as NPU 工作线程
    participant T as 两路跟踪线程
    participant C as 两路裁剪线程
    participant G as 主线程与事件消费
    A->>A: DQBUF 后换入空闲 DMA 再 QBUF
    A->>P: 带源时间与租约的 MJPEG
    P->>D: 同一 pair_id 按路转交
    opt web_fps 大于零
        P-->>W: 限频后的一对压缩包
        W->>W: CPU READ 复制并归还租约，再写文件
    end
    D->>N: 交付 NV12 Surface 租约
    N->>N: 同步 RGA、绑定 RGB、RKNN、后处理
    N->>T: 每路按 dispatch_order 校正
    T-->>G: 检测框和局部 ID
    opt ReID 开启且有合格行人
        T-->>C: 原图租约与真实检测索引
        C-->>N: 独立 RGB 裁剪，归还原图
        N-->>G: Core 2 完成 OSNet
        G->>G: 按采集时间批处理并发布关联
    end
```

| 资源 | 每路上限与归还条件 |
|---|---|
| [压缩包](../camera/common/live_media.cpp) | 实摄 10 槽含 4 个 V4L2 排队槽，回放 6 槽。启用 Web 后各加 2 槽。MPP 和 Web 释放最后一个外部引用后才可轮换 |
| [配对](../camera/dual/frame_pairer.h) | 每路 2 个待配包，源时间绝对差须小于等于 `--sync-tolerance-ms`，默认 20 ms。用目标时间前后候选选近者，等距保留较早者。一帧最多用一次，无新候选时约 50 ms 后处理 |
| 解码与预览 | 压缩待解码槽和本地预览槽各 1 个。每路 12 个 NV12 Surface，核对输入包、输出帧、绑定缓冲、PTS 和 stride。UV 偏移为 `width_stride × height_stride`，所有读者释放原图租约才可重用 |
| [检测与裁剪](../npu/dual_scheduler.h) | 每路 1 个待检、至多 2 个已派发未校正。跟踪按派发顺序消费，每个检测帧最多筛出 4 个行人。每路保留 1 个待裁帧、1 至 8 个待推理裁剪、10 个 128×256 RGB 池槽 |
| Web 与日志 | 两路共用 1 个待写帧对。事件、配对索引及资源采样共用 256 项队列。满时替换最旧等待项，日志丢失会令运行失败，`event_log_dropped` 给出数量 |

实摄优先采用 V4L2 单调时钟，其他时钟退回主机出队时间。`timestamp_clock` 区分来源。负数、晚于主机出队的未来时间、重复或倒退的时间戳记入 `timestamp_dropped`，不推进配对水位。配对评估的是这些时间戳的差值。曝光同步需要硬件或经校准的外部时钟。同步 RGA 写入独占 YOLO RGB DMA-BUF，预览、Web JPEG 副本、回放读取与 OSNet 裁剪仍有 CPU 访问。

## 实时数据与回放协议

- 两路回放共用一个批次起点，对应两份清单中较早的首帧。源时刻相对起点落在 `[0,100)` ms 的候选同批处理，恰好 100 ms 的候选进入下一批。更换启动时刻不会平移录像内的批次边界。实摄仍沿用主机单调时钟原点。外观样本的 3 秒有效期按查询与样本的源时刻判断，跟踪器提前看到的后续小框不改变该判断。
- `--osnet-queue-depth` 指定每路待推理 RGB 裁剪队列容量，整数 1 至 8，默认 8。队满替换最早项。已过期的队首在去重、入队和领取任务前回收，计入 `crop_queue_expired`。特征池仍固定每路 10 槽。采样 `crop_waiting` 是当时的队列长度，`crop_capacity` 是启用中的容量，关闭 ReID 时为 0。
- `--osnet-interval-ms` 设置 Core 2 两次 OSNet 任务开始的最短间隔，默认 100 ms，整数范围为 20 到 500。两路合计受限，已有可派发的 YOLO 等待 33 ms 时仍优先。间隔不改变每个局部 ID 的 1 秒采样冷却，也不改变 100 ms 的身份关联分批。关闭 ReID 时无 OSNet 任务。
- `events.jsonl` 的首行 `meta` 给出两路来源、模型、标签、阈值、坐标系和计量窗。后台写线程逐行刷新，读取端只处理以换行结束的完整记录。`detection` 包含零目标帧。`pair_id` 标识同一帧对，推理过载时可能只产生其中一路检测。框为原图 `xyxy` 像素坐标。
- 每次检测记录源时间 `timestamp_ms`、到达 `arrival_ms`、配对 `paired_ms`、排队 `queued_ms`、派发 `dispatched_ms`、检测完成 `detected_ms` 和校正起止 `track_begin_ms/track_end_ms`。用 `core` 及路内 `dispatch_order` 核对任务分配和乱序等待。`rknn_run_ms` 是应用调用耗时。
- 用 `(camera_id, frame_id, det_id)` 将异步 `association` 关联回原检测。同一局部跟踪 ID 仅在单路单次运行内有效。`method` 为 `new` 新建、`peer` 同批互配、`gallery` 另一相机历史匹配或 `retained` 保留原绑定。仅实际比较的 `peer/gallery` 有余弦值 `similarity`。匹配门槛 0.65，批次 100 ms，跨路恢复窗口 3 秒。可见时刻与外观样本都要在窗口内，同路最后一次观测距候选不超过 1 秒的持有者受保护。两路跟踪均越过该批且在途裁剪数归零才允许提前结算，也可以等到批末 500 ms 超时，正常 EOF 排空后再结算剩余批次。`completed_ms` 为 OSNet 完成时刻，`association_age_ms` 包含等待批次结算的时间。
- `--web-fps` 为 0 至 30 的整数，默认 0 关闭。启用时 `frames/pairs.jsonl` 索引全部匹配对，含 `pair_id`、`frame_ids`、`source_sequences`、`timestamp_ms`、`paired_ms`、`skew_ms`。`frame_ids`、`source_sequences` 和 `timestamp_ms` 是按相机 0、1 排列的数组。按相机 0 的源时间限频，未选中或被写队列替换的帧对仍有索引，不生成 Web 图片。写线程先归还两路 DMA 租约，再分别原子发布 `<pair_id>-0.jpg` 和 `<pair_id>-1.jpg`，最后原子更新 `frames/latest.json`。读取端以已提交 ID 为准，检查成对存在并按数字排序。最多保留最近 120 对、合计 128 MiB 的 JPEG。索引与日志随运行时长增长，应预留存储空间。
- `samples.jsonl` 约每秒采样一次，正常排空后再采样。`values` 含可读取的 CPU、RSS、温度、频率和 NPU 负载。`pipeline.channels` 给出各路计量窗累计帧数与各队列快照，`cores` 给出全程累计 YOLO 与 OSNet 任务数，`threads` 采自 `/proc/self/task`，仅列 `dual-` 前缀线程的状态、上次所在 CPU 和累计 CPU 时间。`pipeline.sampled_ms` 为主线程队列采样时刻，线程与资源由日志线程稍后读取，快照无法还原每次切换。

## 计量与定位问题

`summary.json` 在退出时通过重命名发布。按源时间是否进入预热后的左闭右开窗口判定 `counted`，窗口内的帧可在结束后完成排空。测量时长为 0 时运行至 EOF 或手动停止。完整定时运行的分母为指定秒数。定长回放结束时按每路源时间判断 `replay_covers_window`。每路窗口至少两帧，首帧须在首个周期内或该路已经在预热期间出现。自然耗尽时，末帧加末尾周期须覆盖计量终点。两端周期用相邻帧时间差并以标称周期封顶。后续线程排空或写盘耗时不参与该判定。对提前结束的运行，按各路首末有效时间跨度加一个平均帧间隔估算 `window_seconds`，不足两帧时无可用估算。`full_window=false` 的短样本只用于排查。

| 指标 | 计量窗含义 |
|---|---|
| `capture_fps` | 送入配对的有效源帧 `valid_source_frames` 除以本路秒数。源端损失另看 `source.driver_sequence_gaps`、`corrupt_dropped`、`timestamp_dropped`、`packet_pool_dropped` |
| `detection_fps` | 完成 YOLO 与后处理的独立源帧 `inferred` 除以本路秒数，含零目标帧。再核对 `corrected` 是否全部按序进入跟踪 |
| `detection_coverage` 与 `detection_drop_rate` | `inferred / valid_source_frames` 及其补数。无有效源帧时覆盖率沿用 0，丢帧率为 `null` |
| `prediction_fps` 与 `output_fps` | 本机预览中使用较早快照且确有预测框的帧率，以及实际提交给 OpenCV 窗口的帧率。关闭预览时两者为 0，分母不足时为 `null` |
| `web.output_fps` | 以相机 0 的源时间为准，计量窗内实际发布的帧对数除以相机 0 秒数。关闭时为 `null`，浏览器刷新率需独立测量 |
| `capture_to_detection_ms` 与 `stage_ms` | 窗口内已校正帧的采集到检测耗时，以及解码、检测排队、RGA、RKNN、后处理、跟踪的独立耗时分布。各分位数不能相加推断端到端分位数 |

`frame_sync.skew_ms` 覆盖全程匹配对，含预热。`sync_drop_reasons` 分别记录队列满、单侧超时、超出容差、被更近候选替换、对侧结束和取消。其余队列替换、OSNet、`cores` 和资源计数也包含预热。直方图按样本向上取整，P50/P95/P99 使用最近秩。同步偏差和各阶段分辨率 0.1 ms，上界分别 100 ms 与 200 ms，采集到检测分辨率 1 ms、上界 10,000 ms。超界样本计入 `overflow`，分位落入溢出桶或无样本时返回 `null`。

`thresholds_passed` 要求完整定时运行、无日志丢失、两路检测全部完成校正，且各路检测至少 29.5 FPS、覆盖率至少 99%、检测 P99 不高于 150 ms。该门槛不衡量关联质量。建议同一输入和环境先用 `--schedule dedicated --web-fps 0 --preview off --reid off`，再逐项开启 ReID、共享调度、Web 与本机预览，预热 10 秒，重复 3 次 60 秒，入选配置再跑 600 秒。短夹具须先准备足够长的时间线。分别归档硬件来源和回放来源。

## 断流与释放

定长实摄要求两路各确认一次已到达窗口终点，时间戳落在右边界及之后的包不参与检测。截止后允许 3.5 秒等待，避免在末尾断流时误报成功。超过宽限后报告采集错误，已结束采集的排空时间不计入等待。正常 EOF 逐级结束入队并排空，主动取消会关闭队列、释放等待项并唤醒工作线程，等待线程退出后再收回设备资源。实摄运行中连续三次 1 秒轮询超时、断开、出队或重新入队失败、连续 12 个坏包或连续 12 次时间戳无效会报告 `error_kind=capture_io`、`retryable_capture_error=true`。初始化、输入、日志、解码、模型等错误不按运行期断流重试。初始化失败可能只有 stderr。原生进程结束后由[实验执行器](../../edgevision/experiments.py)按 `reconnect_attempts` 有限重试，默认 0，每次重新打开原设备路径并建立独立运行段，ID 不跨段延续。

单路和双路 MJPEG 都在采集线程退出后显式停流。若 `STREAMOFF` 失败，仍持有缓冲区直到[唯一 V4L2 文件描述符关闭并终止 I/O](https://docs.kernel.org/userspace-api/media/v4l/func-close.html)。摘要中的 `shutdown_error` 保留停流错误，双路还在对应的 `channels[i].source` 内记录。仅停流失败时，`status=error`、`error_kind=capture_shutdown`、`retryable_capture_error=false`，避免重跑已采完的时段。已有运行故障仍按其原有原因决定是否重试。

压缩包提交 MPP 后，若没有返回输出或发现输出帧、缓冲、输入包、PTS 标识不匹配，先调用 `reset`。重置成功后才报错并释放输入和输出租约。若 V4L2 停流和关闭同时失败、MPP 重置失败或同步 RGA 调用无法确认完成，程序保留故障即停保护，避免在设备仍占用时重用 DMA，可能没有完整摘要。

以下可选测试仅在空闲、符合要求的实摄节点上执行。测试程序在本进程向 `QBUF`、`STREAMOFF` 注入 `ENODEV`，再检查文件描述符计数和重新采集。它还把 1、11 和 12 个连续 MJPEG 包的 `bytesused` 改成 8，验证坏包丢弃、正常包恢复和连续错误停止。驱动实际写入的内容不变。它无法覆盖物理拔插、USB 枚举变化、双路重连或长稳。

```bash
env -u LD_LIBRARY_PATH -u LD_PRELOAD YOLO_TEST_CAMERA="$cam0" \
  ctest --test-dir yolo_run/build-rk3588 -R '^camera_disconnect$' -V --output-on-failure
```
