# 文件视频的检测时序与多路调度

[技术文档](README.md) · [原生参数](../yolo_run/README.md) · [多路部署与硬解约束](../yolo_run/video/MULTI_VIDEO.md) · [实验矩阵](../handbook/experiments.md#批量实验设计)

模型读了哪幅源图，跟踪器在哪一帧采用结果，输出时又显示了哪幅图？追查一个框的来源时，先确定运行的是哪套文件入口，再核对这三个编号。

| 目的 | `lab` 场景与参数 | 调度和计时 |
|---|---|---|
| 检查原始检测框、逐帧评分 | `video --set detect_fps=0 --set video_tracking=false` | 每帧同步检测，跳过跟踪和光流 |
| 单独核对 ByteTrack | `video --set detect_fps=0 --set video_flow=false` | 保留跟踪，每帧仅用当帧检测校正 |
| 研究稀疏检测和 LK 光流 | `video` 默认交通 FP16，目标 4 FPS、动态间隔、允许异步 | 文件按处理能力向前读。目标频率按**媒体时间**换算，吞吐按**处理墙钟时间**统计 |
| 测 1～4 路并发、硬解或录制 | `multi-video` 默认交通 INT8、OpenCV 软解、检测不限频 | 共用播放起点，按各自 FPS 定速，检测追不上时可以替换等待帧。输出使用 Kalman 快照预测 |

配置以 [场景适配器](../edgevision/scenarios.py) 和运行目录的实际参数为准。直接调用 [`yolo_multi`](../yolo_run/video/multi_video.h) 默认读到 EOF、录制开启、预览自动选择。通过 `lab run multi-video` 默认请求 10 秒，录制和预览均关闭。比较前用 `bash scripts/dev.sh lab plan multi-video` 核对最终命令。两种文件入口都按源帧号和标称帧率计算媒体时间，无法恢复可变帧率视频的逐帧 PTS。

## 单文件怎样使用迟到的检测

[`inferVideoFile`](../yolo_run/video/video_inference.cpp) 顺序读取 BGR 图。只要启用跟踪和光流，就会先用相邻帧 LK 更新已有轨迹，再检查有无检测结果可用于校正。即使配置 `detect_fps=0`，这一步也会执行。逐帧评测需要按上表明确是否保留 LK 和跟踪。

### 从提交到校正

1. [检测策略](../yolo_run/video/video_inference_detail.cpp)把正的目标频率换算成初始步长，取 `ceil(源 FPS / 目标 FPS)` 并限制在 1～100,000。目标为 0 时步长为 1。动态模式按有效点比例、成功跟踪比例、往返误差、目标位移和面积变化等调整间隔。质量严重下降时可提前请求检测。成功提交才更新上次提交帧号。
2. 首帧同步建立轨迹。只有启用 LK、允许异步且初始步长大于 1 时才创建一个固定检测线程。`AsyncInferWorker` 复制 BGR 到自己的可复用 `cv::Mat`，主线程随后可复用解码缓冲。请求排队、执行中、结果尚未取走都占同一个名额。忙时只增加 `skipped_detections`，仍然处理和输出这幅视频帧。
3. 主线程取回源帧 `s` 的结果时已到帧 `t`。`MotionHistory` 逐项累加 `s+1…t` 的平移，统一修正这批检测框，裁剪至图内，再交给 ByteTrack。历史最多保留 64 项。若帧间隔超过 64、历史缺项或位移无效，则丢弃整批校正，增加 `discarded_results` 并请求刷新。补偿只估计共同平移，无法分别还原多个目标的转向或遮挡。
4. 文件结束时等待最后一份待取结果，只允许更新尚未写出的末帧。已写出的 JSONL 保持原样。工作线程把异常交回主线程，析构时等待回调结束，再释放共用的预处理器和引擎。

**从一条实际记录读懂帧号**　[实验矩阵 CSV](../handbook/results/matrices.csv) 中 `tracking` 的 `20261228-075251-video-7f1ece6714` 使用交通 FP16、原尺寸 LK 和动态异步检测。该次本机 `output/events.jsonl` 的 SHA-256 与 CSV 的 `prediction_sha256.events` 一致。源帧 6 的行是 `tracks_source=lk`，到 `frame_index=13` 才写出 `tracks_source=async_corrected`、`corrected_from_frame_index=6`。这一行的框已经补偿到帧 13。公开 CSV 保留摘要与哈希，逐帧回查需要对应本地日志。

该次处理 1,210 帧，首帧同步加 169 次异步校正，共 170 次推理。另有 11 次尝试提交时线程忙，`discarded_results=0`。按处理耗时 95.529 秒计算，真实检测约 1.78 FPS，处理约 12.67 FPS。评估不同 LK 尺度还要对照[轨迹质量](../handbook/validation.md#文件跟踪与检测频率)。若补偿失败，[`inference_count`](../yolo_run/metrics/run_stats.h) 仍计入已完成推理，不能只数 `is_detection_frame=true` 的输出行。

### 光流哪些步骤可以复用

- [灰度预处理](../yolo_run/image/image_processing.cpp)和检测使用独立的 BGR 上传区。RGA 将跟踪图缩放并转为 NV12。CPU 在 READ 访问区间内借用带 stride 的 Y 平面，交替使用两个槽。金字塔可能引用原灰度图，必须先释放旧金字塔，再结束灰度读租约。画框仅修改[输出副本](../yolo_run/io/result_writer.cpp)。
- [目标 LK](../yolo_run/video/optical_flow_tracker.cpp) 在 CPU 上按框选角点，正反向跟踪并筛选位移。每框最多取 20 点，至少 4 个有效点且有效比例达到 50%，还需通过往返误差、离散度、跳变和可见面积检查。跟踪成功比例达到 80% 且有光流时，共同平移取有效点的位移中位数，否则尝试屏蔽已知目标后的背景估计。
- `lk_scale` 改变跟踪图的像素尺度，宽高分别取偶数。还原坐标要用实际 `lk_width / width` 和 `lk_height / height`。缩图会改变角点间距、窗口和误差阈值相对原图的大小。对照 [`flow_detail`](../yolo_run/metrics/file_result_stats.cpp) 时，未执行的目标光流子步骤按当帧 0 ms 记入。并发检测与 LK 的时间区间可重叠，各阶段 P99 不可相加。

## 多路文件由谁更新轨迹

同一路可以先后分配给不同 Worker。跟踪器与轨迹号归通道所有，模型 Context 与 RGB 目标归 Worker 所有。四路运行有 4 个解码线程、3 个 Worker、4 个输出线程和 1 个主线程，另计 SDK 与解码库的内部线程。

```mermaid
flowchart TD
    D["每路解码线程<br/>显示顺序与源帧号"] --> L["本路最新画面及已确认时隙"]
    D --> F["检测采样器"]
    F --> S["公平轮询<br/>每路 1 个等待项和 1 个在途任务"]
    S --> W["三个固定 Worker<br/>各自 RGA 预处理和单核 RKNN"]
    W --> T["按任务通道更新 ByteTrack<br/>发布快照与检测事件"]
    T -->|"complete 后可再次派发"| S
    T --> O["每路输出线程<br/>选择快照、预测、写 JSONL 和可选 AVI"]
    L --> O
    O --> P["主线程可选预览<br/>资源采样与停止控制"]
```

[采样器](../yolo_run/camera/common/frame_sampler.h)按每路首幅已发布画面的媒体时间分桶。设置正的 `detect_fps` 时，每个周期只选第一帧，给固定媒体时间留 1 µs 舍入容差。错过的周期不补发，末帧另有补交规则。旧策略每次从上次提交重新计时，容易在接近源帧率时少选一帧。跨版本比较先检查 `detect_rate_policy`。

[公平调度器](../yolo_run/video/fair_scheduler.h)成功派发才移动游标。若 A、B、C 依次派发，D 一直就绪，A 新到两帧只替换 A 的等待项，下一次从 D 开始查找。共 N 路时，对持续就绪且未在途的通道，最多等其他 `N−1` 次成功派发。该约束按次数计算，无法限定耗时。只有一路输入时，同时最多执行该路的一次推理。

[Worker](../yolo_run/video/multi_video.cpp) 在调度锁外执行 RGA 和[阻塞式 RKNN](../yolo_run/model/yolo_engine.cpp)。完成推理后，在通道锁内检查源帧号是否超过已校正的最大帧号，用检测源帧的媒体时间更新跟踪器。检测事件入队后再 `complete`，异常路径也要清除在途标记。每路快照和待写检测事件分别以 64 为上限。旧快照可淘汰，事件队列满会标记输出失败并计入 `event_dropped`。

输出线程选择源时间不晚于画面的最新快照，在副本上调用 [`predictDetailedAt`](../yolo_run/tracking/byte_tracker.cpp)。逐框真实匹配时间保持不变。短暂漏检时，即使这幅画面刚用了新快照，某条 `lost` 轨迹也可能因距最后匹配超过 `track_max_age_ms` 而消失。检查[事件字段](../yolo_run/metrics/multi_stats.cpp)时按以下关系追溯。

| 关注点 | 逐帧核对方法 |
|---|---|
| 来源是否串路 | 同一运行按 `channel_id` 和 `source_frame_index` 查检测，轨迹用 `track_uid`。核掩码与 Worker 对应，不能据此推断通道 |
| 是否读到未来结果 | 有快照和轨迹时，`last_detection_source_frame_index ≤ detection_source_frame_index ≤ source_frame_index ≤ output_index`。无快照时检测来源为 −1、年龄为空 |
| 检测花了多久 | `source_to_result_ms = completed_monotonic_ms − scheduled_monotonic_ms`，从计划播放时刻计到后处理结束。`queue_wait_ms` 从实际发布计到 Worker 开始处理。`infer_ms` 包含绑定、执行和取输出 |
| 画面和框的新鲜度 | 帧级 `detection_age_ms` 从快照时刻起算。轨迹级同名字段从最后真实匹配起算，`prediction_ms` 从快照起算。三者都以这幅图的媒体时间为终点 |
| 画面是否重复 | `duplicate` 比较相邻输出采用的源帧号。新检测在两次输出间完成时，重复图像仍可能采用更新的快照。预测不会回写检测侧状态 |

**曾撤回的多路 LK 方案**　2026-10-21 的 `multi_flow` 原型让输出线程保存上一幅灰度图和金字塔，另保存检测源图的灰度租约，用光流把迟到的观测补到当前画面。失配时还需协调已有光流、速度外推和检测有效期。现行多路入口复用 ByteTrack 的时间制 Kalman 预测，省去这些灰度图依赖，但在两次检测之间看不到新目标。原型的对照脚本和测试设计无法证明两种算法的精度或性能差值。单文件的目标光流和[单摄防抖](../yolo_run/deploy/STABILIZATION.md)各有独立用途。

## 解码后哪块内存可以归还

| 路径 | 交接与释放条件 |
|---|---|
| OpenCV / FFmpeg | 每路 6 个 BGR 槽。解码器独占写入，消费者持只读租约。无空槽时计 `pool_dropped`。每个 Worker 按各路最大需求预留对齐的上传区。软解仍有 CPU 上传，不能由 RGB 绑定 FD 推断整链路零拷贝 |
| [MPP AVC1](../yolo_run/video/h264_source.cpp) | FFmpeg 将访问单元转为 Annex B。遇背压时同时保留 `AVPacket` 和引用它的 `MppPacket`，直到 MPP 完整接收。H.264 有参考帧依赖，过期图像仍解码，只跳过发布。首次 `info_change` 建 24 个外部解码面，供参考、重排与读者共用。按显示顺序取帧，遇 EOS 核对实际接收和已提交数量 |
| NV12 显示方向 | 无旋转时，帧租约同时保留 `MppFrame` 和解码器。需旋转时，RGA 同步写入另外 6 个槽之一，完成后才归还原面。旋转槽全部被占用会报错。颜色范围、stride、设备号与 inode 均在交接时核对。真值与框按纠正后的显示方向对齐 |
| 检测、预览与录制 | 同步 RGA 读完源图后，Worker 可释放自己的源图引用。其他读者仍可持有图像。[RGB 帧租约](buffers.md)持续到本次推理和后处理完成。MPP 路径只有预览或录制才将整帧转 BGR 绘制。录制按 JPEG 质量 85 编码并[封装 MJPG AVI](../yolo_run/video/mjpeg_recorder.cpp) |

具体容器、色彩、方向及超时限制见[硬件文件解码约束](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)。该入口只接受本地文件。若以后引入网络源，需另建断流与重连时钟，按会话隔离在途结果、快照和轨迹，并重新核对颜色与尺寸。

## 怎样定位四路检测覆盖不足

先查每路输入是否充足，再看派发、输出和轨迹。下面两次来自同一板端 [`multi-decode` 矩阵](../handbook/results/matrices.csv)，同一份交通 MOV 四路、交通 INT8、请求 10 秒、检测不限频、关闭录制与预览。前一次窗口不完整，仅用于故障定位。表中按通道 3 与四路总计分别列出帧数。

| 运行与范围 | 抓取 | 解码迟到 | 等待替换 | 取消 | 实际检测 | 重复画面 |
|---|---:|---:|---:|---:|---:|---:|
| `20261228-091436-multi-video-aa9555a5c0`，软解每路 1 线程，通道 3 | 297 | 296 | 0 | 0 | 1 | 296 |
| 同次软解，四路合计 | 1,199 | 721 | 88 | 0 | 388 | 721 |
| `20261228-091436-multi-video-8eb7d17a13`，MPP，通道 3 | 302 | 0 | 152 | 1 | 149 | 0 |
| 同次 MPP，四路合计 | 1,208 | 0 | 607 | 4 | 597 | 0 |

- 软解运行的通道 3 只有一幅图赶上发布。按标称 FPS 换算，抓取覆盖约 9.865 秒。即使进程返回 0、运行超过 10 秒，平台仍判定 `partial`。应先排查解码供帧和 CPU 调度，无法从派发占比直接认定轮询不公平。
- MPP 运行的四路各有 302 幅不同源图输出，实际检测覆盖 `597 / 1208 = 49.42%`。多数未检测帧在等待槽被替换。下一步应分查 RGA、输入绑定、RKNN、后处理和跟踪占用。仅有替换计数无法断言 NPU 或内存带宽已饱和。

从仓库根目录可直接复核上述通道计数，无需硬件或录像。

```bash
/usr/bin/python3 -B - <<'PY'
import csv
import json

with open("handbook/results/matrices.csv", encoding="utf-8", newline="") as f:
    for run in csv.DictReader(f):
        if run["matrix"] != "multi-decode":
            continue
        print(run["run_id"], run["status"], "通道 抓取 迟到 替换 取消 检测 重复")
        counts = []
        for c in json.loads(run["channels"]):
            values = (c["valid_frames"], c["drops"]["decode_late_dropped"],
                      c["scheduler"]["replaced"], c["scheduler"]["cancelled"],
                      c["detected_frames"], c["repeated_frames"])
            print(c["id"], *values)
            counts.append(values)
        print("合计", *map(sum, zip(*counts)))
PY
```

**容量估算**　若每路要求 30 FPS 逐帧检测，四路总需求为 120 次/秒。三 Worker 并发时，每次从领取到释放名额的平均服务时间预算约 25 ms，尚未留调度与热波动余量。同一路还须满足平均服务时间加等待下一次派发的时间不超过约 33.33 ms。这里只计算需求。模型基准和 `infer_ms` 均未覆盖全部工作，`source_to_result_ms` 又包含解码发布落后和排队，不能直接代入服务时间。

### 正常结束和中途停止分别核对

以下关系适用于 [`post_start_reads_including_drops_v1` 口径](../edgevision/metrics.py) 的多路结果。先查看总摘要状态及各路错误，再核对计数。

1. 正常 EOF 或限时排空后，每路 `grabbed = decoded + decode_late_dropped + pool_dropped = output_frames + output_ticks_skipped`。首帧启动时预读，解码样本数为 `max(0, grabbed − 1)`。正常录制应覆盖所有已确认时隙，另以 [ffprobe 校验](../test/tools/recordings.py)文件帧数。
2. 自然 EOF 保留最后一个等待项，并补交此前被采样器跳过的最后一幅已发布画面。无故障、无取消、排空后可核对 `decoded = detection_rate_skipped + scheduler.replaced + inference_count`。检测事件数、`sum(core_results)` 和 `inference_count` 应一致。
3. 限时播放只需处理 `[0, T)`。截止时可取消尚未派发的请求，已经确认的画面仍排空。解码完成与检测入队之间也可能正好到达截止时间，因此不强套自然 EOF 的等式。平台用每路抓取计数除以源 FPS 检查媒体覆盖，允许一帧边界误差。检测覆盖率分母仍为 `grabbed`，包括解码后放弃发布的源帧。
4. 信号、关窗或致命故障可打断输出排空。先停止新提交并唤醒等待线程，再依次回收解码线程、Worker、输出线程。核对 `busy`、`pending`、`event_dropped` 和 `record_error`。录像落后超过 250 ms 会停该路录制并标记失败，其他通道仍可能有结果。无法确认设备完成时不能复用缓冲。

全程统计用共享播放起点至回收完成的 `elapsed_ms`。[`benchmark_multi_video.py`](../test/tools/benchmark_multi_video.py) 的稳态速率只在去掉头 3 秒和末 1 秒后的资源采样间计算计数差，阶段分位数按完成或输出时刻筛选事件。不同窗口和[原生直方图](../yolo_run/metrics/latency_histogram.h)的取整精度须分别标注。完整测量见[解码与录制验收](../handbook/validation.md#h264-解码与文件录制)。

## 定向回归

原生测试已构建时，从仓库根目录执行 CPU 用例。

```bash
ctest --test-dir yolo_run/build-rk3588 -L cpu \
  -R '^(video_detection|multi_scheduler|multi_prediction|multi_eof|multi_recorder)$' \
  --output-on-failure --no-tests=error
```

[单文件检测](../test/cpp/video_detection_test.cpp)检查纯检测、逐帧跟踪、边界框与截断文件。[公平调度](../test/cpp/multi_scheduler_test.cpp)、[预测](../test/cpp/multi_prediction_test.cpp)和[结束边界](../test/cpp/multi_eof_test.cpp)覆盖并发替换、快照不可变、取消租约与时隙上限。[异步补偿](../test/cpp/core_test.cpp)、[MPP 像素和首帧租约](../test/cpp/h264_source_test.cpp)、[四路串行参考与故障注入](../test/python/multi_video_test.py)属于硬件标签，按[实板回归](../test/README.md#实板回归)准备设备与素材后串行验证。跳过的用例单列。
