# 四路本地视频检测

`yolo_multi` 同时播放 1～4 个本地视频，由三个固定 Worker 分别使用 RK3588 NPU Core0/1/2。
默认使用现有 YOLO26 INT8 800×608 模型；四路独立 ByteTrack/Kalman，源帧实时播放，检测能力不足时替换过期等待帧。
检测之间直接使用跟踪器自带的 Kalman 预测；四路入口不运行 LK 或其他图像光流。

阅读实现时可以先核对单图契约，再沿下图跟踪派发、缓冲复用和各路输出。四路每路 30 FPS 真实检测需要合计约 120 次/秒；现有报告的约 30 FPS 输出包含预测和重复画面，不能作为该目标已达成的证据。

```mermaid
flowchart LR
    A[文件0 / 解码线程与帧池] --> S[四个最新帧槽 / 公平轮询调度]
    B[文件1 / 解码线程与帧池] --> S
    C[文件2 / 解码线程与帧池] --> S
    D[文件3 / 解码线程与帧池] --> S
    S --> N0[Worker0 / RGA / 独立RKNN / Core0]
    S --> N1[Worker1 / RGA / 独立RKNN / Core1]
    S --> N2[Worker2 / RGA / 独立RKNN / Core2]
    N0 --> T[按通道更新独立Tracker / 有界快照和结果队列]
    N1 --> T
    N2 --> T
    T --> O[四路输出线程 / JSONL / 可选MJPG AVI]
    O --> P[主线程四宫格 / HighGUI]
```

## 构建和运行

从仓库根目录执行。复用板端原有 GCC、Ninja、系统 OpenCV 4.10 和 `/opt` SDK，构建并发为4：

```bash
bash scripts/dev.sh build

out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/yolo_multi \
  --input /path/channel0.mp4 --input /path/channel1.mp4 \
  --input /path/channel2.mp4 --input /path/channel3.mp4 \
  --output-dir "$out/channels" \
  --preview auto --record on
```

已有交通视频可同时打开四次作为竞争测试；四路具有独立解码器、帧池、序号和跟踪状态：

```bash
clip=/path/to/your-video.mp4
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/yolo_multi \
  --input "$clip" --input "$clip" --input "$clip" --input "$clip" \
  --output-dir "$out/channels" --preview off --record on
```

输出目录必须不存在，重复运行请换目录。`--config` 默认指向 `config/video_multi.yaml`；`--model` 可覆盖该配置里的模型路径，不改变旧入口的默认 FP16 配置。

原单路配置中的 `video_detect_fps`、`video_stride_mode`、`video_model_async` 和 LK 设置不参与新入口调度；四路版通过 `--detect-fps` 控制请求频率，三个 Worker 始终公平处理符合领取条件的最新等待帧。

| 参数 | 默认值与行为 |
|---|---|
| `--input FILE` | 重复 1～4 次，仅本地常规文件 |
| `--decoder opencv\|mpp` | 默认 `opencv`。`mpp` 只读下面列出的 AVC1 本地 MOV / MP4，格式不符时报告错误 |
| `--decode-threads 1\|2` | 每路 FFmpeg 软解线程数，默认 1。使用 `mpp` 时省略 |
| `--output-dir NEW_DIR` | 必填，独占创建，保存各路结果和整体统计 |
| `--preview auto\|on\|off` | `auto`，有图形会话时显示 1280×720 四宫格；显式 `on` 且无显示环境时报错 |
| `--record on\|off` | `on`，保存各路原分辨率 MJPG AVI；录制要求偶数宽高 |
| `--duration-seconds N` | `0`，播放一次直到所有路结束；正值按区间 `[0, N)` 限制共享播放时长，在下一个帧号达到上界前停止预读 |
| `--detect-fps N` | `0`，所有发布帧参与检测竞争；正值限制每路正常检测请求频率，支持至240，EOF补交最后一帧 |
| `--track-max-age-ms N` | `500`，框距最后一次真实检测匹配的最长显示时间，支持1～1000 ms |
| `--config FILE` / `--model FILE.rknn` | 共享同一模型及阈值，仍校验 YOLO26 tensor 契约 |

在图形会话中按 `q`、Esc 或关闭窗口停止；无显示环境用 SIGINT/SIGTERM 停止。正常结束及主动停止返回0，解码、推理、输出或录制失败返回1并保留已有结果。

启动期间逐路检查停止请求，覆盖打开文件、预读首帧、建立推理上下文和准备录制。共享播放时钟启动前取消时，总摘要包含 `startup_cancelled=true`、`status=stopped`、`stop_reason=signal`、`elapsed_ms=0` 和空的 `channels`，没有可比较的性能样本。若收尾时发现录制错误，仍保留 `failed`。已存在的输出目录不会被覆盖。

## 硬件文件解码约束

[H264Source](h264_source.cpp) 使用已有 libavformat 从本地普通文件读取，不跟随容器引用打开其他文件。程序只解一个 AVC1 视频轨，跳过音频。选择 `--decoder mpp` 时，输入须满足以下条件。

- MOV / MP4，H.264 Baseline、Constrained Baseline、Main 或 High。8 位、4:2:0、逐行，方形像素或未标注宽高比。要求显式的 BT.601 矩阵（SMPTE 170M 或 BT.470 BG）和 TV 或 full 范围，不接受 PQ 或 HLG。
- 编码宽高均为偶数，分别在 68–4096 内，总像素不超过 4096 × 2160。显示矩阵只接受无缩放、无镜像的 0°、90°、180° 或 270° 方向。输出尺寸和检测框坐标以纠正方向后的图像为准。
- 帧率在 (0, 240]。单个访问单元上限 10 MiB，单个解码面上限 24 MiB。解码输出需保持尺寸、颜色约定和 NV12 布局。切换格式、错误帧或没有按预期排空时该路报错。打开及探测文件共用 5 秒超时，每次取帧另有 5 秒超时。FFmpeg 中断回调、自定义文件读取和 MPP 取帧循环检查停止请求。OpenCV 路径的打开和读取超时各设为 1 秒。取消需要等待正在执行的系统调用或 SDK 调用返回，不能保证硬性退出时限。
- 非关键帧处无损裁剪的视频可能包含只供解码参考、不应显示的预滚帧。MPP 路径遇到 FFmpeg 标记为 `AV_PKT_FLAG_DISCARD` 的样本会报错，以免把它计入显示序号。此类输入请用 `--decoder opencv`。仅有负 DTS 的正常 B 帧仍可读取。

可先用 `ffprobe` 看输入，再用同一文件做四路资源竞争实验。以下命令不启动录制或预览。其他编码或没有必要颜色信息时，使用默认解码器。

```bash
clip=/data/traffic.mov
ffprobe -v error -select_streams v:0 \
  -show_entries stream=codec_name,codec_tag_string,profile,pix_fmt,width,height,color_range,color_space,avg_frame_rate:stream_side_data=rotation "$clip"
bash scripts/dev.sh lab run multi-video --input "$clip" --input "$clip" --input "$clip" --input "$clip" \
  --set decoder=mpp --set duration_seconds=10 --set preview=false --set record=false
```

## 调度和内存所有权

调度器的共享锁只保护待处理槽、在途标记和轮询游标。Worker 在锁外执行 RGA/RKNN。每路只保留一个最新等待项、最多一个在途任务；成功领取才移动游标。持续有帧且未在途的通道，在另外至多三次派发后获得机会。该保证针对派发次数；实际等待时间也受正在执行的硬件任务时长影响。

某路 EOF 后保留最后一个等待项供排空；某路解码异常记录错误、结束该路，其他路继续。取消会释放等待项，但在途任务保留自己的租约直到完成。执行失败沿用现有 RKNN 失败清理和完成确认规则，不自动重建 Context 后继续推理。

**OpenCV 路径**。每路六个预分配 BGR 帧槽由解码器唯一写入；检测、最新画面和输出持有共享只读租约。没有空闲槽时跳过发布，不覆盖被消费者持有的图像。绘框使用输出线程自己的副本。仅写 JSONL 且关闭预览时不执行绘框或整帧复制。每路 640 × 360 的预览面和共享的 1280 × 720 拼图只在开启预览时分配。四路关闭预览时省去 5,529,600 字节的 BGR 像素存储，进程 RSS 还受解码器、队列和分配器影响。

OpenCV/FFmpeg 默认每路一个解码线程，输出 CPU BGR；预处理仍有一次 **CPU BGR → DMA-BUF 上传**，之后 RGA 写独立 RGB DMA-BUF，由该 Worker 的 RKNN Context 导入同一 RGB 分配。三个 Worker 提前预留所有输入所需的最大 BGR 容量，切换分辨率时复用分配。源图在同步 RGA 完成后归还；RGB 帧租约覆盖输入绑定、执行、取输出和后处理。RKNN 注册撤销、Context 销毁和底层分配释放继续遵守原有生命周期。因此此入口不属于端到端零拷贝。

**MPP 路径**。FFmpeg 把 AVC1 包转为 Annex B，MPP 接受前保留压缩数据。普通包输入在本机 MPP 内部有复制。每路根据首次 `info_change` 分配 24 个外部 DMA-BUF 解码面，包含 H.264 参考帧和重排占用。按解码器显示顺序取帧，比较设备号、inode、stride 和容量。

- 无旋转时，输出租约直接保留 `MppFrame` 与所属解码器。使用旋转时，RGA3 同步写到额外六个 NV12 槽之一，完成才释放 MPP 输出面。所有消费者结束后才能复用该槽。
- 检测线程用 RGA 从 NV12 直接写入各 Worker 的 RKNN 输入 RGB，省去 BGR 上传。只有预览或录制需要把整帧转换为 BGR，CPU 在独立的同步读写窗口内绘制和编码。
- `metadata.json` 中的 `frame_pool_per_channel` 和 `frame_pool_format` 记录每路解码池大小和格式。各路的 `rotation_pool` 单列方向纠正槽数。`bgr_upload_reserved_bytes_per_worker` 在 MPP 模式应为 0。设备内存还包括解码器内部资源、模型、RGB 和输出面，不能按进程 RSS 估算总量。

各路跟踪状态由该路在途 Worker 串行更新，输出线程读取最多64份不可变快照。只使用源时间不晚于画面时间的快照，Kalman 预测有效期默认500 ms，轨迹标识为 `channel_id:track_id`。每路检测事件队列容量64；写入或队列失败被明确记录，Worker 不做磁盘 I/O，也不等待写盘。

## 跟踪器预测与检测校正

每路 ByteTracker 使用中心位置、宽高比、高度及相应速度构成八维状态。RKNN 返回结果时，在**检测源帧的媒体时间**上进行 Kalman 预测、两阶段检测关联和测量更新；每路只允许一个任务在途，检测源时间严格递增。检测间隔、推理耗时和解码跳帧都使用实际时间差，不按固定“一帧”推进速度。

在 RKNN 处理期间，输出线程对最新可用跟踪快照调用 `predictDetailedAt`，直接复用 ByteTracker 内部的时间制 Kalman 状态转移与过程噪声，得到当前画面时间的位置、尺寸和协方差。预测只操作快照副本，不修改检测侧跟踪器，也不被当作新的测量回灌。重复画面得到相同预测，不会重复推进状态。检测完成后，新快照取代旧快照，后续画面由校正后的状态继续预测，无需等待下一次检测才输出框。

短时漏检的确认轨迹进入 `lost` 状态，仍可在有效期内预测；重获关联后恢复原 ID。每个框都保存最后一次**真实检测匹配**的源帧号和时间，预测不能刷新该时间。超过 `--track-max-age-ms` 后隐藏，即使较新的推理仍含该条未匹配轨迹。内部最多保留约一秒用于再次关联，因此显示有效期上限为1000 ms。快速转向、长遮挡或新目标出现仍需下一次 RKNN 测量校正，Kalman 不观察中间帧的像素变化。

`--detect-fps 0` 保留四路对三个 NPU Worker 的持续竞争；例如设置 `--detect-fps 8`，则减少正常检测请求，中间画面仍按视频输出节奏预测。每路以首张成功发布的媒体帧为起点，在每个采样周期选第一帧，容许 1 微秒舍入误差。`detect_rate_policy` 标为 `media_time_bins_1us_eof_v1`，不限频时为 `unlimited`。旧版本每次从上次提交时重新计时，30 FPS 视频设置 20 FPS 可能降至约 15 FPS。实际请求时刻量化到可用源帧，解码不足或 NPU 繁忙时检测率会降低，结束时额外补交最后一个已发布画面。频率受限的运行应标为“检测请求频率受限”，不能用来报告 NPU 最大吞吐。

```bash
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/yolo_multi \
  --input "$clip" --input "$clip" --input "$clip" --input "$clip" \
  --output-dir "$out/channels" \
  --preview off --record on --detect-fps 8 --track-max-age-ms 500
```

预测复用三个 RGA/RKNN 预处理器和快照队列，无需灰度帧池、光流预处理或跟踪线程。

## 输出与时间口径

根目录包含 `metadata.json`、`summary.json` 和约每秒一行的 `resources.jsonl`；`stream_0`～`stream_3` 各含 `results.jsonl`、`summary.json`，开启录制时还有 `annotated.avi`。

JSONL 的 `type=detection` 是实际推理结果，包含 Worker/核编号、检测框和阶段耗时；`type=frame` 是输出画面和预测轨迹。零目标的推理仍计入检测帧数。输出帧数及视频 FPS 不能当作 NPU 检测 FPS。

| 字段 | 时间或身份含义 |
|---|---|
| `channel_id` / `source_frame_index` | 视频通道及其源帧号，检测结果据此路由 |
| `media_timestamp_ms` | 源帧号 ÷ 文件 FPS，对应媒体时间 |
| `scheduled_monotonic_ms` | 共享播放起点加媒体时间，与完成时间处于同一单调时钟域 |
| `completed_monotonic_ms` | 推理与后处理完成时间 |
| `output_index` / `output_timestamp_ms` | 输出固定帧率时间线，与实际源帧号分别保留 |
| `duplicate` | 该输出槽复用了前一幅源画面 |
| `detection_source_frame_index` / `detection_age_ms` | 画面使用的检测来源及媒体时间年龄 |
| `detection_correction_applied` | 本画面是否首次采用较新的检测侧跟踪快照，零目标结果也会校正状态 |
| `tracking_ms` / `predicted_boxes` / `lost_predictions` | 本画面跟踪预测耗时、预测框数和短时失配轨迹数 |

每个 `tracks` 项还含 `last_detection_source_frame_index`、`last_detection_timestamp_ms`、`detection_age_ms`、`prediction_ms`、`predicted`、`state` 和 `center_stddev_px`。其中 `prediction_ms` 从快照时间计算，`detection_age_ms` 从该目标最后一次真实匹配计算，二者可不同。`center_stddev_px` 是模型内部的中心坐标标准差估计，未经业务数据校准；保留的 `score` 是检测分数，不代表预测框重新经过模型确认。

`tracking.prediction_frames`、`predicted_boxes`、`lost_predictions` 仅累计不同源画面，重复录制帧不重复计数；`correction_frames` 统计采用新快照的输出次数。`detection_rate_skipped` 统计主动跳过的检测请求，与解码丢帧、等待槽替换分别记录。

文件按各自 FPS 播放。解码已经落后超过一个帧周期时，OpenCV 只 `grab` 过期帧，MPP 仍按码流依赖解码，两者都跳过发布。输出按帧号和标称 FPS 排列，不复现 VFR 文件的逐帧原始 PTS，也不播放音频。

`metadata.json`、通道 JSONL 首行与总摘要中的 `decode_timing_policy=post_start_reads_including_drops_v1` 标识当前解码耗时口径。`timing.decode` 从播放期间每次成功取帧开始统计，包含因超期或帧池占用而放弃发布的取帧开销。OpenCV 路径计入实际调用的 `grab` 及 `retrieve`，MPP 路径计入 `next` 和必要的方向纠正。排除启动期已解出的首帧、EOF 探测和等待播放时刻的时间。正常读完 N 帧时采样 N−1 次，单帧文件没有分位耗时。缺此字段的旧日志曾把首帧交接耗时计入且漏掉丢弃帧，解码分位数应分开比较。

自然读到 EOF 时逐路核对 `grabbed` 与 `advertised_frames`。前者包含因播放落后或帧池占用而跳过发布的源帧，`output_frames` 则包含重复画面。若帧数不符，通道记录 `frame_count_mismatch=true`，全程排空后总摘要写 `status=partial`、`stop_reason=frame_count_mismatch`，原生程序返回 0 并保留结果。限时或信号中止的通道无需读完整个文件。容器未报告可用帧数时 `advertised_frames=0`，无法通过帧数判断截断。计数不一致也可能来自容器估算误差。明确的解码、推理、写入错误仍优先报告 `failed`。检查边界见[多路 EOF 用例](../../test/cpp/multi_eof_test.cpp)。

录制使用系统 OpenCV `imencode` 编码 JPEG（质量 85、复用压缩存储），再由系统 libavformat 封装 MJPG AVI，按源 FPS 写出并保留分数帧率。封装参考 [FFmpeg 的同步写包接口](https://ffmpeg.org/doxygen/trunk/group__lavf__encoding.html)。

每个输出时隙等待解码线程发布对应源帧或明确跳过发布，无需等待检测结果。错过某个已确认时隙的图像时，录制可复用上次画面，保留原始源帧号。探测 EOF 期间不会凭墙钟添加额外画面。到达 `--duration-seconds` 截止时刻后，仍处理窗口内已确认的输出，故排空时间计入 `elapsed_ms`。主动中止或致命错误可打断排空。未录制时允许跳过已确认的过期时隙，累计到 `output_ticks_skipped`。

录制落后超过 250 ms 或 AVI 写入、收尾失败时，关闭该路录制并记录 `record_error`，检测、JSONL 及其他路可继续运行。关闭通道摘要文件时的写入错误通过总摘要的 `output_error` 上报。测试见[多路文件回归](../../test/python/multi_video_test.py)。

耗时使用固定1 ms直方图报告 P50/P95/P99，≥4096 ms 的样本进入溢出桶。原始检测事件保留实际耗时，基准工具另按稳态事件计算分位数。CPU 单核=100%；NPU 为驱动窗口采样负载。RSS/PSS 指标不可相加，缺失资源项保留 null。

## 验证命令

用本页四路命令完成一次短测后，从结果目录读取各通道的汇总：

```bash
/usr/bin/python3 - "$out/channels" <<'PYTHON'
import json, sys
from pathlib import Path
for path in sorted(Path(sys.argv[1]).glob('stream_*/summary.json')):
    stats = json.loads(path.read_text())
    print(path.parent.name, stats['inference_count'], stats['output_fps'])
PYTHON
```

比较真实检测数、逐路分配与输出速率。长测可在输入足够长时加入 `--duration-seconds 600`，分别打开和关闭录像，观察推理吞吐与录像开销。

本入口只读本地文件。MPP 只支持前述 AVC1 子集。现有 `camera_live`、`camera_run`、`yolo_run` 保持各自行为。桌面窗口显示需要在真实图形会话单独验收。

原四路版板端基线：8/8相关回归通过、四路十分钟长测完成，每路检测约13 FPS，四路录制短测约12.2～12.5 FPS；输出约30 FPS含复用帧。

早期原生预测版的历史记录为 9/9 相关回归通过、10 次板端运行完成、四路 120 秒连续预测通过。每路请求上限 8 次/秒时，长测实际每路约 7.25～7.28 次检测/秒，不同源画面预测约 22.7～22.9 FPS，输出约 30.1 FPS，含复用帧。见[四路历史基线](../../test/analysis/video.md#原生-kalman-预测版本)。当前版本的回放边界检查见[板端验收](../../handbook/validation.md#媒体时钟双路配对与过早结束)。
