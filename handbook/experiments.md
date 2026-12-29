# 场景、实验与性能回归

实验入口把同一份场景解析为原生程序参数，记录二进制、模型和输入的内容哈希，再从原生输出计算指标。Web 和命令行共用 [场景解析器](../edgevision/scenarios.py)、[进程管理](../edgevision/experiments.py) 和 [报告读取器](../edgevision/experiment_reports.py)。这些 Python 模块使用系统标准库，数据采集和推理仍由 C++ 完成。

已有结果可直接查[分析索引](../test/analysis/README.md)。新实验按[测试指南](../test/README.md#汇总与持续更新)导出 CSV 并复算汇总。

## 从自有素材开始

在项目根目录执行。板端需有已适配的 RKNN、MPP、RGA、OpenCV、模型权重和构建产物。文件转 MJPEG 清单还需系统 FFmpeg。仅查看帮助、场景、归档或执行 CPU 协议测试无需打开摄像头或初始化 NPU。

```bash
bash scripts/dev.sh build
bash scripts/dev.sh models verify
bash scripts/dev.sh lab --help
bash scripts/dev.sh lab list
bash scripts/dev.sh lab matrices
```

`list` 显示控件类型、范围、默认参数、输入路径和 `ready/reason`。`ready` 只检查默认输入与依赖是否存在，硬件访问权限、摄像头能否协商目标格式、模型能否实际初始化均需在运行时验证。默认的 `test/` 历史素材属于板端本地资料。新克隆缺这些文件时，可用自己的图片、视频或回放清单覆盖。

```bash
# 将路径换成自己的本地文件。取 240 帧，保留原始帧间隔。
bash scripts/dev.sh media import /data/camera-a.mp4 --frames 240
bash scripts/dev.sh media import /data/camera-b.mp4 --frames 240
bash scripts/dev.sh media list

# 用上一步返回的两个 id 分别设置 CLIP_A 和 CLIP_B。
bash scripts/dev.sh lab plan dual-replay --clip "$CLIP_A" --clip "$CLIP_B" --set benchmark_seconds=0
bash scripts/dev.sh lab run dual-replay --clip "$CLIP_A" --clip "$CLIP_B" --set benchmark_seconds=0
bash scripts/dev.sh lab run single-replay --clip "$CLIP_A" --set benchmark_seconds=0 --set web_fps=8
```

`plan` 只检查输入、参数和程序文件，打印解析后的命令，不创建实验目录。运行前再校验输入和模型哈希。`--clip` 只接受已登记的媒体编号，`--input` 接受本地路径，每路传一次，两种方式互斥。路径相对仓库根目录解析。默认视频导入将首帧归零并等比例缩放、补边到 800 × 600。两路源视频原有的绝对时钟差不会自动保留。已知 B 比 A 晚开始时，导入 B 可加非负 `--offset-ms`。仅在确知原采样频率且希望重建等间隔时间轴时使用 `--fps`。见 [素材实现](../edgevision/media.py)。

已有 MJPEG 清单可直接使用。首行是 `type=mjpeg_fixture`、`width=800`、`height=600` 和可选 `max_packet_bytes` 的 JSON 对象。后续每行包含同目录下的 JPEG 文件名 `file`、严格递增的非负整数 `sequence` 和严格递增的非负 `timestamp_ms`。可选的 `sha256` 为小写十六进制 JPEG 内容摘要。`media import` 对新素材自动写入，实验初始化时逐一核对。C++ 解码前另查完整 JPEG 布局。两个通道按传参顺序编号 0、1。

```bash
bash scripts/dev.sh lab run dual-replay \
  --input /data/a/manifest.jsonl --input /data/b/manifest.jsonl \
  --set schedule=shared --set reid=true --set sync_tolerance_ms=20 --set benchmark_seconds=0
bash scripts/dev.sh lab run image --input /data/road.jpg --set annotated=true
bash scripts/dev.sh lab run video --input /data/road.mov --set detect_fps=0 --set video_tracking=false
bash scripts/dev.sh lab run video --input /data/road.mov --set detect_fps=0 --set video_flow=false
bash scripts/dev.sh lab run multi-video --input /data/a.mov --input /data/b.mov --set duration_seconds=5
bash scripts/dev.sh lab run model-bench --input /data/road.jpg --set benchmark_seconds=5
```

摄像头默认从 USB 的 `video-index0` 节点选择，优先 `/dev/v4l/by-path`。双路实验必须有两台不同设备。为保证多次测试通道顺序一致，建议用两条稳定的 by-path 路径设置 `CAM_A`、`CAM_B`。

```bash
bash scripts/dev.sh lab run single-camera --input "$CAM_A" --set benchmark_seconds=10
bash scripts/dev.sh lab run camera-yuyv --input "$CAM_A" --set max_frames=150
bash scripts/dev.sh lab run dual-camera --input "$CAM_A" --input "$CAM_B" \
  --set warmup_seconds=2 --set benchmark_seconds=60 --set web_fps=8 --set reconnect_attempts=2
```

## 场景选择

[场景清单](../configs/scenarios/catalog.json) 保存每个入口的默认素材和少量覆盖项。精度、输入尺寸、标签与输出接口由 [模型登记表](../configs/models/registry.json) 绑定。修改 `model` 时传登记的模型 ID。核心程序、参数名、枚举值和数字范围由 Python 白名单决定，场景文件不能指定任意命令或注入额外参数。

| 场景 | 原生程序 | 输入和计量范围 |
|---|---|---|
| `dual-handoff` | `camera_multi_live` | 板端本地交接夹具 A/B，各 180 帧。默认读到 EOF、Web 发布上限 12 对/秒。适合查关联事件，不能衡量真实跨镜精度 |
| `dual-replay` | `camera_multi_live` | 两套回放实例默认读同一份交通录像。可用于配对和负载实验，零偏差不能证明两台摄像头已同步 |
| `dual-camera` | `camera_multi_live` | 两台 MJPEG 设备，按源时间戳配对。双路均只用 COCO 640 split，行人 ReID 可关闭 |
| `single-replay` / `single-camera` | `camera_live` | 单路 MJPEG，MPP、RGA、RKNN、ByteTrack，可选防抖、预览、本地编码、Web 和二进制 Trace |
| `camera-yuyv` | `camera_run` | 800 × 600 YUYV，逐帧检测，单独统计 V4L2 出队、序号缺口和检测耗时 |
| `image` / `video` | `yolo_run` | 图片或 OpenCV 文件视频。支持画面标注、letterbox 与拉伸对照、纯检测与 LK/ByteTrack 跟踪 |
| `multi-video` | `yolo_multi` | 1–4 路本地视频共享 3 个独立单核 Context，每路记录调度、输出、重复帧和检测结果 |
| `model-bench` | `dual_inference_bench` | 同一图片预处理后供 3 个单核 Context 重复推理。默认 COCO INT8，支持 3 份 COCO split 与 3 份交通权重。预热 2 秒，按完成时刻计数，含绑定、取输出和后处理 |

单图、文件视频与单路 MJPEG 可选 COCO E2E，必须使用 640 × 640 等比补边。图内 Top-K 输出与 split 接口分别使用自己的配置。交通数据 10 类、COCO 80 类、OSNet 512 维特征有不同任务定义，跨任务吞吐差异不能直接解释为某一种量化的收益。接口与评分细节见 [模型手册](models.md)。

- 多路文件默认 `decoder=opencv`、`decode_threads=1`，可按每路 2 个软解线程试验。`decoder=mpp` 只用于符合[硬件文件解码约束](../yolo_run/video/MULTI_VIDEO.md)的 H.264 MOV 或 MP4，不接受 AVI。此时 `decode_threads` 保持 1，启动器不向 MPP 传入软解线程参数。
- `detect_fps=0` 解除主动限频。单路实时和多路文件在过载时仍可能替换待处理帧。文件视频 `video_tracking=false` 关闭 ByteTrack 和 LK。保留 `video_tracking=true` 并设 `video_flow=false` 时，逐帧检测后仅用 ByteTrack 关联。两种模式都要求 `detect_fps=0`，不会异步提交。默认同时保留 LK 和 ByteTrack，支持稀疏检测与运动补偿。
- `core_masks=1,2,4` 代表三个独立单核 Context，`core_masks=7` 代表一个多核掩码 Context，`default` 交给 Runtime。单路 MJPEG 日志头和摘要的 `core_masks` 数组按 Worker 顺序记录显式掩码，空数组表示按 `npu_mode` 建立 Context。旧日志缺少该字段时，优先核对命令和 Trace 中的 Worker 掩码。`a76=true` 用 taskset 限制整个进程，`worker_affinity` 只控制工作线程。这三类参数不能互换。
- 单路 `queue_policy=latest` 只允许 `infer_depth=1`。压缩包队列 `packet_policy=auto` 在定时输入下使用替换策略，不限速回放下使用 FIFO。`replay_paced=false` 只适用于单路离线回放。
- `preview=true` 通常需要本机图形会话。使用支持 Qt 的系统 OpenCV 时可显式请求 `QT_QPA_PLATFORM=offscreen` 做离屏路径验证，不含物理屏幕显示开销。单路、双路与多视频共用[窗口关闭判定](../yolo_run/image/preview_window.h)，按 Q、Esc 或关闭已显示的窗口退出预览。指纹中的 `preview_platform` 记录请求的平台，`auto` 表示系统选择。实际显示能力另行核验。`web_fps=0` 关闭 JPEG 帧发布，取 1–30 时提供有界环形缓存。`stream=true` 只用于单路 H.264/MPEG-TS，发送到本机 UDP 12340。码率由 `stream_bitrate` 指定。接收端是否解码成功仍需独立验证。

## 批量实验设计

```bash
bash scripts/dev.sh lab batch dual-schedule --repeat 3 --dry-run
bash scripts/dev.sh lab batch dual-schedule --repeat 3
bash scripts/dev.sh lab batch detection-vs-tracking --input /data/road.mov
bash scripts/dev.sh lab batch dense-tracking --input /data/road.mov
bash scripts/dev.sh lab batch single-web --clip "$CLIP_A" --set warmup_seconds=0 --set benchmark_seconds=3
```

预先验证整组参数，最多 256 次计划执行，包含重复次数。首轮正序、次轮倒序交替，减少固定运行顺序的影响。进程逐个运行，每个任务内部由原生程序执行并发。默认遇到未完成的任务就停止，可加 `--keep-going` 保留后续任务。显式 `--set` 可以覆盖固定参数，不能覆盖矩阵中的变化轴。定长测试要准备长于预热加测量时长的素材，不限速回放消耗源帧更快。

| 内置矩阵 | 主要变化与读数 |
|---|---|
| `dual-schedule`、`handoff` | shared / dedicated × ReID 开关，比较各核检测与 OSNet 次数、关联年龄、双路覆盖率 |
| `dual-precision` | 三种 COCO split × 三种 OSNet 精度，受控交接夹具，共九组 |
| `dense-coco` | 单路不限速 MJPEG，FIFO 反压、按序提交和关闭防抖。核对每帧执行检测后，按[源帧号分离 PTQ 与跳帧的影响](validation.md#量化与缺帧各影响多少召回) |
| `dual-ptq` | 固定共享和 OSNet FP16，三种 COCO split 在同一完整双路回放轮换。9 项正序再倒序共 18 项，按[检测、局部、全局](validation.md#重跑-osnet-派发队列和精度)分别评分 |
| `ptq` | 交通 800×608 的 FP16、INT8、混合量化，单项预热 2 秒、计量 20 秒。9 项循环换序，`--repeat 2` 逆序复跑，覆盖全部 6 种排列 |
| `dual-osnet-rate` | 固定 COCO INT8 与 OSNet FP16，全片对照 100、50、33、20 ms 派发间隔，观察覆盖率、延迟和全局 ID 质量 |
| `dma-replay`、`dma-camera` | 同一程序比较 RGA 目标 FD 绑定与 CPU 读取后上传。单路 MJPEG、2 个单核 Context、8 个解码面，关闭防抖和 Web，固定预热 3 秒、计量 20 秒。后者只通过 CLI 使用独占的 UVC 设备 |
| `dual-osnet-queue` | 固定两路合计间隔 50 ms，比较每路 RGB 队列 1、2、4、8 槽。每路始终预分配 10 槽。先核对特征调用、替换与过期，再看全局 IDF1 与首次分配延迟 |
| `dual-osnet` | COCO INT8 固定，三种 OSNet 精度，双路读到 EOF。可指定完整素材及[独立关联标注](models.md#bdd-同源双路行人身份压力检查) |
| `dual-sync` | 配对容差 5、10、20、40 ms。建议用有已知偏移且不同步的两个输入 |
| `dual-web`、`single-web` | Web 发布上限 0、8、15、30，核对实际发布率、替换次数、检测延迟 |
| `precision`、`e2e` | 交通与 COCO split 各三种精度，以及 COCO split / E2E 成对对照 |
| `cores`、`threads` | 掩码与定速/不限速回放，Worker 亲和性与结果排序 |
| `packet`、`queues`、`buffers` | 压缩包队列与 A76 绑核、待推理队列和深度、解码池与 CPU 复制路径 |
| `overload` | 单核、不限速、小解码池，检查队列替换、阻塞、资源归还与尾延迟 |
| `output`、`preview`、`multi-output` | 防抖、编码、Trace、图形预览、多路录制与主动限频开销 |
| `multi-decode`、`multi-avc` | 同一个 H.264 文件分四路运行，对照每路 1 或 2 个 FFmpeg 软解线程与 MPP 硬解，再检查 MPP 下开启录制和限频的影响 |
| `preprocessing`、`detection-vs-tracking`、`tracking` | RGA 等比补边与直接拉伸、逐帧纯检测与跟踪、异步纠正与 LK 尺度 |
| `dense-tracking` | 保持逐帧 ByteTrack、关闭 LK，比较 FP16、INT8、混合量化三个交通模型 |
| `dual-soak`、`single-soak` | 双路长清单，或指定单台 USB 设备。预热 10 秒、测量 600 秒，Web 关闭。检查丢帧、温度、内存与分核负载 |

可参考 [矩阵清单](../configs/scenarios/matrices.json) 新建本地 JSON 文件。顶层只接受 `scenario`、`params`、`inputs` 和二选一的 `grid` 或 `cases`。前者取笛卡尔积，后者逐行列出合法组合。下面的定义可保存为 `/tmp/queue-test.json`。

```json
{
  "scenario": "single-replay",
  "params": {"benchmark_seconds": 5, "warmup_seconds": 1, "core_masks": "1,2,4"},
  "cases": [
    {"queue_policy": "latest", "infer_depth": 1},
    {"queue_policy": "fifo", "infer_depth": 1},
    {"queue_policy": "fifo", "infer_depth": 4}
  ]
}
```

```bash
bash scripts/dev.sh lab batch /tmp/queue-test.json --clip "$CLIP_A" --repeat 2 --dry-run
```

## 生命周期与产物

```mermaid
flowchart LR
    A[CLI 或 Web] --> B[场景和输入校验]
    B --> C[结果目录互斥锁]
    C --> D[模型、程序和输入哈希]
    D -->|取得本工程执行锁| E[启动一个原生进程]
    E --> F[摘要、事件、资源样本、Trace]
    F --> G[按时钟窗口聚合]
    G --> H[报告、历史查询、回归门禁]
    E --> I[超时或取消]
    I --> J[请求排空并等待退出]
    E --> K[摄像头采集 I/O 失败]
    K --> L[保存失败分段]
    L -->|剩余重试且原路径可用| D
```

默认保存到 `runs/`。使用 `bash scripts/dev.sh lab --runs /data/vision-runs ...` 可更换根目录，后续查询也使用同一选项。同一结果根目录的运行互斥。另有一把[原生进程执行锁](../edgevision/locking.py)，同一份工程下的 CLI 实验、网页实验与 `models probe` 共同使用。主程序对 `yolo_run/` 目录的只读描述符申请非阻塞 `flock`。原生子进程继承该描述符，启动器意外退出后仍持锁到子进程关闭描述符。更换 `--runs` 不能让两份原生实验重叠。冲突时报告占用，历史查询、设备观察和媒体回放不占这把锁。批次逐项申请锁，配置和校验期间仍可能有其他工作负载。手工启动的原生程序、CTest 和其他检出目录不参加此约定，正式测量时仍需独占板卡。

```text
runs/
  _batches/<batch_id>.json     矩阵、重复次数、计划 ID 与逐次结果
  <run_id>/
    run.json                   状态、输入、实际命令、参数、哈希、环境和简要指标
    native.log                 进程标准输出与错误输出
    resolved.yaml              单图或文件视频的解析后配置
    output/
      summary.json             原生摘要，单文件模式来自 JSONL 末行
      events.jsonl             双路关联事件或单路、文件结果
      samples.jsonl            双路资源与队列样本
      trace/                   单路可选 trace.bin、config.json、samples.jsonl
      frames/                  启用 Web 发布时的有限帧缓存
      stream_0/results.jsonl   多路文件程序逐通道结果
      resources.jsonl          多路文件资源样本
    metrics.json               归一化指标与按阶段统计
    report.md                  该次运行结束时的静态报告
    quality/                   后附的独立精度评分，按评分内容哈希命名
```

不同场景只生成相应子集。运行标识含 UTC 时间、场景 ID 和随机后缀，已有目录不会覆盖。实验记录包含 SHA-256 校验的二进制、权重、标签、配置和输入，回放另记录清单内图像内容按帧顺序组合后的哈希。环境记录架构、内核、进程启动时 CPU 亲和集合和可读取的调频策略。设备路径没有逐帧内容哈希。耗时 `elapsed_seconds` 包含管理、哈希和结果处理，`process_seconds` 是原生进程墙钟，两者均不能直接用作所有场景的 FPS 分母。

- 正常排空后，执行器再读取程序、配置、权重、输入文件及去重的回放清单和 JPEG，和启动时的指纹核对。视频设备仅核对路径。`post_run_verified=false` 表示复核失败，状态为 `failed`，保留诊断并阻止评分和回归。中断或旧版记录可能没有该字段。`post_run_seconds` 计入 `elapsed_seconds`，不计入原生进程的 `process_seconds` 和计量窗口。运行期间替换后又恢复的数据可能无法识别，仍应给每个实验提供独立且只读的输入。
- 新版实验在运行结束后为已生成的预测流、资源采样和单路 Trace 保存摘要。`lab verify` 对照 `prediction_sha256`、`samples_sha256` 和 `trace_sha256`。Trace 的事件和阶段字典分别计算 SHA-256，单独修改 `config.json` 也会报错。旧记录缺少相应摘要时无法对那部分做回溯校验。网页单帧检查按[帧索引与文件版本](workbench.md)使用已核验的 Trace。
- `completed` 表示进程结束且有完整可解析结果。双路性能目标另看 `thresholds_passed`。完整定长测试要求每路检测至少 29.5 FPS、覆盖率至少 99%、校正数等于推理数、检测 P99 不高于 150 ms，并且原生日志无丢失。非定长结果不判该阈值。
- `partial` 表示窗口不足、输入提前结束、追踪不完整或原生中断。`failed`、`timeout`、`cancelled` 保留错误信息和已有文件。`historical` 表示归档或导入记录。
- 多路文件在画面输出时钟到达且新画面未就绪时重复上次画面。`output_frames` 包含重复画面，`unique_output_frames` 与 `unique_output_fps` 按各路输出源帧编号变化计数和计算速率，`repeated_frames` 单列。`decoded_frames` 统计通过过期检查并解码可用的帧，`recorded_frames` 统计写入 AVI 的帧，文件完整性还需独立解码检查。过载分析应同时检查重复数、`decode_late_dropped`、每路真实检测数和共同媒体覆盖时间。
- 文件视频自然结束时核对实际解码帧数与容器声明帧数。多视频按通道核对 `grabbed`，包含因过载而未发布的源帧。只要已知计数有差异，即使原生程序返回 0 也标记为 `partial`。主动限时结束无须读完所有通道。最新版本只读取源时间在 `[0, duration_seconds)` 内的帧，避免预读把一帧尚未到期的图像计成丢帧。每路按 `grabbed / source_fps` 估算媒体跨度，少于请求时长超过一帧也记为 `partial`。`common_media_seconds` 取所有跨度和墙钟窗口的最小值。没有有效帧率则留空。读到 EOF 的不同长度视频可以正常结束。这个估计仅核对媒体长度，不能证明各时刻均有有效推理。容器估算误差也可能触发告警，需另核对每路事件、调度和丢失。
- 定长进程的超时为向上取整的 `1.2 × (预热 + 测量秒数) + 30`，YUYV 按每秒 10 帧估算预算。图片限 60 秒，其余无指定时长的进程限 3600 秒。启动和运行中检查可用空间，低于 128 MiB 时停止。长测前还应按实际数据率预留输出空间。
- Python 接口 `execute(job, max_runtime=720)` 还可以限制整个任务的单调时钟预算，包含启动准备、输入校验与哈希、重连等待和所有进程分段。Web 使用 720 秒，CLI 默认不增加跨分段限制。到时状态为 `timeout`，安全退出和正在进行的文件 I/O 可能占用额外时间。
- Ctrl+C 或 Web 停止只作用于当前任务。先请求原生程序排空并等待 8 秒，再发 TERM 等待 3 秒，最后才强制结束。强制退出可能没有完整摘要。
- 摄像头 `reconnect_attempts` 默认 0，最多 5。仅针对归类为可恢复的采集 I/O 失败，按 1、2、4、8、8 秒等待后重新检查原路径。新进程获得独立运行 ID，`parent` 指向首段，`attempt` 标明尝试次数。设备缺失会消耗尝试机会。取消、超时、模型异常均不触发重试。进程切段会重建跟踪器和全局 ID，不能把两个分段的身份直接拼接。
- 双路和 YUYV 优先读取原生 `retryable_capture_error`。单路 MJPEG 和旧版日志仅匹配已知的采集错误，推流分支的错误不会被当成摄像头断流。请求本机推流后出现编码器失效、无编码帧或 UDP 发送失败时，保留检测数据并标记 `partial`，避免退化后少做的工作被误判为加速。
- 当前 MJPEG 与 YUYV 原生程序均在写摘要前显式停流。若仅在停止时发现 `STREAMOFF` 或 YUYV 末帧归还失败，摘要记录 `shutdown_error`、`error_kind=capture_shutdown`，实验失败且不会自动重跑。若先有运行故障，仍按首个故障决定是否重试。


## 如何读数

先核对 `kind`、`clock`、`window_seconds`、`window_complete`、`warnings` 和各通道 `channels`，再比较数值。缺测项在 JSON 中为 `null` 或缺省，CSV 留空。以下口径由 [指标归一化](../edgevision/metrics.py) 和原生 [单路](../yolo_run/metrics/live_stats.cpp)、[双路](../yolo_run/metrics/dual_live_stats.cpp)、[文件](../yolo_run/metrics/file_result_stats.cpp)、[多路](../yolo_run/metrics/multi_stats.cpp) 共同定义。

| 场景 | 计时与分母 | 检测延迟 |
|---|---|---|
| 双路 | 按源时间戳筛选 `[window_start_ms, window_end_ms)`。定长完整窗口使用指定秒数，EOF 回放由各通道有效源帧首尾与间隔估算 | 从源时间戳到推理和后处理完成。计量窗口内的源帧可在窗口结束后完成 |
| 单路 MJPEG | 按首个有效包的 `arrival_ms` 加预热后取半开区间。定长用指定秒数，非计量模式用原生进程记录的 `elapsed_ms`。输入提前结束且已知最后到达时刻时，定长 FPS 置空 | `completed_ms - arrival_ms`。相机驱动时间、回放时间与包实际到达不同，不能混用 |
| 单路 YUYV | 采用原生 V4L2 出队计数和检测窗口 | 驱动单调时间戳或主机回退时钟，见每帧 `timestamp_clock` |
| 多路文件 | 共用一个按媒体帧率安排的时间轴，以该次原生程序实际耗时为分母 | 从预定媒体显示时间到检测结果完成 |
| 单图和文件视频 | 使用文件处理墙钟。单张图只给处理耗时和次数，文件视频的处理 FPS 可超过或低于原始帧率 | 文件视频按实际检测调用统计分位数。只有均值和最大值的旧版汇总保留空项 |
| 模型基准 | 已准备好的 RGB，预热后按完成时刻采样 | 按核看 `cores[].run_ms`，与完整流水线的检测延迟含义不同 |

对同一窗口时长 `T`，四种帧率分别以各自帧数除以 `T`。

| 指标 | 解释 |
|---|---|
| `capture_fps` | 有效源帧或出队帧的速率。多路文件使用抓取数 `grabbed`。驱动序号缺口、坏包和主动跳帧单独看 |
| `detection_fps` | 实际完成推理的帧数每秒。单路定长计入 `late_detection`。没有检测出目标的推理帧同样计数 |
| `prediction_fps` | 单路输出中 `prediction_ms>0` 且 `tracks` 非空的帧率，双路为本机预览中从其他源帧前推且存在目标的帧率，文件视频按 `tracks_source=lk`，多路按原生非空预测计数 |
| `snapshot_prediction_fps` | 单路只检查 `prediction_ms>0` 的快照投影次数每秒，包含没有任何目标的空帧 |
| `output_fps` | 单路输出事件、本机双路预览、文件视频已处理帧或多路输出节拍。多路可能包含 `repeated_frames`。双路关闭预览时可为 0 |
| `web_output_fps` | 单路为实际发布帧数每秒，双路为发布帧对数每秒。浏览器刷新频率和到达浏览器的帧率需另测 |
| `encoded_fps` | 单路编码器实际编码数除以编码器全程运行时间。发送错误见 `stream.send_errors` |
| `model_fps` | 仅模型基准填充，排除采集、解码和预处理 |
| `detection_coverage` | 检测帧数除以有效输入帧数。该比例只描述时间覆盖，识别精度需另有标注 |
| `drop_rate` | 未完成检测且未按策略主动跳过的有效输入比例。主动跳帧数无法按窗口确认时留空。与输出丢帧、Web 缓存替换、驱动缺帧分开 |
| `sync_p50_ms` 至 `sync_max_ms` | 双路全程已匹配帧对的源时间戳绝对差。结合 `matched_pairs`、`sync_dropped`、`sync_drop_reasons` 解读，容差过严可令统计只留下少数容易匹配的帧对 |

`corrected_frames` 记录被跟踪器接纳的结果数。迟到结果已耗费推理资源，可能未更新轨迹。一个源帧可以既完成检测又按旧快照输出预测，四类 FPS 不应相加。多路总 FPS 为并发通道相同指标之和，总覆盖率由各路帧数总和相除，分位数合并原始样本后重算。

文件视频的 `detection_percentile_source=file_detector` 来自 [inferVideoFile](../yolo_run/video/video_inference.cpp) 中每次实际检测调用。起点为检测线程收到已解码的 BGR 帧，终点为返回原图检测框，包含预处理、RKNN 和后处理。解码、异步等候、LK、ByteTrack 与绘制不在这个区间。`stages.detector.count` 必须与实际检测次数相同。

多路文件的检测延迟取自各通道 `results.jsonl` 的 `source_to_result_ms`。每路和总计分别按下文的分布算法计算，通道记录 `detection_percentile_source=results.jsonl`。如果某路缺少事件或帧数核对失败，该路与总计的检测分位数留空，其余完整通道仍可查阅。原生 `summary.json` 使用 1 ms 向上取整的直方图，超过 4095 ms 计入溢出。新记录分位落入该桶会返回空，旧记录的末桶 4096 ms 只能作为溢出标记。旧实验中按原生直方图存储的通道分位数与新口径比较时，`compare` 会提示并略过该路分位数差值，回归门禁因此无法通过。

单路 `prediction_basis=nonempty_tracks` 标记采用非空目标口径。早期实验文件如果只有 `prediction_fps` 且未记录这个标记，该值可能包含空快照投影。原始二进制 Trace 只知道快照来自哪一帧，无法据此判断画面中是否有活跃轨迹。旧文件不会自动改写，比较新旧口径时省略预测帧率差值。可对原始 JSONL 和 Trace 重新执行 `import`，得到带有两种统计的新历史条目。

单路非定长运行省略迟到结果的逐帧记录。实际推理数仍取摘要的 `inference_count`。当到达至完成耗时的样本数不足时，`stages.arrival_to_detection` 仅描述可见样本，聚合检测分位数留空，门禁无法通过。定长计量会额外记录 `late_detection` 的到达时刻与完成时刻。开启限频的实验还需核对 `detect_rate_policy`，跨版本策略不一致时不给出同条件结论。单路 MJPEG 和多路文件都按首个候选源帧建立固定时间格，每个格最多选首帧，错过的时间格不补发。单路源时间允许最多提前 0.5 ms、上限为周期的 2%，兼顾同频微抖动。多路文件只容许 1 微秒时间戳舍入。多路文件在自然结束时还会补交最后一张已发布图像，策略记为 `media_time_bins_1us_eof_v1`。是否实际完成检测还取决于调度和队列。

`stages` 的延迟单位均为毫秒。[分布统计](../edgevision/measurements.py) 使用最近秩法，将排序后的第 `ceil(n × q / 100)` 个值作为 Pq。每个阶段前 65,536 个样本精确排序，超过后改用 0.1 ms 向上取整的有界直方图。超过 4096 ms 的样本计入 `overflow`，分位落在溢出桶时返回空。原生直方图另见各自的 `resolution_ms`、`quantile_resolution_ms` 或溢出信息。样本很少时 P99 可能就是最大值。

[共享原生直方图](../yolo_run/metrics/latency_histogram.h)在文件和 YUYV 阶段以 0.1 ms 为步长向上取整，上限 1,000 ms，只为有样本的阶段分配空间。均值和最大值使用原始时长。`timing` 中的 `p50_ms`、`p95_ms`、`p99_ms` 与各阶段的 `count` 一起阅读。文件推理的平均值包括实际调用，未做 LK 的模式不会产生光流阶段样本。单路 MJPEG、推流、多路视频采用 1 ms 桶，上限 4,095 ms。无有效样本或落在溢出桶的分位数为空，平均值与最大值是否可用另看样本数。各阶段的 P99 不能相加作为端到端 P99。

资源统计根据实际采样字段填写。进程 `cpu_percent` 由 CPU 时间除以墙钟得到，多线程可超过 100%。双路按相邻采样时刻的进程 CPU 时钟差值除以单调墙钟差值，再对窗口内各有效样本取算术平均。第一条不产生增量，旧版无进程 CPU 计数时留空。单路 MJPEG、文件和 YUYV 使用全程统计，单路启用 Trace 时还可在监控页查看分段值。`system_cpu_percent` 来自全机采样，两者不可互换。NPU 0/1/2 给出各自可用样本的算术平均，`sample_counts` 记录样本数。内存为峰值 RSS MiB，温度是指定采样来源的峰值，`thermal_sensor` 区分 SoC 传感器与旧日志的最高可读温区。采样峰值可能漏掉瞬时尖峰。

单路有 Trace 时按窗口取资源样本。关闭 Trace 时 JSONL 的 `resource` 无单调时钟，只统计全程并标为 `resource_scope=run`。双路全程 `cores` 是各核实际工作次数，`core_detections` 来自窗口内检测事件。线程 `sampled_threads` 的 CPU 增量只覆盖该线程首次和最后一次被采样之间，`sampled_queue_peaks` 是采样时刻的队列峰值。短程缺少有效样本时不能由推理次数反推负载。预热期、未入窗帧和排空阶段会让全程计数高于窗口计数。

### 双路身份关联延迟

双路事件中的 `timestamp_ms` 是源帧时钟，`detected_ms` 是检测完成时刻，关联事件中的 `completed_ms` 是 OSNet 完成时刻。原生批次结算使用的时刻可由 `timestamp_ms + association_age_ms` 还原。该时刻不包含日志落盘和浏览器更新。各阶段在 `metrics.stages` 中分别给出样本数、均值、P50、P95、P99 和最大值。

每路 `inferred` 和 `corrected` 只核对源时间落入计量窗口的检测事件。`association_events` 核对全程关联事件，包含预热与排空。两类事件的 `counted` 标记依据源帧时刻，关联延迟分布与 `association_methods` 只采用窗口内样本。旧版关联事件缺少这个标记时，读取器按文件头和源时间戳判断。若事件数量与原生摘要冲突，实验结果标为不完整，质量评分也会拒绝这份日志。

| 阶段 | 起点 | 终点 |
|---|---|---|
| `association_age` | 用于 ReID 的源帧 | 该次关联批次结算 |
| `detection_to_association` | 同一行人框检测完成 | 该框对应的批次结算 |
| `feature_to_association` | OSNet 特征完成 | 批次结算，旧记录缺少特征完成时刻时留空 |
| `first_assignment` | 该局部轨迹最早有局部 ID 的行人源帧 | 首次分配全局 ID |
| `detection_to_first_assignment` | 上述首帧检测完成 | 首次分配全局 ID |

关联通过相机、帧、检测框和局部 ID 回查，并核对源时间戳。首次分配按 `camera_id + local_id` 计一次，包含新建身份和接续已有身份。最先入镜的检测可能没有被选去提特征，因此首次分配耗时可能明显长于单个送入 OSNet 的框。只有获得全局 ID 的轨迹才有这个延迟，不能用低延迟推断关联召回率。

新日志的 `association_policy` 保留批次长度、最大等待和结算策略。当前 [FeatureBatches](../yolo_run/tracking/person_reid.cpp) 将源时刻划入 100 ms 批次。两路跟踪器均越过该批次且相关裁剪任务均已释放时可提前结算。否则按批次结束后 500 ms 的上限或收尾排空结算。调度和日志有额外开销，500 ms 不代表端到端延迟上限。旧版本没有该元数据时，不能只看耗时反推采用了哪个策略。

读取器最多保留最近 1024 条含局部行人的检测帧索引和 4096 个近期局部轨迹。缺少原始证据的关联记录在 `unmatched_associations`，不纳入框至关联耗时。首帧位于预热期或首次看到的分配已标记 `retained` 时，计入 `censored_assignments` 并跳过首次延迟。比较批次策略时同时核对样本数、关联质量和 EOF 排空影响。

## 逐帧 Trace 与旧实验

```bash
# RUN_ID 换成 lab run 返回的运行编号。
bash scripts/dev.sh lab trace "runs/$RUN_ID/output/trace"
bash scripts/dev.sh lab trace "runs/$RUN_ID/output/trace" --frame-id 18
bash scripts/dev.sh lab history --native-only --status completed --limit 10
bash scripts/dev.sh lab history --kind single-replay --set core_masks=1,2,4
bash scripts/dev.sh lab report "$RUN_ID"
bash scripts/dev.sh lab verify "$RUN_ID"

# 仅旧版已完成的原生 MJPEG 回放需要补索引
bash scripts/dev.sh lab verify "$RUN_ID" --index-frames
```

原生 MJPEG 实验的 `source-N.sha256` 按源帧顺序存放每帧 32 字节 SHA-256 摘要，重复使用同一输入路径时共享索引。索引本身的哈希等于指纹中的 `jpeg_sequence_sha256`。`--index-frames` 只会在原清单和全部 JPEG 仍匹配时创建缺失的索引，保留原记录与已存在的索引。旧程序或环境已改变时，命令仍会报告其他差异。文件图片和视频的复核缓存使用独立的 `review/frames.sha256`，帧从 0 编号。

[Trace 读取器](../edgevision/traces.py) 读取同一目录下的 `config.json` 和 `trace.bin`。文件头为 Y26TRACE v1，事件按 48 字节小端格式读取。以 `Capture` 事件为起点，将生产线程环形缓冲中交错的事件按时间合并，检查线程序号、各生产者丢失计数、区间配对、队列出入、池容量、租约代次和每个已采集帧的分支终态。进入编码队列的帧还需有编码结果或明确的丢弃事件。V4L2 包槽在出队前没有已确认的帧号，按驱动交接标记拆分归属。超过 1,024 帧的在途索引预算时优先结算终态已齐的帧，避免大量已丢弃的输入挤掉仍在等待 NPU 的帧。

- `Decode` 计成功取得 NV12 槽后到完成 MPP 调用与校验的区间，`Buffer search` 单列。旧版 Trace 的 Decode 还包含槽查找。不限速单路回放遇到解码池耗尽时，`Surface wait` 单独统计受阻帧的等待，`surface_wait_run` 包含整个运行期间的等待帧数、累计毫秒、单次上限及超时数。它与计量窗内的阶段分布不可直接相加。实摄和有节拍回放不等待空槽。
- `sequence_dropped` 汇总重复或倒退的原始驱动序号，`timestamp_dropped` 汇总异常时钟。`driver_sequence_gaps` 记录两次有效序号间跳过的数目，三项可能指向同一个采集问题。诊断时不能将它们直接相加当作帧损失。

- `frames` 默认展示前 32 个采集帧，指定 `--frame-id` 后只保留该帧的时间线。原生 `frame_id` 从 1 开始，与可能从 0 开始的 `source_sequence` 不同。各阶段 `start_ms` 是相对该帧采集时刻的偏移，`terminal_ms` 是最后一个已结算分支的时间。
- `threads` 记录 Worker 任务、等待和核掩码。忙碌比例只针对有配对的任务与等待区间。`queues`、`pools` 保存峰值、结尾深度和最多 256 个抽样变化点。保留首尾与各分段按事件顺序的最低和最高值，避免单槽入队与出队被等步长抽样成恒定满载。峰值使用全部变化事件。
- 读取器限制重排前瞻 4096 条和在途帧时钟 1024 个。序号缺口、重排越界、未归还租约、未完成分支、截断或缺少结束信息会报告 `diagnostics`。出现诊断时 Trace 子命令返回非零，应先核查记录完整性。
- Trace 的采集打点与 JSONL `arrival_ms` 在不同语句执行。若边界帧归属不同会告警，业务统计采用 JSONL 时钟，详细 Trace 保留原始口径。

有本地归档时，以下命令只访问已存在文件。

```bash
bash scripts/dev.sh lab history --include-csv --status historical
bash scripts/dev.sh lab report legacy-dual-handoff
bash scripts/dev.sh lab csv test/results/imports/csv/camera_stages.csv
bash scripts/dev.sh lab trace test/fixtures/trace --frame-id 9
```

自动发现的可选归档放在 `test/results/imports/dual/<实验名>/` 和 `test/results/imports/csv/`，默认没有预置历史结果。旧版缺少配对统计时，只能查检测、关联日志和已知素材。CSV 可读取 `camera_stages.csv`、`comparison_metrics.csv`、`soak_minutes.csv` 三种表头，保留原始行、来源路径和行号。纯历史查询不改写这些文件。

要登记其他原生结果，可把指标导入独立实验根目录。导入记录不会复制录像、暴露任意文件给 Web 或升级成新测结果。单路支持目录中的 `events.jsonl`、`business.jsonl` 和与 Trace 目录同名的相邻 `.jsonl` 或 `-business.jsonl`。原生日志和 Trace 目录名称不同时，优先指定 Trace 目录，读取器只用配置里的文件名查找相邻日志。旧实验的 `trace_enabled=false` 配置会跳过占位二进制。

单路 MJPEG 的 `camera_live` 文件头会记录 `warmup_seconds`、`benchmark_seconds` 和 `detect_fps`。导入时核对文件头、手动参数和 Trace 配置中的 `arguments` 与 `benchmark`。若 Trace 和 JSONL 都保存了 `capture_origin_ms`、`capture_last_ms` 或 `window_inputs`，同名值也须一致。旧日志仍可读取。若全程有效包数和 `window_inputs` 不同，却没有计量时长，导入会拒绝把全程推理数除以窗口帧数。此时优先导入配套的 Trace 目录。只有孤立 JSONL 且确知原始窗口时，才手工补 `--set warmup_seconds=...`、`--set benchmark_seconds=...`。定长采集在窗口外首个包提交后停止，若后续还有别的采集包，请复核预热和计量参数。先前已提交的推理可以在窗口结束后完成。

```bash
bash scripts/dev.sh lab --runs /tmp/vision-history import \
  /data/results/single --kind single-replay
bash scripts/dev.sh lab --runs /tmp/vision-history import \
  /data/results/dual --kind dual-replay
bash scripts/dev.sh lab --runs /tmp/vision-history import /data/results/image.jsonl --kind image
```

### 复用一段录像做长测

已导入的短片若要延长为 30 FPS 的循环压力输入，可用 `/usr/bin/python3 -B test/tools/trace/benchmark.py "$out" --prepare-only --groups E10 --modes paced --fixture "$manifest"`，再将 `$out/input/manifest.jsonl` 用作长测清单。帧序号与时间戳连续，图像按已知视频顺序重复。详见[原片准备和同源回放](validation.md#连续十分钟回放)。原始时钟、轨迹边界和真实身份交接应另行核验。

## 长测分段

```bash
# 两路回放都须长于 610 秒
bash scripts/dev.sh lab batch dual-soak --input "$REPLAY_A" --input "$REPLAY_B"
# 单路需独占现场设备，使用两个单核 Context、FIFO 包队列、A76 亲和性和每秒一次 Trace 资源采样
bash scripts/dev.sh lab batch single-soak --input "$CAM_A"
# 使用某一次运行的 run_id
bash scripts/dev.sh lab intervals "$RUN_ID" --seconds 60
```

[分段工具](../edgevision/intervals.py)读取已完成且计量窗口完整的 MJPEG 运行。`--seconds` 取正整数，最多 1,440 段。预热后按半开区间切分，尾段按实际秒数算帧率。单路按到达时间，双路按源帧时间，保留各通道实检数。每段的 P50、P95 和 P99 直接从对应事件计算。检测结束即使跨过分界，仍归入原始帧所在的区间。没有检测的段保留零帧和空延迟。

工具先核对窗口计数与记录的预测摘要。采样文件带 `samples_sha256` 时按同一窗口提取 NPU、整机 CPU、RSS、SoC 温度和可用的双路队列峰值。资源归属取实际采样时刻，短时波动可能落在采样间隔内。旧记录若没有采样摘要或原运行未开启采样，分段资源留空。日志被改写则报错。该命令在原生程序结束后执行，工作台实时监控另读采样尾部。

## 批次统计

完成 `lab batch` 后取输出的 `batch` 编号。也可在工作台的“批量实验 → 最近批次”中打开，再点“批次统计”。

```bash
bash scripts/dev.sh lab summarize "$BATCH_ID"
```

- 核对批次计划中的每个运行编号、结束状态、起止时间、参数和计量摘要，检查窗口完整、无重叠、输入有相同内容指纹、系统环境与原生程序一致。若某次实验失败或中断，不能悄悄排除该次后汇总。实摄或混合定速与不限速的批次请使用 `report`、`compare` 查阅单次原值。
- 以全部运行参数分组，`groups[].params` 只列组间变化的参数。相同参数组的模型与配置文件须保持相同哈希。`runs` 按执行顺序列出参与的运行编号，`passed` 为通过原生目标的次数，缺测时为 `null`。目标未通过的完整观测仍参与计算。
- `metrics` 只保留各次都有的可比指标。每个值分别给出中位数与真实最小、最大值。比如 `detection_p99_ms.median` 是各轮检测 P99 的中位数。要算合并帧分布的 P99，需要回到每一帧的原始延迟。单次运行的三项数值相同，不能据此判断波动。
- 后续用 `evaluate` 增加的检测、局部跟踪、全局身份评分也可参与统计。同一模式要在所有轮次都具备唯一且条件一致的评分和已核验的预测哈希。模式缺失、存在多个阈值或通道时省略该模式，使用 `compare` 查阅具体对应项。

## 回归与精度

```bash
bash scripts/dev.sh lab compare "$BASE" "$CANDIDATE"
bash scripts/dev.sh lab compare "$BASE" "$CANDIDATE" --fail-on-regression \
  --fps-loss 5 --p99-rise 10 --coverage-loss 1
bash scripts/dev.sh lab export "$BASE" "$CANDIDATE" --format csv --output /tmp/vision-runs.csv
bash scripts/dev.sh lab export "$BASE" "$CANDIDATE" --format md --output /tmp/vision-runs.md
bash scripts/dev.sh lab export "$BASE" "$CANDIDATE" --format json
```

`compare` 接受 2–16 个不同编号，第一个是基线。输出参数变化、资产哈希变化、数值差和相对基线的百分比变化。`deltas[].channels` 分通道列出差值，`deltas[].stages` 给出同名阶段的均值及分位数变化。基线为零时相对值留空。输入内容、计时方式、预热和窗口、环境、运行状态不匹配时 `comparable=false`。实摄因输入不可逐帧复现，只观察趋势。即使可横向观察，改变模型、预处理或线程策略的实验也不应拿来做同条件回归。

`--fail-on-regression` 要求参数完全相同，除二进制本身外资产内容不变。默认吞吐下降允许 5%，检测 P99 上升允许 10%，覆盖率损失允许 1 个百分点。多路同时检查总值和每个通道，避免一路加速掩盖另一路退化。等于阈值时通过，比较时容许浮点舍入误差。所需指标缺失或用于相对变化的基准值为零时，门禁失败。模型基准只核对 `model_fps`。单图与缺少尾延迟的文件视频应审阅实际给出的处理耗时和精度。门禁是两次记录的确定性比较，未对温度、背景负载和随机波动作统计推断。正式结论应重复测量，保留每轮值和波动范围。

`verify` 按当前版本重新解析并校验输入、模型、程序和环境指纹。新实验完成后还为每份预测日志记录 `prediction_sha256`，MJPEG 程序生成采样时还记录 `samples_sha256`。`verify` 会复核这些文件。模型基准没有预测日志。上述检查不能证明现场光照、实际芯片频率或传感器时序相同。导出默认写标准输出，指定 `--output` 只创建新文件。JSON 保留完整结构，CSV 为逐次标量及评分摘要，Markdown 汇总主要帧率和阶段延迟。

有源帧标注时，可用 [评分器](../edgevision/quality.py) 和 [标注、事件读取器](../edgevision/quality_io.py) 做独立评估。

```bash
# 仅适用于板端保留的 BDD 评估包与同源交通模型。此处需要对整段视频推理。
bash scripts/dev.sh lab run video --set detect_fps=0 --set video_tracking=false \
  --set video_model_async=false --set conf_threshold=0.001
bash scripts/dev.sh lab evaluate "$VIDEO_RUN" \
  --truth test/rknn_video_compare_20261018_002d290d --mode detection --candidate-floor 0.001

# 同一 BDD 源视频的跟踪实验须开启 video_tracking。已有运行只需执行评分命令。
bash scripts/dev.sh lab evaluate "$TRACK_RUN" \
  --truth test/rknn_video_compare_20261018_002d290d --mode tracking --confidence 0.25 --iou 0.5

# 以下路径需换成实际标注文件。多路文件须用 --channel 选择单条结果。
bash scripts/dev.sh lab evaluate "$TRACK_RUN" --truth /data/track-truth.json --mode tracking
bash scripts/dev.sh lab evaluate "$DUAL_RUN" --truth /data/person-truth.json --mode global
bash scripts/dev.sh lab evaluate "$MULTI_RUN" --truth /data/camera0.json --mode tracking --channel 0
```

- 评估前校对类别映射、源序号、方向和裁切。[标注来源与坐标规则](models.md#用原始帧序号验证检测跟踪和交接)说明如何为自有素材记录 `source_sha256`。新导入的回放按 `content_xywh` 自动去除补边。只有整幅拉伸可使用 `--stretch`。默认缺少标注帧即报错，显式 `--allow-missing` 将缺失预测计为空，无法覆盖异常退出或帧数矛盾。
- 检测评估在指定置信度和 IoU 下给出精确率、召回率和 F1。AP 需要记录时就保留不高于 0.001 的候选分数，且显式声明 `--candidate-floor`。E2E 图内 Top-K 限制仍存在。
- 跟踪模式关注 IDF1、MOTA、切换、碎片和最长连续缺失。全局模式需要两台以上相机的行人标注且类别编号为 0，以原始检测索引连接延迟到达的 ReID 事件。交接、交汇、遮挡、丢失重现与不同人误合并宜分别标明同人正例和异人反例。没有标注只能检查事件、时序与轨迹一致性。
- 旧视频日志中 LK 外推和异步校正的轨迹可能越过画面边界。跟踪评分仅对 `frame.tracks` 中带有效 `track_id` 的预测框取画面内的可见部分，随后再反解防抖和缩放。部分可见的框计入 `input.clipped_track_boxes`。完全不可见的框计入 `input.invisible_track_boxes` 并跳过，原帧仍参与评估，未匹配的可见真值仍计漏跟。两个计数都按标注时刻、在类别和置信度筛选前统计，不能直接当作整段视频的越界总数。真值、原始检测和双路检测关联框仍须严格在图内。无效坐标或非正宽高始终报错。
- 每次 `evaluate` 向 `quality/` 追加内容可校验的独立评分，保留原始计量报告。每次运行最多 64 份不同评分。随后 `report` 与 `export` 会读取这些摘要。`compare` 要求两次运行的源输入指纹相同、评分各自绑定到运行结束时的预测哈希，且真值哈希、模式、阈值、通道、缺帧处理和坐标变换均一致并唯一匹配。旧运行没有记录预测哈希时可单独查看评分，`prediction_verified=false`，不输出精度差值。

## 发布批次证据

`lab batch` 执行期间更新 `runs/_batches/<batch>.json`。也可将命令的标准输出重定向到新文件。要生成便于公开的结果表，请选择已经结束的批次，使用[证据导出程序](../test/tools/matrix_evidence.py)。

```bash
/usr/bin/python3 -B -m test.tools.matrix_evidence \
  "runs/_batches/$BATCH_A.json" "runs/_batches/$BATCH_B.json" --output /tmp/vision-batches.csv
```

每个已执行测试一行，未执行项可从计划数和执行数之差识别。程序对照登记矩阵、批次快照和现存报告，保留失败、部分完成和缺测项，拒绝参数或摘要矛盾。`repeat` 和 `index` 从 1 开始，覆盖率为 0 到 1 的比例，阶段耗时为毫秒。`params`、`channels`、`stages`、`environment`、`inputs`、`assets_sha256`、`prediction_sha256` 和 `quality` 等列为 JSON。保留指纹和数值，剔除私有路径、原始日志及自由文本。发布前仍须检查所选实验和数值是否获准公开。

## 建议验收顺序

1. 执行 `/usr/bin/python3 -B -m unittest discover -s test/python -t . -p 'test_experiments*.py'`，检查输入拒绝、超时、取消、分段重试、半开窗口、Trace 租约、历史导入和回归逻辑。协议夹具只验证实现，不产生性能结论。
2. 用同一视频两路回放检查时间戳配对和各核计数。再用延时导入的两路素材观察超差、超时与 EOF 丢弃原因。对比打开 Web、ReID 和本机预览前后的资源、延迟和覆盖率。
3. 用交接夹具或带标注的实际双路素材定位关联事件。在 `events.jsonl` 以 `camera_id + frame_id + det_id` 回查源框，核对 `local_id`、`global_id`、`method`、`similarity` 和关联延迟。带真值时另做全局评分。
4. 在独立实摄环境执行双路定长测试和长测。记录摄像头型号、USB 拓扑、照明、同步方式、温度和背景任务。在可控条件下验证单路暂时断流、重连、停止与退出，分别保留每段记录。没有真实断流就只报告重试逻辑测试。
5. 对相同构建条件、同一个输入与同一窗口重复采样，用 `compare` 审阅参数差异和门禁结果。原始日志、指纹、回归输出与精度评分一起归档，分别标明实摄、离线回放、纯模型与历史记录。
