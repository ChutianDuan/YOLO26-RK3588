# RK3588 原生视觉流水线

本目录包含五个原生应用、独立模型基准以及共享的采集、媒体、推理、跟踪和指标代码。日常运行由[平台入口](../README.md)选择场景。直接调用原生程序适合调试硬件、核对原始事件和检查退出流程。第一次读源码时可沿[学习路线](../学习路线.md)追一帧图像，再对照[架构与线程时序](../handbook/architecture.md)核查租约和队列。

## 构建和入口

在仓库根目录执行。`build` 使用[原生预设](CMakePresets.json)和系统 GCC、OpenCV、libstdc++，以 C++17 和 Ninja 并发 4 构建。SDK 由 `Rockchip::RKNN`、`Rockchip::RGA`、`Rockchip::MPP` 统一提供。依赖和环境见[开发环境](../环境配置.md)。

```bash
bash scripts/dev.sh build
bash scripts/dev.sh check
bash scripts/dev.sh models verify
bash scripts/dev.sh lab list
bin=yolo_run/build-rk3588
for name in yolo_run camera_run camera_live camera_multi_live yolo_multi dual_inference_bench; do
  env -u LD_LIBRARY_PATH -u LD_PRELOAD "$bin/$name" --help
done
```

`check` 与 `test` 都执行[统一测试](../test/README.md)，同一轮增量构建可同时用于原生推理与 CTest。硬件用例按标签单独运行。要启动 Web 工作台，在交互终端执行 `bash scripts/dev.sh web`，按终端显示的本机地址访问。浏览器只读查看可用 `--read-only`。命令行参数、更换输入、批量运行及报告比较见[实验手册](../handbook/experiments.md)。

| 程序 | 原生默认配置与行为 | 代码和文档 |
|---|---|---|
| `yolo_run` | [config.yaml](config.yaml)，交通 800×608、10 类 FP16。单图直接检测，视频默认目标检测频率 4 FPS，异步推理配合 LK 与 ByteTrack | [文件入口](main.cpp) · [视频](video/video_inference.cpp) |
| `camera_run` | 不传 `--config` 时使用交通 INT8。YUYV 800×600、请求 15 FPS、DMA-BUF、逐帧检测 | [采集实现](camera/single/v4l2_camera.cpp) · [断流处理和故障注入](deploy/YUYV_CAPTURE.md) |
| `camera_live` | 不传 `--config` 时使用交通 INT8。[camera_live.json](config/camera_live.json) 选择三个独立单核 Context。MJPEG 经 MPP 解码，防抖和本地预览默认开，推流和 Web 帧输出默认关 | [实时流水线](camera/single/live_pipeline.cpp) |
| `camera_multi_live` | 两路 USB MJPEG 或按时间戳回放。COCO640 split INT8、OSNet FP16、共享调度、ReID 开，本地预览和 Web 帧输出默认关 | [双摄部署](deploy/DUAL_CAMERA.md) |
| `yolo_multi` | [video_multi.yaml](config/video_multi.yaml)，交通 INT8，1～4 路文件、三个单核 Worker、每路至多一个在途任务 | [多路运行与验证](video/MULTI_VIDEO.md) |
| `dual_inference_bench` | 独立基准。默认 COCO640 split INT8，也可用 `--config` 指定交通 800×608 split 配置，`--model` 可覆盖配置内的权重。三个单核 Context，预先准备 RGB，计入输入绑定、推理、取输出和 CPU 后处理 | [测试入口](../test/tools/dual_inference_bench.cpp) |

实验场景可能显式覆盖原生默认值。例如 `lab` 的单路 MJPEG 场景默认选 COCO640 INT8 并关闭本地预览，`dual-handoff` 打开 Web 帧发布。执行 `bash scripts/dev.sh lab plan 场景名` 查看实际命令和资源清单。计划不会启动硬件。

### 场景参数与原生参数如何对应

[场景定义](../configs/scenarios/catalog.json)给出默认输入和特定覆盖项。[参数解析器](../edgevision/scenarios.py)验证模型族、输入数量和参数组合，再构造原生命令。下表中的参数按行对应。

| 用途 | `bash scripts/dev.sh lab run` 后的参数 | 原生程序的参数 |
|---|---|---|
| 两台摄像头 | `dual-camera --input "$cam0" --input "$cam1"` | `camera_multi_live --device "$cam0" --device "$cam1"` |
| 两份 MJPEG 清单 | `dual-replay --input "$a" --input "$b"` | `camera_multi_live --replay "$a" --replay "$b"` |
| 双路独占调度 | `--set schedule=dedicated --set reid=false` | `--schedule dedicated --reid off` |
| 单路三个 Context | `--set core_masks=1,2,4` | `camera_live --core-masks 1,2,4` |
| 单路按 Runtime 默认核调度 | `--set core_masks=default` | `camera_live --npu-mode default` |
| 开启 JPEG 发布 | `--set web_fps=8` | `--web-fps 8` |
| 文件逐帧 ByteTrack | `video --set detect_fps=0 --set video_flow=false` | 设置 `video_detect_fps: 0` 和 `video_flow: false`，保持 `video_tracking: true` |
| 文件视频逐帧纯检测 | `video --set detect_fps=0 --set video_tracking=false` | `yolo_run --config FILE`，在配置中设置 `video_detect_fps: 0` 和 `video_tracking: false` |

表中只列变化部分。场景执行器按运行编号创建目录，记录模型与输入指纹并汇总结果。原生单图、文件视频、YUYV 和单路 MJPEG 用 `--output` 指定 JSONL 文件。双路和多视频用 `--output-dir` 指定尚不存在的目录。模型基准直接接收图片、测量秒数和结果路径三个位置参数。手动执行原生命令时需要自行避免与实验队列争用 NPU 和摄像头。

## 模型和纯检测

`--model` 优先于配置文件中的模型路径。配置文件里的路径相对配置文件所在目录解析，CLI 路径相对当前工作目录。实验入口的 `--set model=...` 接收[登记表](../configs/models/registry.json)中的 ID，原生 `--model` 接收 RKNN 文件路径。切换模型族时要同时匹配输入尺寸、类别顺序和输出接口。`output_interface` 选择模型后处理，`--npu-mode` 选择单路 MJPEG 的核调度，两处的 `split` 含义不同。

- `output_interface: split` 为默认值。COCO split 使用 [camera_coco640.yaml](config/camera_coco640.yaml)，CPU 对两个已解码输出执行两阶段 Top-K。该配置文件本身指向 FP16。[双路入口](camera/dual/dual_live_main.cpp)默认读取其几何与标签，默认权重为 COCO640 split INT8。可用 `--config` 显式指定匹配的 COCO640 split 配置，用 `--model` 切换同族权重。
- `output_interface: e2e` 使用 [coco_e2e.yaml](../configs/models/coco_e2e.yaml)，支持图片、视频和单路 MJPEG 的实验场景。模型内置 Top-K，[独立解码器](model/yolo_postprocess.cpp)校验单个 FP16 `output0 [1,300,6]`，按 `xyxy`、分数和类别还原目标。该接口要求 letterbox。详情见[板端模型实测和质量评估](../handbook/models.md)。
- 双路的 `--osnet-model` 指定 [OSNet x0.25](../yolo_model_rknn/osnet_x0_25/README.md) 行人特征模型。输入为 128×256 RGB，输出 512 维。默认 FP16，切换 INT8 时按输出张量的仿射量化参数处理。关闭 ReID 后保留本路 ByteTrack。
- 文件视频配置 `video_tracking: false` 时，必须同时设 `video_detect_fps: 0`。所有解码帧同步做检测，跳过 LK、ByteTrack 和异步预测。设置 `video_detect_fps: 0` 且保留跟踪，则默认执行 LK 辅助跟踪。设置 `video_flow: false` 时要求逐帧检测，仅以检测框校正 ByteTrack。用于导出低阈值候选的[交通评测配置](../configs/models/traffic_eval.yaml)将分数下限设为 0.001。

```bash
# SDK 示例图及独立输出目录
img=/opt/rockchip/src/rknn_model_zoo/examples/yolo26/model/bus.jpg
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/yolo_run \
  --config configs/models/coco_e2e.yaml --input "$img" \
  --output "$out/bus.jsonl" --annotated "$out/bus.jpg"

# 统一场景入口。将视频路径替换为自己的本地文件
bash scripts/dev.sh lab run image --input "$img" --set model=yolo26s_coco_e2e_fp16
bash scripts/dev.sh lab run video --input /data/traffic.mov --set detect_fps=0 --set video_tracking=false
```

文件视频按帧号与标称 FPS 推算时间戳。可变帧率视频的原始 PTS 可能与此不同。读取结束后，检查 JSONL 最后一条 `summary` 的 `frame_count` 和 `advertised_frames`。实读帧数与容器报告不符时，原生入口保留结果、返回 0，并记录 `status=partial` 和 `stop_reason=frame_count_mismatch`。容器报告也可能是估算值，单凭不一致无法确认损坏。容器未提供可用帧数时 `advertised_frames=null`，此时仅凭 OpenCV 读到 EOF 无法排除中途截断。完整性回归见[视频检测用例](../test/cpp/video_detection_test.cpp)。

## 单路与双路画面

### 单路采样与计量

原生 `camera_live` 无桌面运行时需要 `--preview off`。默认平移防抖裁剪 720×540 并映射到 800×600。检测和轨迹使用防抖画布坐标，JSONL schema v2 保存逐帧 ROI。可用 `--stabilize off` 关闭或 `--stabilize-alpha 0.15` 调整平滑系数。见[防抖说明](deploy/STABILIZATION.md)。双路使用原图坐标。

`camera_live --detect-fps 0` 不限制提交频率。正值以第一张成功解码帧的源时间为起点，[每个采样周期选择第一帧](camera/common/frame_sampler.h)，边界允许提前最多 0.5 ms 且不超过周期的 2%，错过的周期不补发。元数据 `detect_rate_policy` 记录 `unlimited` 或 `source_time_bins_jitter_v2`。该选项控制检测请求，实际推理帧数还受队列替换和硬件负载影响。

`camera_live --benchmark-seconds N` 从首包到达时刻加上预热时长开始计量。窗口左闭右开，正常运行保留首个到达窗口终点或其后的边界帧，排空队列后再汇总。若一直等不到该帧，主循环在终点后给回放 1 秒、实摄 3.5 秒宽限，实摄优先报告三次轮询超时。超限后只打断下一包等待，已提交任务照常排空，摘要写入 `status=partial`、`stop_reason=capture_deadline`。`capture_last_ms` 保留实际最后到达时刻。未设定时长的回放继续读到 EOF。

### 采集时钟与退出检查

单、双路 MJPEG 实摄的 `source.observed_source_fps` 使用首末有效采集时间戳及其对应的出队与驱动缺序增量。首尾无效包不参与估计，区间内坏包和缺序仍占源帧周期。回放只计已交付包，按清单源时间计算。实验窗口内的采集、检测和输出速率另见[实验口径](../handbook/experiments.md)。

检查采集时钟和异常截止时，先运行 CPU 用例。在板端可选用至少三帧的已有夹具。后一个用例会调用 MPP、RGA 与 RKNN，在临时清单中将第三帧推迟一小时，核对前两帧排空及提前退出标记，不能用于性能评测。

```bash
ctest --test-dir yolo_run/build-rk3588 -R '^source_timing$' --output-on-failure
env -u LD_LIBRARY_PATH -u LD_PRELOAD YOLO_TEST_MJPEG=/data/cam0/manifest.jsonl \
  ctest --test-dir yolo_run/build-rk3588 -R '^replay_deadline$' -V --output-on-failure
```

### 双路检测与身份交接

两路 MKV、MP4 等文件需先按[媒体导入方法](../handbook/experiments.md)转换为 800×600 MJPEG 回放清单。两台 USB 设备应选择各自的采集节点，避免使用元数据节点。输入顺序决定 `camera_id`。下例两次运行各用一个全新结果目录，回放运行至 EOF，实摄预热 2 秒再计量 10 秒。运行前分别替换清单与设备路径。

```bash
a=/data/cam0/manifest.jsonl
b=/data/cam1/manifest.jsonl
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/camera_multi_live \
  --replay "$a" --replay "$b" --output-dir "$out/replay" \
  --schedule shared --reid on --preview off --web-fps 8 --benchmark-seconds 0
cat "$out/replay/summary.json"
```

```bash
cam0=/dev/video0
cam1=/dev/video2
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/camera_multi_live \
  --device "$cam0" --device "$cam1" --output-dir "$out/live" \
  --schedule shared --reid on --sync-tolerance-ms 20 \
  --warmup-seconds 2 --benchmark-seconds 10 --preview off --web-fps 0
```

[双路调度](npu/dual_npu.cpp)在 `shared` 下使用三个单核 YOLO Context，Core 2 的线程还执行独立 OSNet Context。选择 `dedicated` 时由 Core 0、1 各负责一路 YOLO，启用 ReID 时由 Core 2 执行 OSNet。每路只有一个待检槽，最多两个已派发未校正任务。检测可乱序完成，校正按路内 `dispatch_order` 进行。

- `events.jsonl` 中的 `pair_id` 连接一对来源。默认配对容差为 20 ms。配对以后仍可能单侧丢帧，需分别检查两路的 `inferred` 和 `corrected`。
- 按 `(camera_id, frame_id, det_id)` 将 `association` 连接到真实行人检测。先核实同一路 `local_id`，再按 `global_id` 查看跨镜观测。异步关联可能提前写入，行序不能当作关联依据。
- `samples.jsonl` 记录资源、队列、线程和核任务计数。打开 `summary.json` 先看 `status`、`stop_reason`、`full_window` 和 `event_log_dropped`，再读各路检测覆盖率、时延和配对偏差。短回放适合追事件，达到稳定性能还需固定计量窗和多轮复测。

### Web 发布与独立回放

`camera_live` 和 `camera_multi_live` 的 `--web-fps 0` 关闭 JPEG 发布，1～30 按源时间限频。启用后每路增加两个压缩包槽。独立线程复制压缩数据并释放源租约，写入输出目录下全新的 `frames/`。双路只发布完整帧对，`latest.json` 标记已提交画面。[帧缓存](camera/common/web_frames.cpp)保留最多 120 组、最多 128 MiB 的 JPEG。双路开启发布时，`frames/pairs.jsonl` 索引全部匹配对，限频或缓存淘汰后可能只保留索引。双路本地预览关闭时原生 `output_fps` 可为零，`web.output_fps` 另计实际发布的帧对。浏览器刷新率、JPEG 发布速率、检测速率与采集帧率应分别查看。需要 H.264/MPEG-TS 和 MediaMTX 时参考[推流部署](deploy/STREAMING.md)与[COCO640 监控](deploy/COCO640.md)。

```bash
# 板端已具备本地交接夹具时可运行。另开终端启动 Web 即可浏览实验
bash scripts/dev.sh lab plan dual-handoff
bash scripts/dev.sh lab run dual-handoff --set web_fps=8

# 独立单路 MJPEG 回放，将路径替换为自己的清单
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/camera_live \
  --replay /data/cam0/manifest.jsonl --preview off --web-fps 8 \
  --output "$out/events.jsonl"
```

直接运行原生程序只写指定目录。需要让工作台自动发现和管理实验时，优先使用 `lab run` 或工作台启动任务。既有原生输出可用 `lab import` 索引指标。可读媒体来源、回放权限和远程访问见[工作台手册](../handbook/workbench.md)。

## DMA 与线程阅读入口

| 职责 | 实现与所有权 |
|---|---|
| 分配与 CPU 访问 | [DmaBuffer / CpuAccess](image/dma_buffer.h)、[实现](image/dma_buffer.cpp) 负责 DMA Heap、mmap、RGA handle 和 CPU START/END。缓存同步不代替设备完成等待 |
| 当前帧占用 | [TensorInput](model/inference_types.h) 的 `owner` 持有 [FrameLease](image/frame_lease.h)。Worker 独占的预处理器用 `weak_ptr` 观察租约是否结束。`dma.allocation` 使分配和长期注册可以跨帧存活 |
| 跨线程复用 | [ReusableSlot](image/reusable_slot.h) 用最后一份读租约释放时的 release 和下次写入前的 acquire 同步压缩包、解码面、ReID 裁剪和多路 BGR 槽 |
| MJPEG 压缩包 | [live_media](camera/common/live_media.cpp) 的单路采集默认有 4 个 V4L2 排队槽和 8 块输入 DMA-BUF，单路回放默认 4 槽。双路每路实摄 10 槽含 4 个排队槽，回放 6 槽。上述数字均未计入可选的 Web 额外槽 |
| MPP FD 注册 | [MppDmaBuffer](image/mpp_dma_buffer.h) 管理注册，先归还注册对象，再释放分配引用。仅在媒体 Target 编译 |
| RGA → RKNN | [预处理](image/image_processing.cpp)同步写独立 RGB 并发布输入。[引擎](model/yolo_engine.cpp)分别持有注册缓存与在途输入。`camera_live --cpu-copy on` 为诊断对照，复制可见 RGB 后使用 `rknn_inputs_set` |
| 防抖 ROI | [FrameStabilizer](video/frame_stabilizer.cpp)复用两槽小图灰度缓冲，CPU 估计背景运动。[单路流水线](camera/single/live_pipeline.cpp)在分流前固定本帧 ROI |
| 双路推理 | [配对器](camera/dual/frame_pairer.h)、[调度器](npu/dual_scheduler.h)、[双路主链](camera/dual/dual_live.cpp)与[行人关联](tracking/person_reid.cpp)按源帧和时间戳交接 |

`Renderer` 的 Mat 是借用视图，CPU 使用必须在 `finish()` 前完成。源 NV12 的最后消费者归还后可复用，此时 NPU 可继续读取独立 RGB。双路开启 ReID 时，源图还会随校正结果交给行人裁剪分支。只有完成同帧裁剪或放弃该任务，相关租约才会归还。文件 BGR 上传、CPU 画框、LK、防抖、ReID 裁剪、Web JPEG 和编码路径仍有 CPU 访问，不能宣称端到端零拷贝。

## 既有测量边界

[原单路调度选择记录](config/camera_live.json)中，交通 INT8 的 900 帧定速回放校正年龄 P95 分别为 default 105 ms、all 136 ms、split 73 ms。该记录说明保留原生默认值的依据。不同模型、相机、队列、负载和 Web 设置需要独立复测。当前版本的验收范围与结果见[项目 README](../README.md)。
