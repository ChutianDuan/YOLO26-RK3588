# VisionTrack 技术文档

[项目入口](../README.md) · [运行与部署](../handbook/README.md) · [实验与回归](../test/README.md) · [测试分析](../test/analysis/README.md)

查一帧为何迟到，先用下表找到程序和输出文件，再按源帧查队列、缓冲区和校正事件。想先运行示例，可从[板端环境](../环境配置.md)和[原生命令](../handbook/native.md)开始。

<a id="architecture"></a>

## 从场景找到原生入口

[场景目录](../configs/scenarios/catalog.json)指定实验默认值。[解析器](../edgevision/scenarios.py)合并输入、模型和参数，[执行器](../edgevision/experiments.py)保存指纹、实际命令、退出状态与测量结果。CLI 与 Web 共用这条路径。直接执行 [CMake 构建的程序](../yolo_run/CMakeLists.txt)时使用原生默认值，尤其要核对模型、预览、Trace、时长和输出开关。

| 场景 | 程序与处理路径 | 从哪里核对结果 |
|---|---|---|
| `image`、`video` | [yolo_run](../yolo_run/main.cpp) 读取图片或一段视频。文件默认交通 FP16，异步模式下检测结果可晚于当前画面 | JSONL 中的源帧、检测和轨迹，[单文件时序](video.md#单文件怎样使用迟到的检测) |
| `camera-yuyv` | [camera_run](../yolo_run/camera/single/main.cpp) 直接处理 YUYV，单 Context 同步推理 | `camera`、`frame`、`resource` 和 `summary`，先查[采集协商](../yolo_run/deploy/YUYV_CAPTURE.md) |
| `single-camera`、`single-replay` | [camera_live](../yolo_run/camera/single/live_main.cpp) 处理 V4L2 MJPEG 或 JPEG 清单。直接启动默认交通 INT8，场景默认 COCO640 INT8 | 业务 JSONL 中的 `detection`、`frame`、计量期的 `late_detection` 与可选 [Trace](camera.md#从真实-trace-复查快照) |
| `dual-camera`、`dual-replay`、`dual-handoff` | [camera_multi_live](../yolo_run/camera/dual/dual_live_main.cpp) 按时间配对，分别解码，共享 NPU，各路独立跟踪并异步关联行人 | `events.jsonl`、`samples.jsonl`、`summary.json`，[源时间与全局 ID](camera.md#双路如何从帧对追到全局身份) |
| `multi-video` | [yolo_multi](../yolo_run/video/multi_main.cpp) 按媒体时钟调度 1～4 路文件，OpenCV 软解或指定 MPP 硬解 | 根目录的 `metadata.json`、`resources.jsonl`、`summary.json` 以及各 `stream_N` 的结果、摘要和可选录像，[多路时序](video.md#多路文件由谁更新轨迹) |
| `model-bench` | [dual_inference_bench](../test/tools/dual_inference_bench.cpp) 重复处理准备好的 RGB，三份单核 Context | 三核帧数、模型 FPS 和各阶段耗时。设备与整条视频链路的速率另测，见 [PTQ 协议](../handbook/validation.md#ptq-吞吐的独立重测) |

`edge_model_probe` 是独立的[张量探针](../test/tools/model_probe.cpp)。修改模型时先查[模型登记表](../configs/models/registry.json)和[输入输出契约](../handbook/models.md)。训练、导出及转换在开发主机完成。板端检查颜色、letterbox、量化参数、布局和输出语义，分别走双输出 split 或已支持的单输出 E2E 路径。双路入口对 COCO 类别、尺寸与 split 有额外约束。

<a id="memory"></a>
<a id="data-relationships"></a>

## 从一帧找到所有权

| 要解决的问题 | 对照源码和证据 |
|---|---|
| 设备序号连续，检测却少了几帧 | [相机流水线](camera.md)按采集、配对、解码、派发、校正和展示分别记账。先查[等待与替换发生在哪一层](camera.md#从等待位置定位丢帧) |
| 槽位已归还，原来的画面是否还能读 | [DMA-BUF](buffers.md)逐段追踪驱动槽、压缩包、MPP 解码面、RGB 目标、RKNN 注册和编码输出。设备完成与最后一份租约都要核对 |
| 画面仍在输出，旧框来自哪次检测 | [单路快照](camera.md#单路如何在检测未返回时画框)按源时间预测。[文件视频](video.md)区分单文件的 LK 校正、多路的 Kalman 预测与重复源图 |
| 采集、推理和编码看似很快，预览仍卡顿 | [采集到显示](../handbook/architecture.md)区分本地预览、Web 的限频 JPEG、[单路 H.264 发布](../yolo_run/deploy/STREAMING.md)与客户端呈现。先核对相应分支的计数 |

<a id="npu"></a>

## 从任务找到执行核

- **单路**先区分一份 Context 使用 `mask=7` 与三份独立 Context 使用 `1,2,4`。Worker 数、每次推理可用的核、CPU 亲和性是三项不同设置。[固定张量实验](../test/analysis/models.md#核掩码和算子效率)测接口和算子，[定速与不限速回放](../handbook/validation.md#单-context-多核与多个单核-context)测供帧和并发能力。
- **双路**看 [DualNpu](../yolo_run/npu/dual_npu.cpp) 的派发与 [Core 2 调度规则](../yolo_run/deploy/DUAL_NPU_SCHEDULING.md)。`dedicated` 让 Core 0、1 做检测，Core 2 留给 OSNet。`shared` 下 Core 2 还可承接检测。检测完成、轨迹校正、提取特征与分配身份各有自己的时间戳。仅统计 OSNet 执行次数无法判断身份是否正确。
- **文件多路**看[检测请求、队列和输出节拍](video.md#怎样定位四路检测覆盖不足)。一条流独占的解码器上下文、应用 Worker 与物理硬件核心要分开记录。硬件路径可用[调用与缓冲验收](../handbook/validation.md#如何核对-mpprgarknn-之间的缓冲)确认范围。

<a id="frame-log"></a>

## 从业务日志追到一次交接

[主矩阵](../handbook/results/matrices.csv)的 `dual-precision` 第 1 轮为受控交接回放。`run_id` 为 `20261228-071712-dual-handoff-bd6e7c1a21`，`events.jsonl` 的 SHA-256 为 `e39960e4146ce343964880430c14d40078dbf9081312a30b1f8e6aaad22b9a0c`。在持有该次原始输出的板端，从项目根目录运行以下命令。其他实验请按其各自帧号筛选。

```bash
events=test/results/visiontrack_20261228/runs/20261228-071712-dual-handoff-bd6e7c1a21/output/events.jsonl
sha256sum "$events"
/usr/bin/python3 -B - "$events" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    for event in map(json.loads, stream):
        key = event.get("camera_id"), event.get("frame_id")
        if key not in {(0, 1), (1, 71), (1, 131)}:
            continue
        for box in event.get("detections", [event]):
            if box.get("det_id") == 0:
                print(key, event["type"], event["source_sequence"], event["core"],
                      box["global_id"], event.get("method"))
PY
```

同一运行内按 `(camera_id, frame_id, det_id)` 连接记录。这三帧的 `det_id` 都是 0，检测发生在 Core 0，检测行的 `global_id` 都为空。随后有来自 Core 2 的关联事件。两列时间都从源时间戳起算。

| 通道 / 帧 | 源序号 | 检测完成 ms | 关联结算 ms | 身份与方法 |
|---|---:|---:|---:|---|
| 0 / 1 | 0 | 46.87 | 160.45 | 1，`new` |
| 1 / 71 | 70 | 54.34 | 124.04 | 1，`gallery` |
| 1 / 131 | 130 | 53.20 | 126.57 | 2，`new` |

第一位行人在第二路继续使用身份 1，随后另一人得到身份 2。全程 359 条检测事件、6 条关联事件。这个例子可核对[事件生成](../yolo_run/metrics/dual_live_stats.cpp)与[跨镜关联](../yolo_run/tracking/person_reid.cpp)，真实遮挡、重现和不同视角的准确率需独立标注。

<a id="metrics"></a>
<a id="dual-results"></a>
<a id="model-results"></a>

## 从读数找到原始条件

[测试分析](../test/analysis/README.md)给出结论和证据边界。[逐批次表](../test/analysis/matrices.md)用 CSV 文件名、`batch` 和 `index` 定位 `run_id`。回到该运行的 `run.json` 核对实际命令、输入、模型及程序摘要，再看 `output/`。历史资料按[原实验条件](../handbook/history.md)查询，汇总表缺失的字段不能补填为零。

- [调度、输入绑定和身份](../handbook/results/pipeline.md)分别比较检测吞吐、尾延迟、覆盖、跨镜事件与首次分配。
- [模型与量化](../test/analysis/models.md)区分逐帧精度、定速漏帧、准备好 RGB 的模型吞吐和算子剖析。
- [发布协议](../handbook/experiments.md#发布批次证据)与[持续更新](../test/README.md#汇总与持续更新)说明怎样保留私人输入，在可分发的汇总里校验摘要。

<a id="operations"></a>
<a id="environment"></a>

## 构建、复测与故障定位

```bash
bash scripts/dev.sh doctor
bash scripts/dev.sh check
bash scripts/dev.sh models verify
bash scripts/dev.sh lab list
bash scripts/dev.sh lab matrices
```

在仓库根目录运行。`check` 用系统工具链构建并执行离线回归。硬件测试另按[测试指南](../test/README.md)选择，配置和锁文件见[板端环境](../环境配置.md)。

| 现象 | 先检查 | 进一步核对 |
|---|---|---|
| 颜色或框坐标异常 | 输入通道、stride、ROI 和补边反变换 | [同一张量的 CPU 与 FD 对照](../test/analysis/video.md#同一张量的-cpu-与-fd-对照) |
| 切换缓冲后出现旧图、超时 | Cache Sync、RGA 完成和 FD 的实际分配身份 | [撤销旧注册的次序](buffers.md#rgb-可以反复绑定的条件)与[历史故障](../test/analysis/video.md#两个实际故障) |
| 资源增长或关停卡住 | 分开记录冷启动和稳态 RSS、PSS、FD、DMA-BUF 对象与各队列水位 | [在途工作](camera.md#停止时哪些工作仍会完成)和[故障释放次序](buffers.md#故障与释放) |
| 推流无图 | 发布开关、UDP 端口、IDR、FFmpeg 与 MediaMTX 退避记录 | [接收端排障](../yolo_run/deploy/STREAMING.md#故障与统计)和[工作台排障](../handbook/troubleshooting.md) |

<a id="roadmap"></a>

## 仍需验证的边界

1. **双实体摄像头**。按[双摄协议](../yolo_run/deploy/DUAL_CAMERA.md#计量与定位问题)预热 10 秒，重复 3 次 60 秒，候选配置再测 600 秒。逐路核对检测 ≥29.5 FPS、覆盖 ≥99%、检测 P99 ≤150 ms、校正一致性和日志完整性。分别开启关联、Web 和预览，另用有身份真值的片段评估误合并、漏关联、切换和首次分配年龄。
2. **目标场景精度**。保留同一组标注时刻与图像几何，按机位、录像划分校准和评估。防抖开启时按每帧 ROI 还原可见区域。单段 BDD 数据、受控交接或同源复制都不能代表现场准确率。
3. **长时和故障恢复**。四路各 30 FPS 若要求逐帧检测，需合计约 120 次检测/秒且各路全覆盖。优先复核[录制失败与过早结束](../handbook/validation.md#媒体时钟双路配对与过早结束)，再测慢 I/O、队列满、反复启停、EOF 与主动停止。
4. **解码输入边界**。当前 MPP 文件入口限于[符合约束的本地 AVC1](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)。扩展 RTSP 输入时仍要验证断流、读超时、分辨率与色彩变化、参考帧恢复以及重连后旧快照隔离。处理有参考依赖的压缩包应有界背压，实时丢旧优先放在解码后。
