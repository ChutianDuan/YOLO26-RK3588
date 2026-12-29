# VisionTrack · RK3588 双路检测与跨镜跟踪

在 RK3588 上同时跑两路 YOLO26、两套 ByteTrack 和一套 OSNet。仓库包括板端 C++17 推理程序、12 份 RKNN 权重、模型开发工具、可复现实验和浏览器工作台。

[快速启动](#快速启动) · [无界面运行](#无界面运行) · [板端验收](handbook/validation.md) · [界面截图](handbook/validation.md#工作台验收) · [工程手册](handbook/README.md)

![RK3588 双摄系统架构示意图，展示跨镜行人关联、三核 NPU 并行调度及 MPP、RGA 与 RKNN 之间的 DMA-BUF 共享](handbook/rk3588-dual-camera-architecture.png)

[查看 4K 原图](handbook/rk3588-dual-camera-architecture.png) · [架构详解](handbook/architecture.md)　图中两路局部 ID 07 和 12 关联为全局 ID 01。鸟瞰轨迹需完成[现场地面标定](handbook/workbench.md#有地面标定时)后才能显示。

- [双路 YOLO26 + OSNet 的三核调度](#三核调度)　两路各 30 FPS 定速回放，连续 10 分钟检测 **36,000 / 36,000 帧**，检测 P99 从 73.31 降至 **49.57 ms**。
- [MPP → RGA → NPU 的零拷贝路径](#零拷贝路径)　单路回放的 RKNN 输入提交 P50 从 CPU 上传的 6.549 ms 降至 FD 绑定的 **0.102 ms**。
- [PTQ 量化对比](#ptq-量化对比)　交通模型混合量化的三核吞吐为 FP16 的 **3.93 倍**，在一个 BDD100K 片段上 mAP50 下降 **1.76 个百分点**。

![VisionTrack 真实浏览器截图，文件视频跟踪、逐帧回放与目标详情](handbook/screenshots/video.png)

*BDD100K MOT 训练集的文件回放。检测框、轨迹和目标数量来自板端输出，底栏统计这次文件处理。*

## 三核调度

**[双路 60 FPS 是怎样跑稳的？](yolo_run/deploy/DUAL_NPU_SCHEDULING.md#双路-60-fps-的优化过程)**　十分钟对照中，`rknn_run` 的 P99 都是 37.38 ms。直接读取 INT8 分数、减少 CPU 排序后，Worker 能更早接手下一帧，排队 P99 从 22.60 降到 6.57 ms。

[2026-12-29 实板复测与逐轮曲线](yolo_run/deploy/DUAL_NPU_SCHEDULING.md#实板复测)　同源回放，开启共享调度和 ReID，关闭预览和 Web。新版六轮 60 秒测试和一次 600 秒长测均达到双路合计 **60.00 FPS**。长测每分钟两路各检测并校正 1,800 帧。检测 P99 合并同一窗口内两路逐帧耗时，从源时间戳计至后处理结束。

**两路输入共用三个 YOLO Context，OSNet 有独立的第四个 Context。** 默认使用 COCO 640 × 640 INT8 检测和 OSNet x0.25 FP16 行人特征。程序通过 `rknn_set_core_mask` 为每个 Context 指定一个 NPU 核。Core 2 的同一个 Worker 在两种模型间串行切换，任一路有就绪帧都可以利用空闲的检测能力。

```mermaid
flowchart LR
    A["相机 A"] --> P["按时间戳配对<br/>两路独立 MPP 解码"]
    B["相机 B"] --> P
    P --> Q["每路 1 个最新待检帧<br/>轮询派发"]
    Q --> C0["Core 0 · YOLO"]
    Q --> C1["Core 1 · YOLO"]
    Q --> C2["Core 2 · YOLO"]
    C0 --> T["各路按序校正<br/>ByteTrack → 局部 ID"]
    C1 --> T
    C2 --> T
    T --> R["同帧行人裁剪<br/>每路默认排队上限 8 份"]
    R --> O["Core 2 · OSNet"]
    O --> G["跨镜匹配 → 全局 ID"]
```

每路最多有 2 帧已派发且尚未校正。即使第 11 帧先完成，ByteTrack 也会先处理第 10 帧。OSNet 稍后按相机、帧和检测框编号补上全局身份。共享模式下，可派发的检测帧等满 **33 ms** 时，Core 2 下一次优先取检测任务。独占模式下，Core 0 和 1 各负责一路，Core 2 只做 OSNet。[核分配与排队规则](yolo_run/deploy/DUAL_NPU_SCHEDULING.md)

**为什么默认共享？** 2026-12-28 在 RK3588A 上把同一段交通录像以约 30.1 FPS 分别送入两路 MPP。关闭预览和 Web 发布，每项预热 2 秒、计量 10 秒。下表为正反序各两轮的中位数。进程 CPU 取计量窗口采样，检测 P99 从源帧时间戳计到检测完成。

| 调度 | OSNet | 双路检测 FPS | 检测 P99（ms） | NPU 0 / 1 / 2 平均负载（%） | 进程 CPU |
|---|---|---:|---:|---:|---:|
| 共享 | 开 | **60.20** | **67.62** | 69.35 / 70.90 / 71.45 | 60.88% |
| 独占 | 开 | 45.85 | 82.89 | 78.30 / 79.45 / 0.20 | 48.64% |
| 共享 | 关 | 60.20 | 70.09 | 69.25 / 71.15 / 71.00 | 60.18% |
| 独占 | 关 | 45.70 | 83.00 | 78.55 / 79.20 / 0.00 | 47.95% |

启用 OSNet 时，共享模式让 Core 2 在提取特征的间隙做检测。四轮合计检了 **2,407 / 2,408 帧**，独占为 **1,833 / 2,408 帧**。共享模式的吞吐中位数高 31.3%，进程 CPU 高 12.24 个百分点。这里的负载来自设备采样，核分配另用[双路 SDK 调用探针](handbook/validation.md#双路-worker-与实际的-sdk-调用)核对。

在 [2026-12-28 的 10 分钟回放](handbook/validation.md#连续十分钟回放)中，旧版共享模式共检测 **35,935 / 36,000 帧**，合计 **59.89 FPS**，检测 P99 为 **73.94 ms**。计量窗口内 Core 0 / 1 / 2 分别完成 12,009 / 12,002 / 11,924 次检测。连同 10 秒预热，Core 2 还执行了 4,095 次 OSNet。

检测帧覆盖率与身份质量需分开看。[密集行人回放](handbook/validation.md#为什么检测帧覆盖率高身份仍会缺失)中，一轮 2,420 帧全部执行了检测，5,174 个行人标注框却只有 1,484 个检测匹配，全局 IDF1 为 0.0993。**同源双路适合测调度与回归**，跨视角精度和实摄曝光同步还需要两台相机。

[重构前后实测](handbook/validation.md#双路重测协议) · [16 次调度对照与 OSNet 队列实验](handbook/results/pipeline.md) · [复现命令](handbook/validation.md#重跑调度与输入提交)

[查看实际派发时间线](handbook/screenshots/dispatch.png) · [调度器](yolo_run/npu/dual_scheduler.h) · [Worker 与 Context](yolo_run/npu/dual_npu.cpp) · [身份关联](yolo_run/tracking/person_reid.cpp)

## 零拷贝路径

**范围限定为 MJPEG 实摄到 YOLO 输入的应用层。** 压缩包、解码图和模型输入各有独立的 DMA-BUF。相邻设备共享同一阶段的分配，应用无需用 CPU 搬运整包或整帧。解码和色彩转换会产生新图。

```mermaid
flowchart LR
    V["V4L2<br/>QBUF / DQBUF"] -->|"压缩包 FD"| M["MPP<br/>MJPEG 解码"]
    M -->|"NV12 输出面"| R["RGA3<br/>缩放与颜色转换"]
    R -->|"RGB 目标 FD"| N["RKNN<br/>YOLO26"]
    N --> C["CPU<br/>后处理与跟踪"]
```

| 交接 | 如何避免复制与提前复用 |
|---|---|
| [V4L2 → MPP](yolo_run/camera/common/live_media.cpp) | 驱动写入压缩包池。出队后用另一个空闲槽重新排队，MPP 以 `EXT_DMA` 读原包。取回输出后核对输入包、输出帧、缓冲区和 PTS。 |
| [MPP → RGA](yolo_run/image/image_processing.cpp) | MPP 解到外部 NV12 输出面。RGA 使用实际宽高步长和已导入的句柄，按 BT.601 全范围转 RGB，`IM_SYNC` 完成后才提交下游。 |
| [RGA → NPU](yolo_run/model/yolo_engine.cpp) | 每个 YOLO Worker 按 RKNN 要求的布局和容量分配 RGB 目标。`rknn_create_mem_from_fd` 导入并缓存注册，`rknn_set_io_mem` 逐帧绑定。保留帧租约，等该次推理和后处理完成后复用。 |

[板端链路测试](test/cpp/dma_chain_test.cpp)用一台 UVC 和本地回放各跑四次，每次 24 帧。后两轮在每组中直接核对了 **24 次 RGA 同步转换、1 次 RKNN 导入、24 次绑定、1 次释放**。直接路径未调用 `rknn_inputs_set`，同一 RGB 的 CPU 对照每组上传 28.125 MiB。回放每组检出 157 个框，实摄四组分别检出 0、12、0、0 个框。两条路径的类别、顺序、分数和坐标均通过[一致性校验](handbook/results/hardware.json)。

**FD 绑定能省多少时间？** 在同一程序中切换输入提交方式，单路 MJPEG、2 个单核 Context、8 个解码面。每种设置预热 3 秒、测 20 秒，正反序各两轮。下表为 4 次运行的中位数。FPS 和延迟取计量窗口，单路进程 CPU 覆盖全程，含预热。

| 输入 | 提交方式 | 提交 P50 / P95（ms） | 检测 P99（ms） | 进程 CPU | 实际检测 FPS |
|---|---|---:|---:|---:|---:|
| 交通回放 | FD 绑定 | 0.102 / 0.151 | 58.21 | 38.94% | 30.10 |
| 交通回放 | CPU 上传 | 6.549 / 7.301 | 68.05 | 53.10% | 30.10 |
| USB 实摄 | FD 绑定 | 0.097 / 0.151 | 57.87 | 31.89% | 30.02 |
| USB 实摄 | CPU 上传 | 1.956 / 6.960 | 68.06 | 43.74% | 30.00 |

输入提交不含模型执行。两种路径都跟上了约 30 FPS 的输入。CPU 上传的耗时波动较大，其中一次回放的检测 P99 为 54.93 ms，低于同组所有 FD 轮次。实摄画面随时间变化。[各轮分位数与复现方法](handbook/validation.md#重跑调度与输入提交)

JPEG 格式检查、包尾清零、首次或几何变化时填充 114 仍有 CPU 访问。OSNet 裁剪、Web 发布、预览和文件输入另有转换或复制。测试不观测驱动和 RKNN Runtime 内部的数据搬运。详见[所有权与线程时序](handbook/architecture.md)。

## PTQ 量化对比

使用 **YOLO26s 交通 10 类、800 × 608** 对照已有 FP16、训练后 INT8 量化（PTQ）和混合量化权重。板端查询到 INT8 版两个输出张量均为 INT8，混合版两个输出均为 FP16。双路默认使用的 COCO 80 类检测器另有独立标签表和输出尺寸。

![同一权重的 BDD 检测精度、三核模型吞吐和文件大小](handbook/results/ptq.svg)

| 权重 | 文件大小 | mAP50 | mAP50–95 | F1 @ 0.25 | 模型 FPS 中位数（范围） |
|---|---:|---:|---:|---:|---:|
| [FP16](handbook/results/accuracy-yolo26s_800x608_fp16.json) | 21.20 MiB | 0.4883 | 0.2430 | 0.6054 | 13.275（12.80–14.60） |
| [混合 INT8 / FP16](handbook/results/accuracy-rk_kl_divergence_hybrid_13.json) | 12.17 MiB | 0.4707 | 0.2323 | 0.5880 | 52.125（50.85–52.60） |
| [INT8](handbook/results/accuracy-yolo26s_800x608_int8.json) | 11.62 MiB | 0.2827 | 0.0999 | 0.4063 | 61.475（60.60–62.30） |

BDD100K MOT 训练集片段 `002d290d-90f2bab2`，1,210 帧逐帧推理，202 个标注时刻，4,400 个真值框。候选下限 0.001。BDD 标注协议含 8 类，mAP 对片段中有有效真值的 6 类求平均。F1 用 8 类合并计数，置信度 0.25、IoU 0.5。三份权重各自与重构前的检测数组逐帧对照，**变化均为 0 / 1,210 帧**。

[模型吞吐](handbook/results/ptq.json)单独测量。三个单核 Context 并行处理预先准备好的同一张 RGB 图，计入输出与后处理，排除采集、解码和预处理。轮换权重顺序，预热 2 秒，每种权重测 6 × 20 秒。相机帧率和双路业务吞吐需要另测。

在这组实验中，**混合量化**的吞吐中位数为 FP16 的 **3.93 倍**，文件缩小 42.62%，该片段的 mAP50 下降 1.76 个百分点。**INT8** 吞吐最高，mAP50 下降 20.56 个百分点。换数据集、重新校准或改变混合层配置后需重新评估。

### 换成双路检测器后，哪种权重能找到更多行人？

固定 **COCO 640 × 640 检测器 + OSNet FP16**，只替换检测权重。用上述 BDD100K 片段等比补边，先将单路 1,210 帧全部送检，再用同一份 MJPEG 清单做双路定速回放。共享调度，Web 最多发布 8 对/秒。每种权重各跑 6 次，表中双路列为中位数。行人置信度阈值 0.25，IoU 0.5。双路按全部 404 个标注时刻评分，跳过的帧计为空预测。

| 检测权重 | 单路逐帧行人召回率 | 双路检测 FPS | 检测 P99（ms） | 双路行人召回率 | 局部 IDF1 | 全局 IDF1 |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 39.00% | 16.33 | 229.71 | 10.96% | 0.1121 | 0.0322 |
| 混合 INT8 / FP16 | 28.76% | 60.21 | 67.26 | 28.76% | 0.2302 | 0.1100 |
| INT8 | 28.68% | 60.21 | 65.69 | 28.68% | 0.2293 | 0.1066 |

FP16 逐帧召回最高，定速时只检测了约 27% 的输入帧。双路漏掉的标注时刻中，逐帧对照原本能匹配的行人框中位数为 1,451 个。**在两种运行方式都送检的标注帧上，同一份权重给出的行人框与分数完全一致。** 这个片段中，两个量化版本都覆盖了全部标注时刻。全局 IDF1 只衡量同源回放的身份连续性。

[18 次实测与 IDF1 范围](handbook/results/pipeline.md#双路-coco-检测器量化对照) · [按源帧拆分召回损失](handbook/validation.md#量化与缺帧各影响多少召回) · [逐次对齐结果](handbook/results/coverage.json)

[训练与微调](handbook/models.md) · [量化和转换](model_lab/convert.py) · [模型清单与 SHA-256](configs/models/registry.json) · [精度与性能复现](handbook/validation.md#ptq-吞吐的独立重测)

<details>
<summary>用仓库附带的测量数据重建 PTQ 对比图</summary>

在仓库根目录用 Python 3.11 或更高版本执行。该步骤只核对并重绘已发布数据，不调用 NPU。

```bash
out=$(mktemp -d)
/usr/bin/python3 -B -m test.tools.ptq_report handbook/results/ptq.csv \
  --accuracy handbook/results --output "$out/ptq.json" --plot "$out/ptq.svg"
diff -u handbook/results/ptq.svg "$out/ptq.svg"
```

要在板上重测，先按下文构建，改用本地图片运行 `bash scripts/dev.sh lab batch ptq --input /data/road.jpg --repeat 2`。精度复现还需要原始视频和标注。

</details>

## 快速启动

在装有项目 SDK 的 RK3588 ARM64 Linux 板上，从仓库根目录执行。使用系统 GCC、C++17、CMake、Ninja、OpenCV 4.10、FFmpeg，以及已安装的 RKNN Runtime 2.5.0、librga 1.10.6 和 MPP。脚本不会安装或升级系统依赖。详见[环境配置](环境配置.md)。

```bash
bash scripts/dev.sh doctor
bash scripts/dev.sh models verify
bash scripts/dev.sh check
bash scripts/dev.sh web --port 8765
```

`check` 原生编译并运行随仓库分发的 CPU 测试。只构建可用 `build`。Web 服务在回环地址监听，交互终端会给出带临时令牌的链接。远程使用时先在浏览器所在电脑运行 `ssh -N -L 8765:127.0.0.1:8765 "$BOARD"`，然后打开板端提示的完整链接。链接应保密。

**只看已测数据**　打开“测试评估 → 实板对照”可切换三核调度、输入绑定、交通 PTQ 和双路 PTQ。图中保留各轮波动，展开可查运行编号。这份[归档报告](handbook/results/reference.json)随仓库提供，独立于当前设备的实验记录。

1. 本机已有交通夹具且回放列表为空时，在**推理工作台**点“示例回放”可直接配置双路实验。也可以点“导入媒体”，选择自己的本地录像。先做单路检查，再导入第二段，选“双路交通回放”。短片将计量窗口设为 0，读到文件末尾。
2. 在目标列表选一条轨迹，打开“历史轨迹”。`L` 表示本路跟踪号，`G` 表示本次运行分配的跨镜行人身份。点击“事件日志”回查交接候选、观测中断和重现。
3. 在**测试评估**对比实验参数和各路分位数。在**服务监控 → 双路调度**选中某次任务，点击“回看帧对”定位画面。在单路 Trace 中逐帧检查线程、队列与缓冲区占用。

全新检出不含现场录像、私有标注和旧实验目录。缺少默认素材的场景可直接换为自有输入。网页关闭后运行中的推理会继续，停止任务请用服务状态菜单或服务终端。

## 无界面运行

场景共用 `plan`、`run`、`batch`、`report`、`verify`、`compare`、`summarize`、`export`。长测用 [`intervals`](handbook/experiments.md#长测分段) 查看每分钟的检测帧率、P99 和资源变化。有预测事件和匹配标注时可使用 `evaluate`。纯模型基准只测吞吐和耗时。以下路径和设备变量按现场替换。运行记录独立写入 `runs/<run_id>/`，原生命令仍可[直接调用](handbook/native.md)。

```bash
bash scripts/dev.sh lab list
bash scripts/dev.sh lab run image --input /data/road.jpg --set annotated=true
bash scripts/dev.sh lab run video --input /data/road.mp4
bash scripts/dev.sh lab run multi-video --input /data/a.mp4 --input /data/b.mp4 --set duration_seconds=5

# 将两路录像分别导入，读取导入结果的媒体 ID
bash scripts/dev.sh media import /data/a.mp4 --frames 600
bash scripts/dev.sh media import /data/b.mp4 --frames 600
bash scripts/dev.sh media list
bash scripts/dev.sh lab run dual-replay --clip "$CLIP_A" --clip "$CLIP_B" --set benchmark_seconds=0
bash scripts/dev.sh lab batch dual-schedule --clip "$CLIP_A" --clip "$CLIP_B" --dry-run
# 确认两路素材都覆盖预热与计量窗口后，去掉 --dry-run 执行，再用返回的 batch 编号统计
bash scripts/dev.sh lab summarize "$BATCH_ID"

# 两台独立 USB 设备，建议将 CAM_A 与 CAM_B 设为各自的 by-path 持久路径
bash scripts/dev.sh lab run single-camera --input "$CAM_A" --set benchmark_seconds=10
bash scripts/dev.sh lab run dual-camera --input "$CAM_A" --input "$CAM_B" \
  --set warmup_seconds=10 --set benchmark_seconds=60 --set web_fps=8 --set reid=true
```

实摄双路需要两台能独立输出 800 × 600 MJPEG 的摄像头。文件导入默认保留相对时间间隔并将首帧归零。已知起始偏差时可用 `--offset-ms`，时间戳有问题且已知固定帧率时才使用 `--fps`。双路最邻近时间戳匹配默认容差 20 ms，实际曝光同步需要另行测量。

![双路回放中选中同一全局身份，画面与目标列表联动](handbook/screenshots/workbench.png)

*同一段交通录像进入两套独立解码与检测实例，适合检查画面联动和负载。两台相机的现场同步与跨视角识别仍需另验。*

## 工程导航

| 目录或入口 | 用途 |
|---|---|
| [scripts/dev.sh](scripts/dev.sh) · [env](env/) | 统一命令、系统工具链隔离、环境检查 |
| [configs](configs/) · [edgevision](edgevision/) | 模型清单、场景、实验矩阵、媒体管理、标注评分、报告与本机服务 |
| [yolo_run](yolo_run/README.md) | C++17 原生应用、硬件接口、跟踪、调度、采样与 Trace |
| [技术文档](docs/README.md) | 从程序入口追到帧、缓冲归还、NPU 调度、检测校正与故障现场 |
| [model_lab](handbook/models.md) · [yolo_model_rknn](yolo_model_rknn/README.md) | 开发主机训练、微调、导出、量化、板端张量检查与 12 份 RKNN |
| [visiontrack](visiontrack/) | 浏览器原生模块与 Canvas 工作台，无需 Node 服务或前端构建 |
| [test](test/README.md) | Python 与原生测试、实板故障注入、浏览器联调、Trace、两版对照与证据导出 |
| [测试分析](test/analysis/README.md) · [矩阵明细](test/analysis/matrices.md) | 按场景、模型、配置和时钟查实测结果，复核长测趋势、异常轮次与历史基线 |
| [handbook](handbook/README.md) · [学习路线](学习路线.md) | 操作指南、架构、实验协议、报告、截图与排障 |

所有测试共用 [test/](test/README.md) 与同一套 CMake 目标。`bash scripts/dev.sh test` 和 `check` 执行相同的 CPU 回归。`test/fixtures/` 放本机输入，`test/results/` 放验收数据，`runs/` 只存默认工作台和命令行发起的实验。请按[模型说明](handbook/models.md)和数据来源管理权重、录像、身份信息及发布范围。
