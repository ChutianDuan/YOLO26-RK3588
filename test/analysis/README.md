# RK3588 测试结果与选型

[测试与更新](../README.md) · [逐批次表](matrices.md) · [运行记录核对](evidence.md) · [板端验收](../../handbook/validation.md) · [技术文档](../../docs/README.md)

**这批同源双路回放中，三核共享调度在开启 ReID 时完成了 2,407 / 2,408 帧检测，四次均达到逐路门槛。** 在同一段密集交通录像上，逐帧检测也不能保证身份跟踪质量。部署前应分别验收检测覆盖、目标召回和跨镜关联。

## 按问题找实验

| 场景 | 2026-12-28 逐批次数据 | 早期记录与条件 |
|---|---|---|
| 单路相机与回放 | [核掩码](matrices.md#batch-d8a98503f2e141879426a4e36f58e0e5) · [压缩包](matrices.md#batch-3bf19fa022da4843a4e255f9e090c148) · [队列](matrices.md#batch-fe5c6ed7ae0c41dcb4a4a3a3d435d9b2) · [缓冲](matrices.md#batch-3faec0e970f84e23ada79bec14efe5b3) · [过载](matrices.md#batch-1bbb9b679b71441588c359fab41d2af1) · [亲和性](matrices.md#batch-d7508101632d4aeda612cc27a2109949) | [摄像头、推流、防抖](capture.md) · [144 轮回放](trace.md) · [实摄与内核追踪](../tools/trace/validation.md) |
| 校正、预览与分发 | [模型](matrices.md#batch-8b7fc756652243beb3a4169d54bc94f1) · [E2E](matrices.md#batch-888af17389db47b5a47bbaf918acd4fc) · [输出](matrices.md#batch-7d23494064e34a3c94dcb72c178208fe) · [预览](matrices.md#batch-66fa4f34c93d4df58ed449fc27bdb9cc) · [单路 Web](matrices.md#batch-6dcc177ee6cb45e48450299fbf5981bf) · [双路 Web](matrices.md#batch-c20911c200694d7c94495c214d491bd2) | [慢编码与故障隔离](capture.md#推流与故障隔离) |
| 调度与提交 | [双路共享](matrices.md#batch-ad6cc1125b324a749442711c5da4f828) · [回放 DMA](matrices.md#batch-5b72f1ba8a3441b0af9a61b6abddd540) · [实摄 DMA](matrices.md#batch-d192be3915354cc78f64cf937bfe6e2b) · [单路长测](matrices.md#batch-c085ff72ebfb451793baa4927f433f76) · [双路长测](matrices.md#batch-3126dbaadccc4a01813ff814af0e4084) | [单路排队](trace.md#核掩码与排队) · [双路交接](capture.md#双路回放与身份交接) |
| 同步与身份 | [偏差](matrices.md#batch-ff3d81989cf54b9a9b17bd5ba0198318) · [交接](matrices.md#batch-d450ec824be344c2823210bafc000e0b) · [交接权重](matrices.md#batch-65771583077d4c2cbd854a695d80b890) · [OSNet 权重](matrices.md#batch-1fa7cdb5afb64a06a2227715fafaa033) · [间隔](matrices.md#batch-575d4774d40f440c8f73025bef0c0e59) · [队列](matrices.md#batch-6ade827336f3409dbce068ccc53914c4) | [旧队列实现](matrices.md#reid-beforecsv) · [标注与缺帧](capture.md#交通回放的身份与定位) |
| 文件检测与跟踪 | [稠密跟踪](matrices.md#batch-8496470690c04e708f44871ea8480bc1) · [检测与跟踪](matrices.md#batch-eb55610a2a2a478191b34bc3637e2eab) · [几何](matrices.md#batch-232787108b7b49ae899ebf956e4361ef) · [LK](matrices.md#batch-73849a8c0e6c45399b05f9f0dfd33834) | [原生视频、光流和 DMA](video.md) |
| 多路文件 | [软硬解](matrices.md#batch-a05083a9826e4aa9af6cd0a98d68d7e6) · [录制与限频](matrices.md#batch-3557be04f34d4da0a0e70731de78202b) · [未完成样本](matrices.md#batch-84fbdc1fa8174b98992fcde14069d28c) | [初版输出时钟](matrices.md#multi-initialcsv) · [四路长测](video.md#四路十分钟全程计数) |
| 量化与精度 | [交通三核](matrices.md#batch-dc194b26f2e74104be868a2d7e9865b6) · [COCO 逐帧](matrices.md#batch-4d96ba2db5a2494cbcfbeab11098bb96) · [COCO 双路定速](matrices.md#batch-2baa67bee48240f087abe1695989ce29) | [五条检测路径、回放和算子](models.md) |

## 怎样比较

数据来自视美泰 RK3588A，aarch64、Linux `6.6.89-kdev`、RKNPU `0.9.8`，板端使用 RKNN Runtime 2.5.0、librga 1.10.6、现有 MPP 和系统 OpenCV 4.10.0。[主表](../../handbook/results/matrices.csv)记录的 CPU 调频策略为 `ondemand`，NPU 为 `rknpu_ondemand`。亲和性另看运行参数，预览实验要区分离屏环境。采样未覆盖的瞬时峰值未知。

- **先查状态**。5 份实验 CSV 共 33 个命名矩阵、38 个批次、234 个不同的运行编号和 187 条评分。226 次完成，225 次有完整计量和运行后核验。7 次 `partial`、1 次 `failed`、1 次缺少核验均[保留原因](matrices.md#不纳入读数的运行)。主表 185 次中只有 25 次给出逐路性能判定，17 次通过，8 次独占调度未达标。其余不能算作通过或未通过。
- **再看分母**。实际检测 FPS 用窗口内完成检测的源帧数除以秒数，空框算检测。覆盖率用检测帧数除以有效源帧数，多路先合计帧数。校正、非空轨迹预测、输出、重复、录制和 Web 发布分别计数。`output_fps` 在双路表示本地预览。主动限检会影响覆盖，不能把全部差额算作过载丢帧。
- **对齐时钟**。单路 MJPEG 从实际到达算起，双路从源时间戳起算，多路文件从预定媒体时间起算。单文件用处理墙钟算吞吐，检测 P99 只量检测调用。YUYV、单图和固定 RGB 另见[各入口计量协议](../../handbook/experiments.md#如何读数)。
- **最后比较统计量**。耗时统一用 ms，内存用 MiB，温度用 °C，进程 CPU 的 100% 对应一个逻辑核。按各次统计量取中位数和实测范围，绝不把各轮 P99 平均为整体 P99。[离线分布](../../edgevision/measurements.py)用向上取整的秩，超过 65,536 个样本后转 0.1 ms 向上分桶。原生直方图与早期插值统计的分辨率另见各实验。缺测或溢出读数用 —，各阶段 P99 不可相加。

## 相同输入下的配对变化

两组均从[主表](../../handbook/results/matrices.csv)按 [pipeline_report 的参数、顺序与指纹检查](../tools/pipeline_report.py)选取。每组四轮，按 `repeat` 配对，偶数轮逆序。A、B 列分别取四次中位数。变化列先算同轮 `B − A` 再取中位数与范围，跟两列中位数直接相减可能不同。CPU 差值为百分点，`queue`、`rknn_run`、`npu_input`、`npu_run` 均为阶段 P50，单位 ms。

- `dual-schedule` 的 A 为 `dedicated`，B 为 `shared`。双路 COCO640 INT8，OSNet FP16 开，预览和 Web 关。每轮预热 2 秒、计量 10 秒。进程 CPU 按计量窗统计。
- `dma-replay` 的 A 为 CPU 上传，B 为 FD 绑定。单路定速 COCO640 INT8、两个单核 Context、防抖关。每轮预热 3 秒、计量 20 秒。进程 CPU 覆盖全程。

| 矩阵 | 指标 | A | B | 同轮差值中位数 | 同轮差值范围 |
|---|---|---:|---:|---:|---:|
| dual-schedule | `detection_fps` | 45.850 | 60.200 | +14.350 | +13.900 至 +14.800 |
| dual-schedule | `detection_p99_ms` | 82.886 | 67.617 | -12.931 | -18.240 至 -10.799 |
| dual-schedule | `cpu_percent` | 48.637 | 60.876 | +13.123 | +10.196 至 +14.430 |
| dual-schedule | `rss_peak_mib` | 111.100 | 140.854 | +29.721 | +29.609 至 +29.793 |
| dual-schedule | `queue` | 16.614 | 5.241 | -11.460 | -16.459 至 -7.877 |
| dual-schedule | `rknn_run` | 35.260 | 36.038 | +0.832 | +0.697 至 +0.858 |
| dma-replay | `detection_fps` | 30.100 | 30.100 | +0.000 | +0.000 至 +0.000 |
| dma-replay | `detection_p99_ms` | 68.052 | 58.206 | -9.758 | -10.674 至 +3.065 |
| dma-replay | `cpu_percent` | 53.096 | 38.936 | -14.231 | -18.893 至 -12.189 |
| dma-replay | `rss_peak_mib` | 132.391 | 126.225 | -6.182 | -6.277 至 -6.039 |
| dma-replay | `npu_input` | 6.549 | 0.102 | -6.446 | -6.779 至 -1.773 |
| dma-replay | `npu_run` | 34.355 | 34.330 | -0.045 | -0.109 至 +0.027 |

**共享调度的收益来自并行服务能力。** 两组检测 FPS 中位数相差 31.3%。[各核工作量](../../handbook/results/pipeline.md#双路调度)显示，Core 2 的 YOLO 帧数中位数从 0 变为 200。四轮排队 P50 均下降，`rknn_run` P50 反而都略有增加。预算还需计入增长的 CPU 和峰值 RSS。单路定速时两个和三个 Context 都是 30.1 FPS，不限速时分别为 46.1 和 55.0 FPS，各条件只跑一次。

**FD 绑定主要降低提交成本。** 四轮均减少了输入提交耗时和 CPU，用时差在 `npu_run` 阶段小得多。两组都跟上供帧速度，检测 P99 三轮下降，一轮增加 3.065 ms。实摄数据可看[独立分组](../../handbook/results/pipeline.md#rknn-输入提交)，不同现场画面不能逐帧配对。

**版本对照另算。** [两版程序](../../handbook/validation.md#双路重测协议)都用共享调度，输入每路 30 FPS，预热 3 秒、计量 20 秒，各三轮。合计检测 FPS 中位数从 60.00 到 59.80，A / B 两路 P99 从 72.33 / 67.48 升至 78.36 / 76.58 ms。3,581 个共同检测帧的框、类别和得分一致。两版分时运行，背景负载与温度有变化，下一轮宜按同条件交错复测。

## 两次十分钟长测

各运行一次，预热 10 秒后计量 600 秒。全程 P99 取整段事件分布，分钟区间用对应 60 秒内的事件重算。两次输入、计时起点和 CPU 统计范围不同，分别看趋势。

| 场景 | 检测 / 有效帧 | 检测 FPS | 整段 P99 ms | 分钟 P99 范围 ms | 峰值 RSS MiB | 最高采样 °C |
|---|---:|---:|---:|---:|---:|---:|
| [USB 单路](../../handbook/results/single-soak.json)，防抖开、两核 | 18,003 / 18,003 | 30.005 | 67.52 | 65.55–71.44 | 125.12 | 50.846 |
| [同源双路](../../handbook/results/dual-soak.json)，共享、ReID 开 | 35,935 / 36,000 | 59.892 | 73.94 | 70.91–78.31 | 143.15 | 49.923 |

![两次长测各十个一分钟窗口的检测速率、检测 P99 和温度](soak.svg)

单路每分钟检测 1,800～1,801 帧，最慢一分钟出现在第 10 分钟。双路每分钟合计 3,589～3,597 帧，P99 最大值出现在第 2 分钟。这两次测试只覆盖各自窗口。温度曲线是离散采样，不能据此判断所有负载都不会降频。[图表生成](../tools/soak_chart.py)核对 CSV 与分段报告的运行号及摘要。逐帧复算还需原始[事件和采样文件](../../handbook/experiments.md#长测分段)。

## 量化、漏检与身份

![相同权重的三核基准与独立逐帧精度](../../handbook/results/ptq.svg)

- **交通 10 类，800 × 608**。[准备好 RGB 的三核基准](matrices.md#batch-dc194b26f2e74104be868a2d7e9865b6)每个模型 6 次，预热 2 秒、计量 20 秒。FP16、Hybrid、INT8 吞吐中位数依次为 13.275、52.125、61.475 FPS。[另一组逐帧评分](../../handbook/validation.md#检测一致性与模型精度)按权重摘要关联，在 BDD 单段 202 个标注时刻对 6 个有真值的类别取平均，mAP50 分别为 0.4883、0.4707、0.2827。可把 Hybrid 列为复测候选，仍需独立工业数据。
- **COCO640 行人**。同源[逐帧与双路定速](../../handbook/validation.md#量化与缺帧各影响多少召回)按置信度 0.25、IoU 0.5。FP16 逐帧召回 39.00%，INT8 为 28.68%。切到双路定速后，FP16 检测仅覆盖 27.13% 的源帧，计缺帧后召回 10.96%，INT8 覆盖 100%，召回 28.68%。两种实验分别回答逐帧能力和实际供帧下能找到多少人。
- **OSNet 与身份**。[一次完整供帧的拆分](../../handbook/results/identity-by-size.json)中，5,174 个标注框有 3,630 个缺少合格检测框，另有 744 个缺全局 ID。先复查小目标、遮挡和检测召回，再调关联。固定派发间隔 50 ms 时，8 槽改 1 槽，首次分配 P50 从约 510 ms 降至约 226 ms，同时发生 2,881 和 2,899 次满队替换。每配置仅两轮，需同时看[误配和缺失](../../handbook/validation.md#缩短间隔与队列的代价)。

## 多路文件的限制

[四路 AVC1](../../handbook/validation.md#h264-解码与文件录制)各项请求 10 秒，每设置一次。同一 `multi-decode` 批次中，两线程软解与 MPP 都完成，检测合计分别为 52.87、59.44 FPS，进程 CPU 为 565.76%、47.60%。单线程软解未覆盖窗口，不参与吞吐比较。

另一个 `multi-avc` 批次保持 MPP 和不限检，关闭与开启 MJPG 录制的 CPU 为 44.23%、324.45%，合计检测为 59.38、58.16 FPS。约 120 FPS 的输出包含预测，逐源帧检测覆盖仅 596 / 1,208 和 584 / 1,208。应把录制开销与解码开销分开测，检查每路解码迟到、录制帧数和时长。主表 `multi-output` 有三次时长不足，另一次录制写入滞后超过 250 ms 而失败。

[核对完整性和其余本机结果](evidence.md) · [重新生成表与图](../README.md#汇总与持续更新) · [需用真实双摄验证的项目](../../handbook/validation.md#现场仍需验证)
