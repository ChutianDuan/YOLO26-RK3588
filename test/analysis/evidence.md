# 运行记录核对与补充实验

[测试分析](README.md) · [汇总表](matrices.md) · [测试与更新](../README.md) · [性能验收](../../handbook/validation.md)

下文以 2026-12-28 UTC 的板端结果为准。相对路径从本机 `test/results/visiontrack_20261228/` 起算，只有[可分发结果](../../handbook/results/)中的文件随代码提供。数据按 `run_id` 去重。复制、重新导出或用同一份预测做多次评分不会增加独立实验次数。

## 哪些文件可复算

| 记录 | 批次 / 运行 | 能复核什么 |
|---|---:|---|
| [matrices.csv](../../handbook/results/matrices.csv) | 32 / 185 | 180 次完整测量和 5 次未完成或失败。双路、单路、文件与相机分组 |
| [ptq.csv](../../handbook/results/ptq.csv) | 1 / 18 | 三种交通权重各 6 次，程序摘要前缀 `6317b2605577` |
| [multi-initial.csv](../../handbook/results/multi-initial.csv) | 2 / 14 | 输出时钟修正前的 13 次完整测量与 1 次时长不足，保留旧版重复帧现象 |
| [reid-before.csv](../../handbook/results/reid-before.csv) | 2 / 14 | 队列容量可配之前的权重与间隔对照，保留 42 条评分 |
| [overload-before.csv](../../handbook/results/overload-before.csv) | 1 / 3 | 仅剩早期表。1 次完成但缺少运行后核验、2 次窗口不完整，无本批次目录可复算 |

前四份在 `runs/` 下能找到 37 份批次快照和 231 次运行。逐项复核批次计划、实际参数和评分投影，对其中 225 条符合读数条件的记录从原生输出重新解析。其余 6 条只核对状态和批次记录。旧 ReID 的 14 条记录原有字段一致，新工具还能从保留材料提取通道的 `osnet_total_ms`、`osnet_invalid`、`osnet_stale` 和身份计数 `idtp`、`idfp`、`idfn`。旧 CSV 原样保留，缺项不会被当作零。

在项目根目录运行。没有私有数据时使用[仅需 CSV 的检查](../README.md#汇总与持续更新)。以下核对不要求复原历史二进制，也不启动设备。

```bash
runs=test/results/visiontrack_20261228/runs
/usr/bin/python3 -B -m test.tools.audit_evidence --runs "$runs" \
  handbook/results/matrices.csv handbook/results/ptq.csv \
  handbook/results/multi-initial.csv handbook/results/reid-before.csv
```

[核对工具](../tools/audit_evidence.py)需要与批次定义相符的场景、原始目录、评分和实际输出。先按[导出规则](../tools/matrix_evidence.py)比对 CSV，再核验预测流、已登记的采样、Trace、源帧索引或解析后的配置，按[指标代码](../../edgevision/metrics.py)重算。模型基准没有逐帧预测，读取原生 `summary.json` 与每核统计。此操作复核已存日志和分数，不重新跑模型或根据真值评分。核对当前二进制、实际输入文件与当时环境另用 `bash scripts/dev.sh lab --runs "$runs" verify "$RUN_ID"`，环境或程序变化应保留差异说明。

## 本机目录与重复导出

- `runs/` 有 269 个 `run.json` 和 40 个批次。按状态数为完成 262、部分完成 5、失败 1、取消 1。已纳入上述表格 231 个，余下 38 个是较早的 PTQ 18 次、两批交接 8 次和独立运行 12 次。发布表还含原目录已缺失的 3 条过载记录。两种计数范围有交集。
- 12 次独立运行包括 3 个交通精度实验、`ui/` 与 `ui-release/` 各 3 次界面联调、7 秒双路回放 422/422 帧、7 秒单路实摄 211/211 帧，以及一次请求 25 秒后被取消的双路运行。取消记录没有可用指标。
- 另外 `timing/runs/` 的 9 次配对、限频和提前结束实验与两次旧版程序对照共 [11 项时钟检查](../../handbook/results/timing.json)。`before/` 还保留一次旧视频运行。两部分都在上述 269 次之外。
- `published/`、`release-matrices/`、`dma-release/`、`reid-release/`、`multi-before.csv` 是已有批次的导出或子集。`stage-csv/matrices.csv` 的 192 条由主表 178 条与多路初版 14 条组成。较早的 `pre-pool/results.csv` 102 条和同目录 `default-affinity/runs.csv` 2 条均可在 `pre-pool/all.csv` 找到。12 份本机矩阵 CSV 与 5 份可分发表按编号做并集共 358 次，其中 234 次在可分发表内。

## 早期和调试批次

下列数据供定位版本与实验条件。程序、参数记录或验证状态不同，均不并入[当前矩阵](matrices.md)。

| 来源与条件 | 当次测量 | 解释边界 |
|---|---|---|
| `pre-pool/all.csv`，21 组 103 次，19 条评分 | 101 次完成，过载 2 次 `partial`。旧表缺 `post_run_verified` | 3 条过载与 `overload-before.csv`、`before/stress.csv` 重合。另有 100 个编号，不能当作通过当前核验的新轮次 |
| 同表 `dual-soak`，04:45:34，程序 `7adbb08e54d0`，COCO640 INT8、OSNet FP16、共享，预热 10 秒、计量 600 秒 | 35,930 / 36,000 帧，59.883 FPS，P99 72.45 ms，峰值 RSS 145.04 MiB，最高采样 48.076 °C | CPU 缺失，参数未列 OSNet 间隔与深度。后续[长测](README.md#两次十分钟长测)程序为 `51a6f25e6e28` |
| `before/stress.csv`，05:25:49，程序 `164f872eb145`，双路 COCO640 INT8，Web 上限 8 对/秒 | 除过载外另 6 次都检测 2,420 / 2,420 帧。行人检测 F1 0.36615、局部 IDF1 0.22927 | OSNet FP16、INT8、混合各两次的全局 IDF1 依次为 0.10768 / 0.12230、0.10191 / 0.12214、0.10735 / 0.11257。间隔与深度未列，不能当作后续批次的重复 |
| `ptq/ptq.csv`，06:27:47，程序 `e7ffc23558cb`，准备好的 RGB，预热 2 秒、计量 20 秒 | FP16、混合、INT8 各 6 次，三核总 FPS 中位数分别为 14.175、52.775、61.925 | 与后续 06:37 的 [PTQ 表](matrices.md#batch-dc194b26f2e74104be868a2d7e9865b6)程序指纹不同。另有 1 秒调试结果，不并入 |
| `runs/_batches/` 09:16:57、09:18:49 两组受控交接，Web 上限 12 对/秒，分别开关 ReID，读至 EOF | 共享四次每次检测 360 / 360，独占四次每次 283 / 360 | 无身份评分，只能核对这组回放的功能和帧数 |

同一程序的 `pre-pool/replicate.json` 在 04:15 与 04:33 两次处理 1,210 帧，各有 27,493 个候选，检测和跟踪数组均无差异。另一次[跨版本比较](../../handbook/results/tracking.json)有 673 帧跟踪数组不同。先核对同一版本的重复性，再检查不同版本的轨迹。

## 相机、推流与受控身份

`lab-camera/` 下三次单路实摄均完成。硬件和程序的共同背景见[实验条件](README.md#怎样比较)。每项只有一次，编码、模型、帧率、亲和性和预热配置不同。

| 记录 | 主要条件 | 检测 / 有效帧 | 检测 FPS | 检测 P99 ms |
|---|---|---:|---:|---:|
| `yuyv.json` | 交通 INT8，YUYV，源时间起算 | 150 / 150 | 14.52 | 117.49 |
| `fifo.json` | COCO640 INT8，单路 MJPEG，A76、FIFO，3 + 15 秒，到达时间起算 | 450 / 450 | 30.00 | 73.17 |
| `limited.json` | COCO640 INT8，单路 MJPEG，默认亲和性、限检 15 FPS，2 + 10 秒，到达时间起算 | 150 / 300 | 15.00 | 75.21 |

两次 MJPEG 均为两个单核 Context、防抖开、Trace 开、Web 上限 8 FPS。限检组仍输出 300 帧。`dual-preflight.err` 记录缺少第二台独立摄像头，空结果文件没有性能含义。

`streams-initial/` 与 `hardware/` 下的 `stream_implementation`、`coco_stream` 各有 3 份 `integration_*/report.json`，分别用交通 INT8 与 COCO640 FP16。6 次都验证了 RTSP 解码与重启恢复，WHEP 只验证信令。正常段在主动中断前各编码 725～779 帧，29.80～29.91 FPS，发送错误均为 0。注入慢编码时每次主线仍输出 60 帧，编码 20 或 21，等待替换 39，停机丢弃 1 或 0。编码故障时每次提交 4、编码 3，推流进入 `error`，主线仍输出 60 帧。帧率只计板端编码，观看端的帧率和延迟另测。

`before/handoff-bound-global.json`、`ui/score.json`、`ui-release/score.json` 使用相同受控交接标注和 JPEG 指纹。置信度 0.25、IoU 0.5，全局 IDF1 依次为 0.7700、0.9620、0.9620，未分配 46、9、9，1,296 个跨镜真值对中正确匹配 437、1,089、1,089。早期配置字段不完整，后两次开启 Web。结果不能归因于某一项改动，也不能代替真实跨视角评测。

## 同一份轨迹的两种评分口径

2026-12-29 离线复核了[跨版本对照](../../handbook/results/tracking.json)中的第二份预测，编号 `20261228-073435-video-ee3142c9b5`。交通 FP16，原图 1280 × 720，共 1,210 帧，202 个标注时刻。置信度 0.25、同类 IoU 0.50。复核时仅在内存中把坐标换算为相机适配器所需的 800 × 600，再由适配器还原。没有重新编码视频或执行推理。

| 评分器 | 参与轨迹分配的逐帧候选对 | IDTP | IDF1 | 碎片数 |
|---|---:|---:|---:|---:|
| [现行实验台](../../edgevision/quality.py) | 2,424 | 1,484 | 0.4002 | 235 |
| [BDD 参考适配器](../tools/validate_camera_live.py)，按标注序号 | 2,316 | 1,464 | 0.3948 | 297 |

- 两者都计入 4,400 个真值、3,016 个预测，忽略 18 个预测。TP / FP / FN 均为 2,316 / 700 / 2,084，ID 切换 358 次，抖动样本 1,597 个，最长连续漏检 38 个标注时刻。
- **IDF1** 的分母均为 7,416。实验台用所有同类且达到 IoU 门槛的候选对计算轨迹权重，参考评分器只用逐帧贪心一对一匹配留下的对。两者再做全序列一对一分配。
- **碎片**在实验台按同一段连续可见期内的「命中、漏检、再命中」计数。参考评分器跨越不可见期保留曾经命中的状态。此例多计的 62 次都发生在重新可见后，首次命中前先有漏检。两种分数分列，不能据此推断跟踪器变化。

在项目根目录复核同一预测的哈希、两套计数和评分边界。缺少本机评测包或该次预测时跳过。

```bash
bash scripts/dev.sh --role system python -B -m unittest -v test.python.test_audit_evidence.TrackingConventions
```

## 异常原件和历史追溯

- `before/yolo26s_800x608_fp16.jsonl` 止于帧 1,142，共 1,143 行，没有 `summary`。用 `before/accuracy/` 的完整 1,210 帧对照。`summaries/cores.json` 等空文件不计为测量。
- `consolidated.log` 的 `dual_tracking` 曾因回放批次被主机时钟相位拆分而失败。后续 `release-cpu.log` 中 25 项通过。早期环境核验不符的同一运行在 `pre-pool/default-affinity/verify.json` 复核通过。保留首次异常与复测结果。
- 2026-10-18 的本机 `test/results/20261018/metrics.json` 是历史机器汇总，含 6 份来源记录和对应摘要。字段与报告的对应关系见[采集](capture.md)、[模型](models.md)、[视频与 LK](video.md)。同目录 `migration.json` 含当时 23 次移动、2,741 条文件记录，旧路径和 `source_snapshot` 指向当时状态。旧源码包已退役，这份清单不表示旧文件仍在。核对这两份 JSON 时使用整文件 SHA-256。

```bash
cd test/results/20261018
sha256sum -c <<'SUMS'
cdcd5979b964ea271b79f452c9fec42f264835db0faec43f22b301b7888ac38c  metrics.json
aff5af5aa2f739af97b2e92b982c1685555effb917de2f9e58508c989bd4aa8f  migration.json
SUMS
```

BDD 评测包继续使用自带的 `SHA256SUMS`。额外说明放在包外，防止文档改动导致整包验证失败。早期连续漏检、碎片与抖动的源帧索引问题见[评分边界](capture.md#交通回放的身份与定位)。[当前适配器](../tools/validate_camera_live.py)核对 `frame_map.json` 与步长，保留源帧序号，并用完整标注序号评估连续性。不会据此改写历史分数。
