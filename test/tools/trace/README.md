# 单路相机 Trace 与离线报告

本目录保留单路 `camera_live` 的历史追踪工具和 E01 至 E10 专项矩阵，便于深入核对每一帧的队列、缓冲租约与线程区间。[追踪器验证与实摄](validation.md)和[144 轮回放矩阵](../../analysis/trace.md)中的配置和读数对应早期二进制。新实验的统一入口、比较规则和板端部署见[实验手册](../../../handbook/experiments.md)。

下列命令一律从仓库根目录执行。先用系统 Python 做离线检查，无需模型或摄像头。

```bash
/usr/bin/python3 -B test/python/single_trace_test.py
/usr/bin/python3 -B test/tools/trace/analyze.py --help
```

这项检查在临时目录构造格式测试，验证区间重建、截断诊断、回放续跑、Trace 关闭时的业务日志与离线报告。构造的事件不用于评估硬件性能。

## 准备连续回放

用真实的 800 × 600 MJPEG 清单准备同一批 JPEG 的循环引用。每个位置都有新的序号和固定 30 FPS 的源时间戳，改变了原始时间轴。用这份输入检查处理能力、内存和队列，不用来推断真实时钟同步或跨镜识别精度。`--prepare-only` 完成清单与摘要核对后退出，不启动原生程序。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/trace-source.XXXXXXXX)
/usr/bin/python3 -B test/tools/trace/benchmark.py "$out" --prepare-only \
  --groups E10 --modes paced --fixture test/fixtures/traffic/manifest.jsonl
```

该配置生成 `$out/input/manifest.jsonl`，共 (10 + 600 + 2) × 30 条，覆盖预热、计量及末尾裕量。输出目录会引用原始 JPEG，复用前重新核对各图、清单和长度。详见[双路实测与按分钟分析](../../../handbook/validation.md#连续十分钟回放)。

## 历史样例复核

如本地有 `test/fixtures/trace/`，可离线复核旧版记录。分析器会写入报告和汇总，先复制原始文件到新目录，避免覆盖已有输出。下例使用历史回放，将 `replay` 改为 `camera` 可检查实摄记录。

```bash
mkdir -p test/results
run=$(mktemp -d test/results/trace-review.XXXXXXXX)
cp test/fixtures/trace/replay/{config.json,trace.bin,samples.jsonl} "$run/"
/usr/bin/python3 -B test/tools/trace/analyze.py "$run"
```

查看 `$run/report.html` 和 `$run/frame_metrics.csv`。复核只处理已记录的事件，不使用 NPU，也不会重新执行检测或生成新的性能测量。

## 板上采集与 PC 分析

以下命令需要 RK3588 板端环境和真实 MJPEG 清单。默认使用 `test/fixtures/traffic/manifest.jsonl`，也可改为 `test/fixtures/long/manifest.jsonl` 或自有 800×600 MJPEG 录像。显式选择 COCO80、640×640、INT8 双输出模型。关闭窗口和推流时，输出线程仍做 BGR 转换、跟踪预测和画框。

```bash
bash scripts/dev.sh build
mkdir -p test/results
run=$(mktemp -d test/results/trace.XXXXXXXX)
./yolo_run/build-rk3588/camera_live \
  --replay test/fixtures/traffic/manifest.jsonl --replay-paced on \
  --config yolo_run/config/camera_coco640.yaml \
  --model yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn \
  --preview off --npu-mode split --max-frames 300 \
  --trace-dir "$run/camera" --output "$run/business.jsonl"
bash scripts/dev.sh lab trace "$run/camera" --frame-id 1
/usr/bin/python3 -B test/tools/trace/analyze.py "$run/camera"
/usr/bin/python3 -B test/tools/trace/verify.py "$run/camera" "$run/business.jsonl"
```

`--trace-dir` 必须是新目录。省略时关闭运行时 Trace。`--trace-capacity` 是每个生产线程的记录容量，默认 8192。`--sample-ms` 控制周期采样，默认 250 ms，范围 20–60000 ms。编译期开关为 `-DYOLO_ENABLE_TRACE=OFF`。Trace 和检测 JSONL 使用不同写线程。达到 `--max-frames` 时以已输出画面数停止，额外采集的帧可能进入关闭丢弃计数。

`lab trace` 只读指定的 Trace，适合查看帧生命周期和完整性诊断。`analyze.py` 则在所给目录写入下表的派生文件，重复执行会刷新报告。处理归档前请在工作副本中操作。完整时间线需要在内存中还原并排序全部事件，长测建议先用 `lab trace` 定位帧，再在内存充足的分析机生成 HTML。

离线分析只用 Python 标准库，建议 Python 3.11 或更高版本。复制完整的 `test/tools/trace/` 和待分析的运行目录，保留 `report/` 模板。浏览器可直接打开生成的 `report.html`，其中的 Frame Inspector 列出 Frame ID、校正来源帧、阶段时间及资源占用。Perfetto 可加载 `trace.json`，箭头连接任务发布和接收点。已有本地 Trace Processor 时，可给上面的 `verify.py` 命令追加 `--trace-processor /path/to/trace_processor_shell` 做 SQL 核对。

原始记录可能含本地路径、设备标识、采集时间和线程名。独立报告也含帧统计和时间线。请在授权环境内分析，分享前逐项核对内容。

| 文件 | 内容 |
|---|---|
| `trace.bin`、`config.json` | 原始 48 字节小端定长事件、时钟、资源字典、参数、每个生产者的记录与丢失计数、运行终态 |
| `samples.jsonl` | 采样起止单调纳秒、CPU 各核负载、策略频率、NPU 分核负载及频率、温度、RSS、可读 DDR 时钟 |
| `trace.json` | Perfetto 可读的区间、任务交接、计数器和帧终态。应用线程保留 Linux TID |
| `frame_metrics.csv`、`resource_metrics.csv` | 帧身份、源时钟、分支延迟、阶段区间并集、慢阶段、调度分解及资源变化 |
| `summary.json`、`report.html`、`report.md` | 覆盖率、分支 FPS、P50/P95/P99、实测瓶颈证据、交互式时间线和单帧检查 |

## 线程和租约

```mermaid
flowchart LR
    V["V4L2 DQBUF / 换入备用块并 QBUF"] --> P["压缩包等待槽"]
    P --> M["MPP 提交、取回并检查返回身份"]
    M --> S["NV12 Surface / 解码线程可选防抖"]
    S --> I["检测等待队列"]
    S --> O["画面等待槽"]
    I --> W["三个 Worker 各自 RGA、RGB 输入、RKNN Context、后处理"]
    W --> Q["结果队列"]
    Q --> T["批内排序、水位检查、ByteTrack"]
    T --> O
    O --> R["BGR、预测、画框、画面完成"]
    R --> E["可选编码 NV12、MPP H.264"]
    R --> J["JSONL 写线程"]
    T --> J
```

- 在本例关闭 Web 帧发布的配置下，摄像头用 4 个 V4L2 槽轮换 8 块压缩 DMA-BUF，文件回放的压缩池为 4。真实帧在成功 DQBUF 时分配运行内递增 ID，保留设备序号、flags、纳秒时间戳和 V4L2 队列索引。源序号缺口独立统计。回放用媒体 PTS 做跟踪，Trace 以实际读入时刻测延迟。
- MPP 默认 8 个 NV12 Surface，检测和画面各自保留读租约。每个 Worker 独占一份 RGB 输入，模型外部的三个 Context 可处理不同帧。追踪打开时，预分配的控制块记录占用代次和末次释放。RKNN 导入缓存继续持有底层分配。时间线上池槽标签与 generation 配对。
- 队列在实际发布、取出、替换和取消时记账。校正线程对当前已就绪的结果排序并执行水位检查。实验模式 `--ordered-results on` 按检测任务真正出队的序号交付，等待项最多为在途 Worker 数，输入跳帧不会留下永久空洞。
- Trace 时钟为 `CLOCK_MONOTONIC` 纳秒。记录按生产者序号检查缺失。跨线程 span 和租约用独立 ID 配对。每线程 SPSC Ring 预分配、索引按缓存线隔离，生产和消费用 release/acquire 发布。Ring 满后保留业务进度，正常停止先回收生产者再排空 Collector。截断、缺少 footer、计数不符或区间不完整会进入诊断。
- 报告把采集到检测、采集到画面和整帧结算分别计算。整帧结算等到已提交分支均有结果或明确丢弃。排队与缓冲持有可能重叠，CSV 同时保留阶段时间和跨阶段区间并集。低频样本展示采样时刻。无法观测的 NPU 核执行和 DDR 带宽列为不可用。

## 联合内核追踪

以下可选操作要求现有的 tracefs instance 写权限。只在获准采样的设备执行，读不到 PMU 计数时先查采样文件中的 `unavailable`。示例用回放观察调度。采集 V4L2 事件时，将回放参数换为经确认的 `--device` 节点。

```bash
mkdir -p test/results
run=$(mktemp -d test/results/kernel-trace.XXXXXXXX)
/usr/bin/python3 -B test/tools/trace/kernel.py "$run/camera" -- \
  ./yolo_run/build-rk3588/camera_live \
  --replay test/fixtures/traffic/manifest.jsonl --replay-paced on \
  --config yolo_run/config/camera_coco640.yaml \
  --model yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn \
  --preview off --max-frames 120 --trace-dir "$run/camera" --output "$run/business.jsonl"
/usr/bin/python3 -B test/tools/trace/analyze.py "$run/camera"
```

采集器在 tracefs 下创建独立 instance，选择 `mono`，使用两次带用户态时间上下界的 marker 检查对齐误差，记录各 CPU 的内核丢失统计。调度事件按进程名预过滤，离线按应用记录的 Linux TID 精确匹配。输出包含 `kernel.txt`、`kernel.json` 和按线程读取的 `pmu.json`。PMU 记录 cycles、instructions 和 cache misses 的采样区间及实际计数运行比例，受权限和 PMU 事件支持限制。每次采集只清理本次 instance。

原始 PMU 文件也包含进程启动时的计数。联合时间线仅使用起止均位于应用记录窗口内的 PMU 区间，避免把启动样本画在负时间上。

硬件 API 区间包含调用线程的系统调用和等待。选中 Worker 的 `NPU run` 可查看与内核 Running、Runnable、Sleeping 相交的时长及未覆盖部分。驱动负载读数按采样时刻展示。IRQ 与慢帧的时间重叠只提供进一步核查的线索。

## 重现实验

完整历史矩阵包含 600 秒长测，默认串行执行，可能产生大量原始事件和派生文件。只需短时检查时，将下面的组选项改为 `--groups E01 --modes paced --warmup 1 --seconds 3 --repeats 1`。短窗口只用于确认运行流程。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/coco-trace-matrix.XXXXXXXX)
/usr/bin/python3 -B test/tools/trace/benchmark.py "$out" \
  --groups E01,E02,E03,E04,E05,E06,E07,E08,E09,E10,FP16 \
  --modes paced,unlimited --warmup 10 --seconds 60 --soak-seconds 600 --repeats 3
```

默认使用 `test/fixtures/traffic/manifest.jsonl`。可通过 `--fixture test/fixtures/long/manifest.jsonl` 指定另一组同规格录像。脚本按相同顺序循环原始图像，固定回放间隔为 1/30 秒，保存图像、清单、模型和二进制哈希及 governor。输出中的 `input/` 使用指向原始 JPEG 的符号链接，需保留源文件。没有 Git 元数据的部署包将 `git` 记为 `null`。不限速模式用实际时间结束采集、按媒体 PTS 预测并排空已提交任务。相同配置的公共基线复用同一组重复。

当前版本不限速回放在 FIFO 满时等待。NV12 Surface 用尽时会保留压缩包限时等待，超时计入解码池丢弃。用 `Surface wait` 查看实际等待区间。实摄与定速回放沿用实时丢帧策略。比较最大服务能力时同时查看真实检测 FPS、输出 FPS、有效采集总数和各原因的缺帧数。检测完成、检测被跟踪器接受、画面输出分别记账。

固定速率的 `latest` 与 `baseline` 参数相同，保留 E08 的独立重复以查看运行间差异。优化候选只使用一次这组参数。不限速时 `baseline` 使用 FIFO，`latest` 使用单槽最新帧，两者的丢帧策略不同。

| 实验 | 改变的条件 |
|---|---|
| E01 / E02 | 运行时 Trace 开关。采集到解码的等容量 FIFO 比较 mutex/CV 与 SPSC，后者空满时短睡眠 |
| E03 | 单 Context 使用 mask 1、3 或 7，双 Context 使用 1,2，三 Context 使用 1,2,4。核选择与 Worker CPU affinity 独立 |
| E04 / E05 | 检测 FIFO 深度 1、2、4、8、16，解码 Surface 池 3、6、8、9、12 |
| E06 / E07 | 默认调度与 Worker 固定至 A76 CPU。RGB DMA-BUF 直接绑定与 Cache Sync 后复制紧密 RGB 并调用 `rknn_inputs_set` |
| E08 / E09 | FIFO、丢最旧、单槽最新帧。就绪批校正与按派发序校正 |
| E10 / FP16 | 连续 600 秒的资源、覆盖率与尾延迟。同片段 COCO FP16 对照 |

每轮完成后更新 `comparison.json`。全部结束生成 `comparison.md`、各轮阶段及利用率表 `comparison_metrics.csv`，以及 E10 的逐分钟表 `soak_minutes.csv`。E01 同轮配对比较检测/画面 FPS、P99 和进程 CPU。逐帧覆盖按稳态窗口内进入系统的帧核对，窗口末尾帧继续追踪到终态。浏览器“实验对比”可同时读入多份 `summary.json`。

30 FPS 候选要求三次重复均满足有效输入数＝真实检测数＝画面数，且没有 Trace 丢失或完整性诊断。为容纳实际时钟在窗口边界的抖动，输入数与 `30 × 窗口秒数` 最多允许相差一帧。两条分支分别比较 P99，画面引用的校正帧可在 Inspector 中另查。

用相同命令和输出目录可续跑。脚本复核源清单、每个 JPEG 的实际内容和生成的回放序列，再核对已完成轮次的配置与哈希。续跑部分组时保留其他组的汇总。原始记录完整时可重建缺失的报告。中断的采集保存在 `interrupted/`。每轮的 `business.jsonl` 与目录旁的 JSONL 共享同一份文件数据，复制单轮目录也可重建 Trace OFF 的独立业务统计。Trace OFF 导出的 `trace.bin` 只有文件头，不能用于逐帧 Trace 核验。

以下命令从已有矩阵重新生成对比报告，并按 CSV 核对第一轮定速基线。单轮 JSONL、CSV 和汇总须来自同一完整矩阵。离线 HTML 的“实验对比”只并列已导入的汇总，正式回归请使用[统一实验流程](../../../handbook/experiments.md)。

```bash
/usr/bin/python3 -B test/tools/trace/compare.py "$out"
/usr/bin/python3 -B test/tools/trace/verify.py "$out/paced-baseline-1" \
  "$out/paced-baseline-1/business.jsonl" --from-csv
```

实摄复核使用同样的 10 秒预热和 60 秒采集窗口。以下命令测量整进程限制在 A76 的配置。去掉 `taskset -c 4-7` 即可测量默认 CPU 调度，继续去掉 `--packet-fifo on` 即可测量原有的压缩包替换策略。摄像头协商帧率、成功采集数和设备序号缺口需分别读取。

```bash
mkdir -p test/results
out=$(mktemp -d test/results/camera-coco-int8.XXXXXXXX)
device=$(/usr/bin/python3 -B -c 'from edgevision.scenarios import camera_devices; print(next(iter(camera_devices()), ""))')
for rep in 1 2 3; do
  test -n "$device" || { echo "未找到 USB 摄像头" >&2; break; }
  run="$out/run-$rep"
  taskset -c 4-7 ./yolo_run/build-rk3588/camera_live \
    --device "$device" \
    --config yolo_run/config/camera_coco640.yaml \
    --model yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn \
    --preview off --stream off --stabilize on --core-masks 1,2 \
    --queue-policy latest --infer-depth 1 --surface-count 8 --packet-fifo on \
    --warmup-seconds 10 --benchmark-seconds 60 \
    --trace-dir "$run" --output "$out/run-$rep.jsonl" || break
  /usr/bin/python3 -B test/tools/trace/analyze.py "$run" || break
  /usr/bin/python3 -B test/tools/trace/verify.py "$run" "$out/run-$rep.jsonl" || break
done
```

## 回归与阶段记录

主构建使用 `yolo_run/build-rk3588`。独立兼容构建仍可将 `--test-dir` 指向已配置的 `test/build-rk3588`。`single_trace_format` 为纯 CPU 检查，`single_trace_live` 使用真实回放、MPP、RGA 和 RKNN，缺少真实夹具时会跳过。

```bash
bash scripts/dev.sh build
ctest --test-dir yolo_run/build-rk3588 -j1 \
  -R '^single_trace_(format|live)$' --output-on-failure --no-tests=error
```

| 阶段 | 实现、验证入口 |
|---|---|
| 1 | `yolo_run/metrics/trace.*`、`camera/single/live_*`、`image/image_processing.cpp`、`model/yolo_engine.cpp`、防抖/推流调用点。`verify.py` 核对 JSONL 的实际帧集合、快照来源与 Perfetto 区间 |
| 2 | `test/tools/trace/analyze.py`、`report.py`、`test/tools/trace/report/`。真实样例验证时间游标、资源筛选、跨线程关联和按帧瀑布 |
| 3 | `trace.cpp` 的异步 Ring 和 `camera/single/packet_channel.h`。格式回归覆盖嵌套、同帧分支及截断。硬件回归覆盖环溢出、迟到、复制输入一致性 |
| 4 | `kernel.py`、`pmu.py` 和资源采样器。用时钟界限、调度事件与内核丢失计数审核每次采集 |
| 5–6 | `benchmark.py`、`compare.py` 与[历史板端记录](validation.md)。对照结果按模型、输入方式和重复次数解读 |
