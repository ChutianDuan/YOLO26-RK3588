# 模型开发、部署与质量评估

从仓库根目录运行本页命令。板端使用系统 C++17、OpenCV 和 RKNN Runtime 2.5.0，清单与评估只用系统 Python 标准库。训练和转换命令留给独立 Linux 主机，所需框架和 Toolkit2 不会由板端入口自动安装。

## 先选接口，再选精度

[模型清单](../configs/models/registry.json)记录权重文件、用途、输入尺寸、输出形状、类别表、字节数和 SHA-256。模型 ID 为文件名去掉 `.rknn`。精度名称描述编译策略，不能据此确定张量类型。

| 模型族 | 输入宽高 | RKNN 逻辑输出 | FP16 / INT8 / 混合权重的实测输出类型 | 入口 |
|---|---:|---|---|---|
| [交通 10 类](../yolo_model_rknn/yolo26s_800x608/README.md) | 800×608 | `[1,4,9975]` 和 `[1,10,9975]` | FP16 / INT8 / FP16 | [常规](../yolo_run/config.yaml) · [逐帧评测](../configs/models/traffic_eval.yaml) |
| [COCO 80 类](../yolo_model_rknn/yolo26s_coco/README.md) | 640×640 | `[1,4,8400]` 和 `[1,80,8400]` | FP16 / INT8 / INT8 | [split 配置](../yolo_run/config/camera_coco640.yaml) · 双摄默认 INT8 |
| [COCO E2E](../yolo_model_rknn/yolo26s_coco_e2e/README.md) | 640×640 | `output0 [1,300,6]` | FP16 / FP16 / FP16 | [e2e 配置](../configs/models/coco_e2e.yaml)，图片、视频和单摄 |
| [OSNet x0.25](../yolo_model_rknn/osnet_x0_25/README.md) | 128×256 | `embedding [1,512]` | FP16 / INT8 / FP16 | 双摄 `--osnet-model`，默认 FP16 |

2026-12-28 在 RK3588、Runtime 2.5.0、驱动 0.9.8 上逐个加载 12 份权重。[板端查询报告](results/rk3588-20261228.json)包含逻辑输入、native 输入、元素数、stride、占用及量化参数。同族权重共用类别和几何参数，切换族时同步更换配置。旧版二进制不识别 `output_interface`，只能使用 split 检测模型。

```bash
bash scripts/dev.sh models list
bash scripts/dev.sh models verify
bash scripts/dev.sh build

# 需要空闲 NPU。上面的 build 已通过 test/CMakeLists.txt 构建张量检查程序
bash scripts/dev.sh models probe
```

`models list` 校验清单、类别文件、检测模板和权重大小，`present` 表示这些检查已通过。模板应位于仓库内，输入宽高、类别数、接口、默认权重所属模型族和类别表路径须与登记一致。默认模板启用 letterbox。图片与视频的运行配置仍可按场景覆盖支持的参数。双路使用 [camera_coco640.yaml](../yolo_run/config/camera_coco640.yaml)，预制输入模型基准可选择此配置或[交通 800×608](../yolo_run/config.yaml)，多视频交通模型在规划时另核对 [video_multi.yaml](../yolo_run/config/video_multi.yaml)。完整的运行参数校验仍由 [C++ 配置读取器](../yolo_run/config/app_config.cpp)执行。

`models verify` 进一步校验权重内容，匹配时为 `verified`，失败返回非零。Web 和 CLI 共用 [list_models](../edgevision/models.py)，列出权重无需打开 NPU。[`models probe`](../test/tools/model_probe.cpp) 遍历已核验模型并串行初始化独立进程查询硬件，接受完整版本号 `2.5.0` 及其后带括号构建信息的形式。可通过 `--binary` 指向其他构建目录。`supported` 表示应用已有对应接口，实际部署还需看文件状态、具体场景、推理和精度结果。

### 一幅图的两种 YOLO26 路径

```mermaid
flowchart LR
  A["原帧与宽高"] --> R["RGA 缩放、114 居中填充"]
  R --> B["RGB UINT8 NHWC · DMA-BUF"]
  B --> N["RKNN pass_through=0"]
  N --> S["split · 已解码 boxes 与 sigmoid scores"]
  N --> E["e2e · 图内两阶段 Top-K"]
  S --> K["CPU 两阶段 Top-K"]
  E --> C["逐类别阈值与几何还原"]
  K --> C
  C --> T["原图检测框与可见面积比例"]
  T --> F["ByteTrack"]
  F --> P["双摄按原帧裁剪 person"]
  P --> G["OSNet 与跨镜关联"]
```

1. [YoloEngine](../yolo_run/model/yolo_engine.cpp)通过 `rknn_query` 校验输入输出数量、布局、类型和 INT8 仿射参数。按 native stride 和容量分配 DMA-BUF。应用提交 RGB UINT8，由模型归一化。输入租约覆盖 RGA 写入与 RKNN 推理，注册撤销后才能回收分配。输出预分配并复用，后处理抛异常时也会调用 `rknn_outputs_release`。
2. [split 解码](../yolo_run/model/yolo_postprocess.cpp)先按各候选的最高类别分数选前 300，再给这些候选的类别组合排序、保留前 300。并列分数保持原次序。同一位置可以保留多个类别。框为填充后图像上的 `xyxy`，分数已经过 sigmoid。候选数为步长 8、16、32 三层网格数之和。此路径无 DFL、二次 sigmoid 或 NMS。
3. E2E 只接受显式 `output_interface: e2e`、640×640 等比填充、80 类和已核验的单输出签名。每行是 `x1,y1,x2,y2,score,class_id`。过滤非有限数、越界类别、非整数类别、低分和退化框，保持图内 Top-K 顺序。图内含 CPU 算子，不能据此认定为全 NPU 推理。两种配置误配将拒绝运行。
4. 两条路径都按实际取整后的横纵比例还原坐标，例如 $x=(x_{model}-pad_x)/scale_x$。裁切前后面积比进入 ReID 质量门控。阈值采用 `class_conf_thresholds[class_id]`，空表或该项为 `-1` 时回退到 `conf_threshold`。

<a id="split-scores"></a>

**哪些分数可以直接比较 INT8？** 对紧凑的 split 分数张量，只有非对称仿射量化满足 `zp = -128`、`scale > 0` 且 `255 × scale ≤ 1` 时，才请求 `want_float=0`。此时 `(q - zp) × scale` 单调递增，所有取值都在 [0, 1] 内。先在 INT8 上按类别取最大值，再把候选最大值和入选候选的各类分数还原为浮点。其余分数、框坐标及 E2E 输出都由 Runtime 转为 FP32。

两轮排序前只跳过低于所有阈值的项。类别各自的阈值仍在第二轮 Top-K 后应用。即便只有一个候选入选，第二轮也允许它贡献多个类别。见[分数与排序回归](../test/cpp/dual_live_test.cpp)和[实板 FP32 对照](../test/cpp/coco_model_test.cpp)。

```bash
img=/opt/rockchip/src/rknn_model_zoo/examples/yolo26/model/bus.jpg
sha256sum "$img"
out=$(mktemp -d)
for precision in fp16 int8 fp16_int8; do
  env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/yolo_run \
    --config yolo_run/config/camera_coco640.yaml --input "$img" \
    --model "yolo_model_rknn/yolo26s_coco/yolo26s_coco_$precision.rknn" \
    --output "$out/split_$precision.jsonl"
  env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/yolo_run \
    --config configs/models/coco_e2e.yaml --input "$img" \
    --model "yolo_model_rknn/yolo26s_coco_e2e/yolo26s_coco_e2e_$precision.rknn" \
    --output "$out/e2e_$precision.jsonl"
done
```

[板端单图结果](results/coco-bus-20261228.json)记录输入 SHA-256、六份模型 ID、权重摘要和原始 `frame` 行。2026-12-28 以 RGA 预处理 640×640 的 SDK 示例图，阈值 0.25，六次输出均为 4 个 person 和 1 个 bus。两份 FP16 的类别、顺序、置信度和框逐项相同。量化配置的结果存在坐标与分数差异。单图缺少独立标注，不能由此计算 COCO mAP、认定全量等价或推断吞吐差异。

### 历史 COCO 转换记录与发布范围

2026-12-28 整理资料时，公开副本删除了转换主机的账户和工程根目录前缀。`exports/…` 与 `data/coco128/…` 仅标识当时的导出物和样本，板端程序不会在仓库中查找这些图片或 ONNX。原始文件留在本机私有目录 `test/results/visiontrack_20261228/before/original-reports/`，目录下沿用项目相对路径。下表给出两个版本的文件 SHA-256 前 12 位。

| 文件 | 改动字段 | 原始文件 | 公开副本 |
|---|---|---|---|
| [COCO split 接口](../yolo_model_rknn/yolo26s_coco/yolo26s_coco_interface.json) | 1 处源 ONNX、128 处校准图、3 处 FP32 对照图的路径 | `4b1ff6f0f002` | `8973abcf6f8a` |
| [COCO E2E 转换报告](../yolo_model_rknn/yolo26s_coco_e2e/yolo26s_coco_e2e_report.json) | 3 种精度各 3 处模拟器输入路径 | `e02aca29510d` | `b0841cc42dd0` |

原有样本顺序、文件名、权重摘要、校准图片摘要和模拟器数值均未改动。两份资料中的 3 张对照图都来自 COCO128，文件名均能在 128 张校准图的清单中找到。历史对照只支持核验接口与数值偏差。评估训练后量化（PTQ）的泛化精度，需要单独准备带标注、未参与校准的数据。新转换入口按文件内容摘要检查验证与校准图片是否重复，见[转换与量化](#转换量化与模拟器对照)。

分发前分别确认模型权重、训练集、标注及示例图的使用范围。原始数据、身份标签、板端本机实验和主机绝对路径留在本地。随库的 [12 份权重清单](../configs/models/registry.json)用于确认实际部署的文件版本。

### OSNet 的输入与输出

**可复现边界。** 2026-12-28 在此板卡核对时，`/home/OSNet` 不存在。仓库保留 [OSNet 权重目录](../yolo_model_rknn/osnet_x0_25/)、三份 RKNN、摘要、[特征提取器](../yolo_run/model/osnet_engine.cpp)与[跨镜关联器](../yolo_run/tracking/person_reid.cpp)。`camera_multi_live` 和 `edge_model_probe` 链接工程的 `yolo_reid`，板端运行不依赖外部 OSNet 源码目录、PyTorch 或 torchreid。早期数据见[双路回放与身份交接](../test/analysis/capture.md#双路回放与身份交接)。交接夹具和原始输出不随源码分发。

随权重说明记录其来源为 WILDTRACK 微调第 5 轮。原始训练工程、数据划分、`best.pth`、浮点 ONNX、28 张独立验证裁剪及当时的逐层量化配置未随这些权重提供。以下主机流程用于新训练和新导出。要复刻原权重，仍需从授权来源取得原训练工程、依赖版本、各阶段检查点、校准集和验证集，逐项核验。

[裁剪器和关联器](../yolo_run/tracking/person_reid.cpp)使用同一源帧上的行人检测，要求分数至少 0.30、宽高至少 16×32、可见面积至少 50%。BGR 裁剪双线性缩放为 128×256 后转 RGB，直接缩放，不加 letterbox。[OsnetEngine](../yolo_run/model/osnet_engine.cpp)以连续的 98,304 字节 UINT8 提交，模型处理像素归一化。输出经 Runtime 转为 512 个浮点数，拒绝无效向量，再做 L2 归一化。全 INT8 的 `embedding` 实测 `zp=-128`、`scale≈0.098668`，应用层不应再乘一次 scale。

局部轨迹按采集时刻更新，近 3 秒内最多使用 3 个单位向量，求和后重新归一化。全局 ID 关联每路至多一位局部所有者。新观测对侧历史匹配和同批匹配使用余弦门槛 0.65。详见[双摄调度和事件格式](../yolo_run/deploy/DUAL_CAMERA.md)。每次更换权重都应重新启动相应运行，不能跨模型复用特征缓存。

```bash
osnet=yolo_model_rknn/osnet_x0_25
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/edge_model_probe cosine \
  configs/models/bus_crops.json "$osnet/osnet_x0_25_fp16.rknn" \
  "$osnet/osnet_x0_25_int8_fp16.rknn" "$osnet/osnet_x0_25_int8.rknn"
```

[裁剪清单](../configs/models/bus_crops.json)取上述 COCO split FP16 实测的 4 个行人框，依赖同一 SDK 图像路径。也可用本地 JSON 数组，每项含 `image` 和可选的原图 `xyxy`。相对路径以清单目录为准，省略 `xyxy` 表示整幅行人裁剪。上限 4096 项、清单 1 MiB。工具逐个打开 Context，只保留对照组单位向量，输出按同一裁剪计算的余弦统计，不保存外观特征。

| 2026-12-28 板端输入 | 混合对 FP16，均值 / 最小值 | INT8 对 FP16，均值 / 最小值 |
|---|---:|---:|
| SDK 示例图 4 个裁剪 | 0.992871 / 0.991488 | 0.992531 / 0.991238 |
| 本地交接夹具 3 个裁剪 | 0.993699 / 0.993241 | 0.993222 / 0.993004 |

[余弦统计](results/osnet-cosine-20261228.json)只衡量换精度后同框向量的变化。现场同人、异人分布、跨镜召回和误关联均需独立标注。历史 28 张裁剪的模拟器对照采用 FP32 ONNX 基准，数据与这里不同。

报告中的 `handoff_truth_sha256` 绑定[交接工具](../test/tools/handoff.py)生成的真值，摘要前缀为 `2e5c1d4e4a1f`。每路 `sources` 同时记录清单摘要 `manifest_sha256` 和有序帧内容摘要 `jpeg_sequence_sha256`。本次用绑定真值对应的 3 个交接裁剪及上述 4 个行人框重跑，复核两份量化权重的余弦均值与最小值。

## 用原始帧序号验证检测、跟踪和交接

[输入解析](../edgevision/quality_io.py)按 `(camera_id, source_sequence)` 对齐标注和预测，忽略未标注帧。缺少整个标注时刻的预测默认报错。显式加 `--allow-missing` 后按空结果计入漏检，并在 `input.missing_scored_as_empty` 单独统计。仅有空检测框的真实检测帧始终是有效输出。标注与日志 SHA-256、阈值、已覆盖帧数、关联回填数等进入 JSON 报告。输出文件必须为新路径，省略 `--output` 时写标准输出。

评分拒绝失败、中断、部分完成的摘要，以及摘要数值与实际事件计数矛盾的文件。单摄原生头需要对应的 `summary`，多视频原生头需要同通道的 `output_end`，计数包含重复输出帧。终止记录之后不能再写数据。`input.terminal=null` 表示日志内没有结束凭据，常见于摘要单独存储的双摄事件或旧版无文件头结果。双摄及多视频按原生目录保留的 `summary.json` 会一并检查，结果记录在 `input.sidecar_checked`。[lab evaluate](experiments.md#回归与精度) 还会检查实验整体状态和完结时记录的预测日志哈希。

双摄摘要按相机核对全部关联事件与窗口内检测次数，包含未标注时刻的记录。定长测试如果未覆盖计量窗口，不能用于评分。非定长回放自然结束时 `full_window=false` 是正常状态。旧摘要缺少的计数项不会补零，实际核对范围以现存字段为准。

自有标注可在每项 `sources` 中添加 `source_sha256`，值为导入前源文件的 64 位十六进制 SHA-256。BDD 评估包使用 `manifest.video.sha256`。实验评分将它与文件输入指纹或新导入清单里的原始视频哈希核对，声明了来源但缺少可核对证据时拒绝挂接。独立 `quality evaluate` 只能核对日志中实际存在的来源字段，旧文件若无此信息会在 `input.source_binding` 按通道记录 `verified=false`。请人工核对未绑定的素材，不要仅凭同分辨率与帧序号推断来源。

MJPEG 回放标注还可在各相机的 `sources` 条目中成对声明 `manifest_sha256` 和 `jpeg_sequence_sha256`。前者校验清单原始字节，后者把每帧 JPEG 的 32 字节 SHA-256 摘要按清单顺序连接，再计算整体 SHA-256。重复帧也逐次计入。两个值与原始视频的 `source_sha256` 独立。声明后，即使使用 `--allow-missing`，也必须提供能核对这两个值的证据。

- 独立评分按相机 0、1 的顺序重复指定 `--manifest`，逐路核对文件和图片。结果中 `input.source_binding` 标注 `manifest_evidence=provided`。此项证明所提供的回放输入匹配标注，原生日志与这些输入的对应关系仍需人工确认。
- `lab evaluate` 直接核对运行时保存的输入指纹与完成时的预测日志摘要，结果标注 `manifest_evidence=experiment`。没有这些指纹的旧实验无法直接挂接带回放指纹的标注，可用原始日志和配套清单做独立评分。旧标注未声明这两项时沿用原有读取方式。

| 来源 | 源序号 | `detection` 模式 | `tracking` 或 `global` 模式 |
|---|---|---|---|
| 图片、视频 | `frame_index` | 仅 `is_detection_frame=true` 的 `detections` | 视频 `frame.tracks` |
| 单路 YUYV | `sequence` | `frame.detections` | 仅逐帧检测 |
| 单摄及单路回放 | `sequence` | `detection.detections` | `frame.tracks`，含预测时刻 |
| 多路视频 | `channel_id + source_frame_index` | 各路 `detection` 事件 | `frame.tracks`，跳过标为重复的输出帧 |
| 双摄 | `camera_id + source_sequence` | 原图 `det_xyxy` | 原检测的 `local_id` 或 `global_id` 与对应 `association` |

多路回放可用 `--channel 2` 把一份单摄真值对齐到通道 2。开启单路防抖时，按该帧 ROI 反解回原图。旧回放如将整幅图从 1280×720 拉伸到 800×600，可显式加 `--stretch`。裁剪、转向、透视变换和时间偏移需先换算标注。输出索引、`pair_id` 和时间戳不能替代源序号。文件视频中的 `async_corrected` 框已经过运动补偿，检测评估会拒绝此类输出，可改用跟踪评估或重新执行逐帧检测。

新导入的 `letterbox_800x600` 回放在头部记录原始宽高和精确的 `content_xywh=[x,y,w,h]`。标注使用原始视频坐标时，评分先还原防抖 ROI，再将坐标裁到内容区，减去补边偏移并按实际缩放比例反算。完整落入补边的框匹配不到真值，检测模式仍将其计为误检。报告中的 `letterbox_inverted_frames` 只统计实际移除补边的标注帧。原生 800×600 或已经在回放画布上标注的坐标无需反算补边。早期清单若缺少精确内容区，不能用 `--stretch` 猜测原始坐标，请重新导入或换用画布标注。

### 自有标注

下例只说明 JSON 格式。`width`、`height` 为解码后原图宽高。每个 `bbox` 为图内像素坐标 `[x1,y1,x2,y2]`，右下角严格大于左上角。`classes` 列出已完整标注的模型类别，其他类别的预测单独计数并排除。负样本需要 `objects: []`。困难目标可写 `"ignore":true`。跟踪要求普通目标有 `id`，跨镜评估要求至少两路、仅 `0=person`、真实身份 ID 在各路保持一致，同路同帧不得重复。

```json
{
  "schema_version": 1,
  "name": "annotation-format-example",
  "classes": {"0": "person"},
  "sources": [
    {"camera_id": 0, "width": 800, "height": 600},
    {"camera_id": 1, "width": 800, "height": 600}
  ],
  "frames": [
    {"camera_id": 0, "source_sequence": 20, "objects": [
      {"class_id": 0, "id": "P", "bbox": [100, 80, 168, 322]}
    ]},
    {"camera_id": 1, "source_sequence": 52, "objects": [
      {"class_id": 0, "id": "P", "bbox": [690, 86, 758, 369]}
    ]}
  ],
  "links": [{"class_id": 0, "group": "handoff", "a": [0, 20, "P"], "b": [1, 52, "P"]}]
}
```

可选 `links` 指向两路已标注的端点，格式为 `[相机, 源序号, 真值 ID]`。同 ID 检查身份延续，异 ID 检查误合并。请事先选定可见时刻，避免按预测结果挑选容易通过的帧。可选 `group` 长度为 1～32 个字符，以小写英文字母开头，其余使用小写英文字母、数字或单个分隔连字符。旧标注缺少此字段时归入 `ungrouped`。

`global` 报告的 `links` 按原顺序保留各条 `group`、`a`、`b`、`expect_same`、`status`、`gid_a` 和 `gid_b`。报告端点缩写为 `[相机, 源序号]`，真值 ID 留在标注中。`gid_a` 与 `gid_b` 只展示匹配到的非负整数预测 ID，上限为 `2^53−1`。未匹配、带前导零、超界或非规范十进制字符串都显示 `null`。身份比较仍使用完整的 ID 值，两个不同字符串不会因为显示为 `null` 而判成同人。

`link_groups` 对每个存在的组分别给出三个计数。两端都匹配到有全局 ID 的检测时，同异关系符合真值记 `correct`，反之记 `wrong`。任一端漏匹配或没有全局 ID 就记 `missing`。比较组内正确比例时用三项之和作分母，并另看漏匹配占比，防止只统计已分配 ID 的容易样本。逐条报告有助于回到相应帧复核，同一帧可能参与多个检查。

新版在缺失的观测端点给出 `missing_a` 或 `missing_b`。`missing_endpoints` 按端点汇总，同一次观测参与多对时会重复计数，任意一对最多有两个缺失端点。依次检查以下条件，保留匹配走得最远的一项。

| 记录值 | 能从预测与真值确定的事实 |
|---|---|
| `no_frame` | 该相机的对应源帧没有检测记录，需核对采集、配对、替换或日志丢失 |
| `no_box` | 有检测帧，未找到同时满足类别、置信度和 IoU 的框 |
| `no_local_id` | 存在合格框，均没有局部身份 |
| `no_global_id` | 至少一个合格框有局部身份，均没有已分配或精确回填的全局身份 |
| `assignment_conflict` | 有带全局身份的合格框，在按 IoU 一对一匹配中已分给其他真值 |

不能把所有缺失都算作 OSNet 识别错误。旧报告没有这些细项，依然可以查看原来的正确、错误和缺失计数。

### 双路交接夹具

本机 `test/fixtures/handoff/` 中的交接素材不随公开仓库分发。[handoff.py](../test/tools/handoff.py)只读取指定版本的 5 个 JPEG 和 2 份清单，逐文件验证哈希后写出带回放指纹的真值与裁剪清单。两路各有 180 个源时刻，合计 123 个带行人的时刻。A 在第一路出现，镜像、缩放后的 A 和另一人 B 依次在第二路出现。`links` 用相机 0 的第 35 号源帧与相机 1 的第 104、179 号源帧分别检查同人交接与异人误合并。三个静态画面经手工检查，只覆盖主要人物，不代表独立实拍多摄数据。

```bash
clips=test/fixtures/handoff
out=$(mktemp -d)
bash scripts/dev.sh --role system python -m test.tools.handoff "$clips" "$out/labels"
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/camera_multi_live \
  --replay "$clips/a/manifest.jsonl" --replay "$clips/b/manifest.jsonl" \
  --schedule shared --reid on --preview off --benchmark-seconds 0 --output-dir "$out/replay"
for mode in detection tracking global; do
  bash scripts/dev.sh quality evaluate --truth "$out/labels/truth.json" \
    --predictions "$out/replay/events.jsonl" --mode "$mode" --allow-missing \
    --manifest "$clips/a/manifest.jsonl" --manifest "$clips/b/manifest.jsonl" \
    --output "$out/$mode.json"
done
```

### BDD 同源双路行人身份压力检查

[paired_bdd.py](../test/tools/paired_bdd.py)把同一份 BDD100K MOT 视频的标注映射到两路独立回放。相机 0 和 1 使用**同一份 JPEG 清单、同一时间线和相同视角**，各自运行检测与跟踪，共用跨镜关联。这个设置适合排查密集行人、框重叠、异步派发和身份误合并。它无法验证真实摄像头的曝光同步、不同视角下的身份识别或现场交接效果。

下例需要本地 BDD 包和原始视频。已有完整定速清单时可跳过导入，直接给 `manifest` 赋值。导入时选用包中记录的解码帧数与帧率。生成标签只读取包、清单和图片，在一个新文件中写入真值，标准输出给出标注帧数、检查条数与各组样本量。运行双路实验才会调用 MPP、RGA 和 RKNN。

```bash
bdd=test/rknn_video_compare_20261018_002d290d
out=$(mktemp -d)
bash scripts/dev.sh media import "$bdd/video/002d290d-90f2bab2.mov" \
  --frames 1210 --fps 30.10699178900224 > "$out/clip.json"
clip=$(/usr/bin/python3 -B -c 'import json,sys; print(json.load(sys.stdin)["id"])' < "$out/clip.json")
manifest="media/$clip/manifest.jsonl"
/usr/bin/python3 -B -m test.tools.paired_bdd "$bdd" "$manifest" "$out/truth.json"
```

使用 `--single` 可只生成相机 0 的行人标注，保留相同的忽略区域，不产生跨镜检查。可用这组真值对照[完整采样与双路实时回放](validation.md#量化与缺帧各影响多少召回)。

脚本复用 BDD 标签与原始帧映射校验。原 MOV 文件字节、包声明和清单里的 `source_sha256` 必须一致。每张图的文件名、连续源序号和固定时钟必须覆盖完整视频，包括最后一个标注时刻之后的帧。检查还覆盖原图尺寸、补边区域和 JPEG 基线帧头中的 800×600 尺寸。脚本按帧计算 JPEG 摘要，再用实验入口的校验器复查有序摘要和清单摘要，两路真值使用相同的输入指纹。

新导入清单在每一行写入 JPEG 的 `sha256`，创建标注与实验启动前均核对该摘要。只有原视频哈希的旧清单仍可读。首次为它生成标注时建立的图片指纹只能用于后续比对。哈希不能证明转码后的图像与原视频逐像素一致，标注脚本也不解码压缩内容。建议导入后立即生成真值并保留清单及标签摘要。原图框由评分器按清单中的 `content_xywh` 反算，无须 `--stretch`。

只使用 `class_id=0` 的普通行人，保留行人 `Crowd` 与 `other person` 的忽略区域。其余类别不参与行人匹配。脚本保留所有标注时刻，包含没有普通行人的时刻。下表所有检查都先按真值生成，每条从相机 0 指向相机 1。

| 组名 | 两端如何选取 |
|---|---|
| `clear-same` | 同一时刻同一人，原始属性 `Occluded=false` |
| `occluded-same` | 同一时刻同一人，原始属性 `Occluded=true` |
| `overlap-different` | 同一时刻两个不同人的框有正面积交集。每对分别检查 A→B、B→A，期望 ID 不同 |
| `crossing-same` | 相邻两个标注时刻都有这两人，至少一个时刻两框重叠，横向中心先后顺序严格翻转。每名相关行人在本次转换中只检查一次，比较前后时刻同一人的 ID |
| `reappeared-same` | 同一人中间至少缺席一个标注时刻，比较消失前最后一次和恢复后第一次有效标注 |

横向换序只作为交汇的几何代理。标注中断可能包含遮挡、离场或标注差异。未标注的中间视频帧不视为缺席。以下命令跑到回放 EOF，显式让缺少检测结果的标注帧按空结果计分。另可把同一清单作为两个 `--manifest` 传给独立评分入口。

```bash
bash scripts/dev.sh lab run dual-replay --input "$manifest" --input "$manifest" \
  --set benchmark_seconds=0 --set reid=true --set schedule=shared --set web_fps=0 > "$out/run.json"
run_id=$(/usr/bin/python3 -B -c 'import json,sys; print(json.load(sys.stdin)["run_id"])' < "$out/run.json")
bash scripts/dev.sh lab evaluate "$run_id" --truth "$out/truth.json" \
  --mode global --allow-missing > "$out/global.json"
/usr/bin/python3 -B -c 'import json,sys; print(json.load(sys.stdin)["link_groups"])' < "$out/global.json"
```

比较外观精度时，保持 YOLO26 COCO INT8、共享调度和 Web 每秒 8 对上限不变，用同一输入正反顺序各跑一次。每次结果都用上面的真值评分。限频只影响 Web 画面发布，不限制检测与跟踪。

```bash
bash scripts/dev.sh lab batch dual-osnet --clip "$clip" --clip "$clip" --repeat 2 > "$out/batch.json"
/usr/bin/python3 -B -c 'import json,sys; print(*(r["run_id"] for r in json.load(sys.stdin)["results"] if r["status"]=="completed"),sep="\n")' \
  < "$out/batch.json" | while read -r run_id; do
  bash scripts/dev.sh lab evaluate "$run_id" --truth "$out/truth.json" --mode global --allow-missing > "$out/$run_id.json"
done
```

无需录像的 CPU 回归可运行 `bash scripts/dev.sh --role system python -m unittest test.python.test_models_paired`。用例仅验证标签、摘要、时间线、分组和评分契约。

### 交通模型的逐帧对照

本地包 `002d290d-90f2bab2` 属于 BDD100K MOT 训练集，可用于后端一致性比较和上节的同源双路压力检查，无法说明独立测试集上的泛化能力。按 MOV 旋转信息解码应为 1280×720，共 1,210 帧，202 个标注时刻，源序号为 `0,6,...,1206`。下列单视频检测评估校验原标注哈希、`frame_map.json` 与步长，仅统计包声明的 8 个标注类别。请用交通 10 类权重，避免把 COCO 类号套到 BDD 名称上。

```bash
bdd=test/rknn_video_compare_20261018_002d290d
out=$(mktemp -d)
for model in yolo26s_800x608_fp16 yolo26s_800x608_int8 rk_kl_divergence_hybrid_13; do
  env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/yolo_run \
    --config configs/models/traffic_eval.yaml --input "$bdd/video/002d290d-90f2bab2.mov" \
    --model "yolo_model_rknn/yolo26s_800x608/$model.rknn" --output "$out/$model.jsonl"
  bash scripts/dev.sh quality evaluate --truth "$bdd" --predictions "$out/$model.jsonl" \
    --mode detection --confidence 0.25 --candidate-floor 0.001 --output "$out/$model.json"
done
```

[逐帧配置](../configs/models/traffic_eval.yaml)设 `video_detect_fps: 0`、`video_tracking: false`、`video_model_async: false`，导出低阈值候选。旧版二进制需要在同目录另存配置并删除 `video_tracking` 一行，旧路径仍会执行跟踪。该差异影响 CPU 开销，不能用于宣称纯推理提速。跟踪评估请另用启用跟踪的配置并选择 `--mode tracking`，不要混用低门槛候选的 mAP 配置。

查看[逐帧检测对照](validation.md#检测一致性与模型精度)时，`predictions_sha256` 依次对应旧、新两份完整日志。`changed_detection_arrays` 仅比较每帧的 `detections`，跟踪结果或摘要字段不同也会改变整份日志的哈希。检测对照报告里的 `source_sha256`、`model_sha256` 与 `binary_sha256` 取自新实验。旧版若没有输入指纹，需要另外保留原始素材、权重、配置和程序摘要核对。不能从检测数组相同推断跟踪质量、量化算法优劣或性能。

历史 FP32 预测可直接复算，命令不会重新跑模型。

```bash
bdd=test/rknn_video_compare_20261018_002d290d
bash scripts/dev.sh quality evaluate --truth "$bdd" \
  --predictions "$bdd/baseline/fp32_predictions.jsonl" --candidate-floor 0.001
```

该旧文件明确声明 `inference_subset=annotated_frames_only`，摘要的 `frame_count=1210` 表示解码帧数，实际写出的 202 条预测必须与 `inference_count` 及标注数量相等。复算核对了摘要中的 `video_sha256` 和 `candidate_score_floor`。普通目标 4,400 个，置信度 0.25、IoU 0.5 下 TP/FP/FN 为 2,497 / 1,446 / 1,903，忽略 20 个候选。mAP50 为 0.485791，mAP50:95 为 0.244811。以上仅校验新旧统计口径，不能替代当次板端测量。

### 指标与边界

- [检测质量](../edgevision/quality.py)默认在置信度 0.25、IoU 0.5 统计 TP、FP、FN 和精确率、召回率、F1。按同类分数降序，匹配同帧可用的最大 IoU，先匹配普通真值，再处理忽略区。只有显式声明 `--candidate-floor` 不高于 0.001 且不高于工作阈值才计算 AP。每个被评类别采用其非负 `class_conf_thresholds` 覆盖值，否则沿用 `conf_threshold`。若还记录了独立的 `candidate_score_floor`，取二者较高值。只有实际门槛高于本次所需下限时才拒绝该评分。无门槛元数据的历史文件需核查原配置后再声明。
- AP 使用分数至少 0.001 的候选，每类在 101 个召回点取精确率包络。mAP50:95 对 IoU 0.50 至 0.95 每隔 0.05 取值，再对有普通真值的类别取均值。继承模型每帧 300 个候选的上限。忽略区采用 IoU 规则，此处是项目对照口径，不等同于官方 COCO 评测。
- 跟踪逐帧按同类 IoU 降序一对一匹配。`MOTA = 1 − (FN + FP + ID 切换次数) / GT`。每个相机独立统计 ID 切换。同一段连续可见期内，命中后漏匹配再找回计一次碎片，`longest_miss_labels` 单位是标注时刻数。抖动取连续命中同一 ID 的相邻标注中心残差之差的欧氏距离，单位像素。
- `IDF1 = 2 × IDTP / (预测目标总数 + 真实目标总数)`。所有满足同类和 IoU 门槛的匹配累加为轨迹对权重，按连通分量用匈牙利算法做全序列一对一最大权匹配。局部模式隔离相机命名空间，跨镜模式共享全局 ID。缺少 ID 的框计入 `unassigned`，无法抵消真值漏检。无有效分母时返回 `null`。
- 单路专项脚本记录的 `tracking_evaluator=bdd_reference` 对候选对与可见性中断有不同约定。历史 IDF1 和碎片数须按评分器分组，见[同一份轨迹的两种评分口径](../test/analysis/evidence.md#同一份轨迹的两种评分口径)。
- 异步关联严格核验 `(camera_id, frame_id, det_id)`、源序号、局部 ID、原图框和分数，只回填对应的检测，避免提前给尚未关联的历史轨迹加分。若检测与关联都记录了 `timestamp_ms`，两者指向同一源帧，差值不得超过 0.001 ms。旧日志缺少一侧时刻时仍可按其余字段回填。OSNet 完成和关联结算允许晚于源帧。
- `cross_camera_pairs` 统计不同相机上同一 ID 的所有无序观测对，按真值身份和预测身份均一致且两端都匹配来计算 TP。它覆盖整个标注时间段，长轨迹权重更大。特定交接应同时看 `links`。曝光同步和采集丢帧仍需另看设备日志。

## 独立 Linux 主机上的模型开发

[主机工具](../model_lab/__main__.py)使用本地已授权的数据、可信权重和现有 Python 3.10+ 环境。可只复制源码、配置、类别表与所需训练资料，清单中缺少板端 RKNN 文件不会阻止训练和转换。每个输出目录必须全新。不同阶段可切换 Python 环境，保留各自的包版本与报告。训练、导出、转换和部署依次检查，某步失败时不要把目录内的中间文件用于部署。

| 阶段 | 需要的现有依赖 | 可审查的输出 |
|---|---|---|
| YOLO26 训练和导出 | PyTorch、支持 [YOLO26](https://docs.ultralytics.com/models/yolo26/) 的 Ultralytics、PyYAML，导出时用 NumPy、OpenCV、ONNX、ONNX Runtime | `data.resolved.yaml`、`training.json`、训练目录、`one2one.onnx`、`model.onnx`、`export.json` |
| OSNet 训练和导出 | 支持 `torch.load(weights_only=True)` 的 PyTorch、含 [osnet_x0_25](https://github.com/KaiyangZhou/deep-person-reid/blob/master/torchreid/models/osnet.py) 的 deep-person-reid、OpenCV，导出时加 NumPy、ONNX、ONNX Runtime | `training.json`、`best.pth`、`model.onnx`、`export.json` |
| 原生量化 | 独立 Linux 主机中的 RKNN-Toolkit2 2.5.0、NumPy、OpenCV、ONNX、ONNX Runtime | 新 RKNN 和 `conversion.json`，含源图哈希、精度请求、校准与验证集摘要、模拟器输出偏差 |

### YOLO26 检测训练、微调与导出

按 [Ultralytics 训练数据约定](https://docs.ultralytics.com/modes/train/)准备本地 YAML 和图片标签，不写 `download`。`names` 与 [交通分类表](../yolo_run/deploy/classes.json)或 [COCO 分类表](../yolo_model_rknn/yolo26s_coco/yolo26s_coco_classes.json)逐项一致。`--initial` 传本地模型 YAML 时从结构开始训练，传本地 `.pt` 时做微调。下例路径需替换为主机上的实际路径。

本项目的 [YOLO 训练入口](../model_lab/train.py)按以下约定核对数据来源。

- `path` 是本地数据根目录。相对路径从 YAML 真实文件所在目录解析，省略时使用该目录。`train` 和 `val` 必填，均可填写一个本地目录、图片清单文件或非空路径列表。相对条目从 `path` 解析。`validation` 可替代 `val`，两者只能出现一个。
- 训练前检查显式条目存在且路径非空，解析 `.`、`..` 和软链接。相同文件系统中的同一文件或目录只允许出现一次，包括同一划分内的重复和硬链接别名。训练器读取输出目录里的绝对路径配置 `data.resolved.yaml`。原始 YAML 不变。`training.json` 中的 `data_manifest_sha256` 和 `resolved_data_sha256` 分别记录原始配置与解析后配置的文件摘要。
- 这一步不会递归检查目录、展开图片清单或逐一校验 YOLO 图像和标签。父子目录重叠、不同清单引用相同图片、重新编码的副本与连续相邻帧仍可能泄漏。准备数据时请按采集相机、地点和原始片段分组，按任务要求划分独立训练、验证和测试集，另存各组图片与标签的内容清单。涉及身份时，要把同一人在各路出现的样本放在同一划分，验证与测试的查询、图库可分别包含该划分内同一人的跨相机样本。

```bash
python3 -m model_lab train --family traffic --initial /data/models/yolo26s.pt \
  --data /data/traffic/data.yaml --epochs 50 --batch 8 --seed 7 --device cpu \
  --out /data/runs/traffic-training

python3 -m model_lab export --family traffic \
  --weights /data/runs/traffic-training/training/weights/best.pt \
  --samples /data/traffic/validation.txt --out /data/runs/traffic-export
python3 -m model_lab check --family traffic --onnx /data/runs/traffic-export/model.onnx
```

交通训练使用 800 的训练尺寸，静态导出高 608、宽 800。COCO 使用 `--family coco` 和相应数据，导出 640×640。[导出器](../model_lab/export.py)校验 [Detect one-to-one 头](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/nn/modules/head.py)、`reg_max=1` 及类别顺序，用 [Ultralytics ONNX 导出](https://docs.ultralytics.com/modes/export/)生成 batch=1、opset 17 的图。再复用[原有图提取代码](../yolo_model_rknn/yolo26s_coco/yolo26s_coco_postprocess.py)，找出唯一符合条件的已解码框与 sigmoid 分数分支，生成双输出模型。用相同的验证图检查 CPU Top-K 与单输出 ONNX 在 0.25 分数以上的结果，验证集无阳性时失败。这里只生成 split 部署图。已有 E2E RKNN 的混合层方案保留在[原始转换目录](../yolo_model_rknn/yolo26s_coco_e2e/)中。

### OSNet 分类训练和跨镜检索

数据为已经裁出的行人图。每行 JSON 的 `image` 相对清单位置，`identity` 为真实身份，`camera_id` 为非负整数，`split` 取 `train`、`query` 或 `gallery`。下面仅展示字段，不提供训练素材。

```jsonl
{"image":"train/a.jpg","identity":"A","camera_id":0,"split":"train"}
{"image":"train/b.jpg","identity":"B","camera_id":1,"split":"train"}
{"image":"query/c0.jpg","identity":"C","camera_id":0,"split":"query"}
{"image":"gallery/c1.jpg","identity":"C","camera_id":1,"split":"gallery"}
{"image":"gallery/d1.jpg","identity":"D","camera_id":1,"split":"gallery"}
```

[训练器](../model_lab/train.py)检查图片内容去重、训练身份至少两个、训练与验证身份隔离。每条查询先剔除同相机的全部图库样本，剩余图库必须同时包含同人正例和异人负例才参与验证。否则，只有同人候选时任何排序都会获得满分。跳过的查询分别计入 `queries_without_positive` 和 `queries_without_negative`，合计为 `skipped_queries`。若没有任何可评估的查询，训练开始前就会拒绝这份清单。

微调时严格加载 `state_dict`，重建对应新身份集的分类头。省略 `--initial` 时用随机初始化的 OSNet x0.25。训练使用交叉熵和 Adam，按轮报告验证 Rank-1 与 mAP，取 mAP 最佳轮。应另留独立测试集，避免把选模型的验证集作为最终泛化成绩。

```bash
python3 -m model_lab train --family osnet --data /data/reid/crops.jsonl \
  --initial /data/models/osnet_x0_25.pth --osnet-lr 0.0003 --epochs 5 --batch 8 --seed 7 \
  --out /data/runs/osnet-training
python3 -m model_lab export --family osnet --weights /data/runs/osnet-training/best.pth \
  --samples /data/reid/validation.txt --out /data/runs/osnet-export
```

OSNet 导出时将 RGB 均值 `[0.485,0.456,0.406]` 和标准差 `[0.229,0.224,0.225]` 放在 ONNX 图内，输入仍需除以 255。逐图检查 PyTorch 和 ONNX 的 512 维输出，拒绝零范数向量。板端只提交 UINT8，除以 255 由 RKNN 的输入配置执行。

### 转换、量化与模拟器对照

`--samples` 和 `--calibration` 为每行一张图片路径的文本文件，相对路径基于各自清单所在目录。固定导出和转换时的验证图内容及顺序，校准图不得与其有相同文件内容。按相机、照度、运动、遮挡和目标尺寸选择代表样本。YOLO 传完整图片，OSNet 传行人裁剪。切到主机的 Toolkit2 2.5.0 环境执行。

```bash
python3 -m model_lab convert --source /data/runs/traffic-export \
  --precision fp16 --samples /data/traffic/validation.txt --out /data/runs/traffic-fp16
python3 -m model_lab convert --source /data/runs/traffic-export \
  --precision int8 --algorithm kl_divergence --calibration /data/traffic/calibration.txt \
  --samples /data/traffic/validation.txt --out /data/runs/traffic-int8
python3 -m model_lab convert --source /data/runs/osnet-export \
  --precision auto-hybrid --calibration /data/reid/calibration.txt \
  --samples /data/reid/validation.txt --out /data/runs/osnet-auto
```

[转换器](../model_lab/convert.py)先核对导出报告和 ONNX 哈希，要求内嵌权重、静态 FP32 NCHW 接口与部署配置一致，拒绝已量化的 QDQ 图和带 Top-K、NMS 的图。校准图以相应几何预处理后临时写为无损 PNG，Toolkit2 目标为 `rk3588`，均值为 0，标准差为 255。按相同验证图片运行主机模拟器，报告框和分数的平均绝对误差或特征余弦。`auto-hybrid` 由工具自动选层，不复刻历史混合权重的逐层配置。主机和板端的 letterbox 尺寸在半像素时都向上取整，例如 1280×724 输入 800×608 画布时有效区域为 800×453，上方补 77 行，下方补 78 行。OpenCV 和板端 RGA 的像素插值仍需实测核对。

新流程从已通过检查的浮点 ONNX 构建 RKNN。检测器导出仅覆盖交通与 COCO 的双输出接口。已有 E2E 权重保留图内 Top-K，不能直接作为此转换器的输入。旧版交通混合权重 `rk_kl_divergence_hybrid_13.rknn` 的选层与校准条件也不能从文件名恢复。比较 PTQ 方案时应固定源图、预处理、校准集、独立评估集和工作点，分别报告主机数值误差、板端标注精度与吞吐。

将候选在独立位置校验 SHA-256 后执行 `yolo_run/build-rk3588/edge_model_probe inspect /path/to/candidate.rknn`。核对类别、颜色和归一化来源、张量、量化参数、模型说明及标注集质量，再在对应配置上用 `--model` 或 `--osnet-model` 试跑。需要登记时向清单对应族追加新 ID、精度、字节数和哈希，保留历史权重。若签名不同，先设计专用后处理和独立回归，避免强行套用现有接口。

**验证边界。** 当前板端没有完整训练集、原始训练检查点和所需训练框架，且转换按项目约定由另一台主机完成。这里没有重新训练、微调或生成 RKNN。已完成主机工具参数和数据校验测试、现有不兼容 ONNX 的拒绝检查、实际图片的预处理与 PNG 校准输入往返检查。主机训练、导出和模拟器数值验收待取得匹配资源后执行。板端查询和单图推理使用仓库原有权重。
