# 实验矩阵逐项汇总

由 `test.tools.summarize_metrics` 生成。按文件、批次、完整参数、输入与程序摘要、环境和计时口径分组。批内序号对应 CSV 的 `index`，与 `batch` 一起定位 `run_id`。表格只展开变化参数和部分固定参数。

| CSV | 矩阵 | 批次 | 运行 | 完成 | 纳入读数 | partial | failed | 其他 | 评分份数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `matrices.csv` | 32 | 32 | 185 | 180 | 180 | 4 | 1 | 0 | 145 |
| `multi-initial.csv` | 2 | 2 | 14 | 13 | 13 | 1 | 0 | 0 | 0 |
| `overload-before.csv` | 1 | 1 | 3 | 1 | 0 | 2 | 0 | 0 | 0 |
| `ptq.csv` | 1 | 1 | 18 | 18 | 18 | 0 | 0 | 0 | 0 |
| `reid-before.csv` | 2 | 2 | 14 | 14 | 14 | 0 | 0 | 0 | 42 |
| 合计 | 33 | 38 | 234 | 226 | 225 | 7 | 1 | 0 | 187 |

矩阵按非空名称去重。计入读数需运行完成、窗口完整、退出码为 0、无测量错误或警告且有运行后核验。达标轮数只看明确的性能判定，未达标的有效观测仍保留。其他状态包括取消和超时。评分份数只计条目。

同组取各轮统计量的中位数，括号为最小至最大。覆盖率按每轮检测帧数除以有效帧数。双路和多路 FPS 为各路合计，双路输出指本地预览。实摄只能观察趋势，单轮与不同计时起点的结果不能推断稳定收益。

资源表按批内序号对应上一表，只列有读数的组。进程 CPU 的 100% 对应一核。单路 MJPEG 的进程 CPU 取全程，双路按资源采样范围统计。NPU 各核取每轮采样均值，RSS 和温度取每轮峰值。SoC 与所有可读温区分列来源。缺项显示 —，不补零。

## 不纳入读数的运行

| CSV | 矩阵 | 序号 | 运行编号 | 原因 |
|---|---|---:|---|---|
| `matrices.csv` | multi-decode | 1 | `20261228-091436-multi-video-aa9555a5c0` | partial |
| `matrices.csv` | multi-output | 1 | `20261228-081050-multi-video-9a93624ada` | partial |
| `matrices.csv` | multi-output | 2 | `20261228-081050-multi-video-c816a228f0` | partial |
| `matrices.csv` | multi-output | 3 | `20261228-081051-multi-video-4a954c3517` | failed |
| `matrices.csv` | multi-output | 4 | `20261228-081051-multi-video-e0b2ebf2b4` | partial |
| `multi-initial.csv` | multi-decode | 1 | `20261228-085250-multi-video-f69dad3cb4` | partial |
| `overload-before.csv` | overload | 1 | `20261228-041018-single-replay-4066f8c052` | 缺少运行后核验 |
| `overload-before.csv` | overload | 2 | `20261228-041018-single-replay-b410304d93` | partial |
| `overload-before.csv` | overload | 3 | `20261228-041018-single-replay-ccd73b3980` | partial |

## matrices.csv

SHA-256 `83658027f89cb4e99ec08a7ed6788738edeea0b27b70003a9bfb187072aedf3a`

<a id="batch-65771583077d4c2cbd854a695d80b890"></a>

### dual-precision · 2026-12-28 07:17:12 UTC

`dual-handoff` · 批次 `65771583077d4c2cbd854a695d80b890` · completed（执行 9/9） · 时钟 `source_timestamp`

`schedule=shared reid=true warmup_seconds=0.0 benchmark_seconds=0 web_fps=0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16` | 59.833 | 77.06 | 99.72% | 0.000 | — |
| 2 | `model=yolo26s_coco_int8 osnet_model=osnet_x0_25_int8` | 60.000 | 68.21 | 100.00% | 0.000 | — |
| 3 | `model=yolo26s_coco_int8 osnet_model=osnet_x0_25_int8_fp16` | 60.000 | 68.54 | 100.00% | 0.000 | — |
| 4 | `model=yolo26s_coco_fp16 osnet_model=osnet_x0_25_fp16` | 17.000 | 237.28 | 28.33% | 0.000 | — |
| 5 | `model=yolo26s_coco_fp16 osnet_model=osnet_x0_25_int8` | 17.000 | 224.90 | 28.33% | 0.000 | — |
| 6 | `model=yolo26s_coco_fp16 osnet_model=osnet_x0_25_int8_fp16` | 17.000 | 227.78 | 28.33% | 0.000 | — |
| 7 | `model=yolo26s_coco_fp16_int8 osnet_model=osnet_x0_25_fp16` | 60.000 | 67.43 | 100.00% | 0.000 | — |
| 8 | `model=yolo26s_coco_fp16_int8 osnet_model=osnet_x0_25_int8` | 60.000 | 59.27 | 100.00% | 0.000 | — |
| 9 | `model=yolo26s_coco_fp16_int8 osnet_model=osnet_x0_25_int8_fp16` | 60.000 | 71.12 | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 全程 | 54.10 | 58.57 / 59.86 / 59.71 | 140.66 | SoC | 48.08 |
| 2 | 全程 | 54.22 | 67.43 / 69.29 / 69.57 | 140.41 | SoC | 47.15 |
| 3 | 全程 | 54.29 | 64.29 / 65.29 / 66.29 | 140.49 | SoC | 47.15 |
| 4 | 全程 | 180.03 | 32.00 / 34.71 / 35.57 | 260.27 | SoC | 46.23 |
| 5 | 全程 | 179.61 | 36.00 / 37.29 / 38.29 | 259.76 | SoC | 46.23 |
| 6 | 全程 | 180.41 | 34.00 / 34.00 / 33.86 | 259.88 | SoC | 47.15 |
| 7 | 全程 | 54.61 | 61.29 / 62.43 / 62.86 | 139.32 | SoC | 47.15 |
| 8 | 全程 | 53.18 | 60.57 / 62.00 / 62.00 | 139.30 | SoC | 47.15 |
| 9 | 全程 | 54.41 | 70.00 / 71.29 / 71.43 | 139.05 | SoC | 47.15 |

<a id="batch-d450ec824be344c2823210bafc000e0b"></a>

### handoff · 2026-12-28 07:20:10 UTC

`dual-handoff` · 批次 `d450ec824be344c2823210bafc000e0b` · completed（执行 4/4） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 warmup_seconds=0.0 benchmark_seconds=0 web_fps=12`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `reid=false schedule=shared` | 60.000 | 57.14 | 100.00% | 0.000 | — |
| 2 | `reid=true schedule=shared` | 60.000 | 60.10 | 100.00% | 0.000 | — |
| 3 | `reid=false schedule=dedicated` | 47.000 | 77.62 | 78.33% | 0.000 | — |
| 4 | `reid=true schedule=dedicated` | 47.000 | 78.26 | 78.33% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 全程 | 52.75 | 59.00 / 60.57 / 60.29 | 136.17 | SoC | 47.15 |
| 2 | 全程 | 54.16 | 59.71 / 61.29 / 61.00 | 140.67 | SoC | 47.15 |
| 3 | 全程 | 41.85 | 68.86 / 69.43 / 0.00 | 106.46 | SoC | 47.15 |
| 4 | 全程 | 43.13 | 68.71 / 69.43 / 0.00 | 111.07 | SoC | 46.23 |

<a id="batch-1fa7cdb5afb64a06a2227715fafaa033"></a>

### dual-osnet · 2026-12-28 06:57:04 UTC

`dual-replay` · 批次 `1fa7cdb5afb64a06a2227715fafaa033` · completed（执行 6/6） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 6 | `osnet_model=osnet_x0_25_fp16` | 60.214（60.214–60.214） | 64.93（64.90–64.96） | 100.00% | 0.000 | — |
| 2, 5 | `osnet_model=osnet_x0_25_int8` | 60.214（60.214–60.214） | 61.08（60.47–61.69） | 100.00% | 0.000 | — |
| 3, 4 | `osnet_model=osnet_x0_25_int8_fp16` | 60.214（60.214–60.214） | 60.76（60.64–60.88） | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 6 | 全程 | 73.38 | 68.51 / 70.45 / 72.20 | 143.82 | SoC | 51.31 |
| 2, 5 | 全程 | 71.40 | 69.49 / 71.33 / 72.80 | 143.32 | SoC | 51.31 |
| 3, 4 | 全程 | 70.73 | 68.46 / 70.26 / 71.63 | 143.35 | SoC | 50.85 |

<a id="batch-6ade827336f3409dbce068ccc53914c4"></a>

### dual-osnet-queue · 2026-12-28 06:51:13 UTC

`dual-replay` · 批次 `6ade827336f3409dbce068ccc53914c4` · completed（执行 8/8） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 8 | `osnet_queue_depth=1` | 60.202（60.189–60.214） | 70.60（70.49–70.71） | 99.98% | 0.000 | — |
| 2, 7 | `osnet_queue_depth=2` | 60.214（60.214–60.214） | 71.28（70.69–71.88） | 100.00% | 0.000 | — |
| 3, 6 | `osnet_queue_depth=4` | 60.214（60.214–60.214） | 70.64（70.35–70.94） | 100.00% | 0.000 | — |
| 4, 5 | `osnet_queue_depth=8` | 60.202（60.189–60.214） | 70.76（70.60–70.93） | 99.98% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 8 | 全程 | 86.73 | 70.78 / 72.68 / 71.18 | 142.48 | SoC | 51.31 |
| 2, 7 | 全程 | 83.65 | 70.44 / 72.21 / 70.39 | 142.74 | SoC | 51.31 |
| 3, 6 | 全程 | 77.20 | 69.99 / 71.88 / 70.24 | 143.03 | SoC | 50.85 |
| 4, 5 | 全程 | 73.67 | 71.00 / 72.70 / 70.65 | 144.01 | SoC | 50.85 |

<a id="batch-575d4774d40f440c8f73025bef0c0e59"></a>

### dual-osnet-rate · 2026-12-28 06:45:22 UTC

`dual-replay` · 批次 `575d4774d40f440c8f73025bef0c0e59` · completed（执行 8/8） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 8 | `osnet_interval_ms=100` | 60.214（60.214–60.214） | 65.75（65.12–66.38） | 100.00% | 0.000 | — |
| 2, 7 | `osnet_interval_ms=50` | 60.214（60.214–60.214） | 70.28（70.26–70.29） | 100.00% | 0.000 | — |
| 3, 6 | `osnet_interval_ms=33` | 60.202（60.189–60.214） | 71.77（69.90–73.63） | 99.98% | 0.000 | — |
| 4, 5 | `osnet_interval_ms=20` | 60.214（60.214–60.214） | 69.98（69.73–70.23） | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 8 | 全程 | 73.44 | 69.26 / 70.80 / 72.95 | 143.83 | SoC | 49.00 |
| 2, 7 | 全程 | 72.25 | 70.48 / 71.99 / 70.30 | 143.81 | SoC | 49.00 |
| 3, 6 | 全程 | 72.58 | 70.94 / 72.61 / 70.61 | 143.92 | SoC | 49.46 |
| 4, 5 | 全程 | 71.77 | 71.48 / 72.80 / 71.12 | 143.80 | SoC | 49.00 |

<a id="batch-2baa67bee48240f087abe1695989ce29"></a>

### dual-ptq · 2026-12-28 08:28:15 UTC

`dual-replay` · 批次 `2baa67bee48240f087abe1695989ce29` · completed（执行 18/18） · 时钟 `source_timestamp`

`osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 6, 8, 11, 13, 18 | `model=yolo26s_coco_fp16` | 16.335（15.302–16.422） | 229.71（219.61–249.14） | 27.13% | 0.000 | — |
| 2, 4, 9, 10, 15, 17 | `model=yolo26s_coco_int8` | 60.214（60.214–60.214） | 65.69（65.22–68.01） | 100.00% | 0.000 | — |
| 3, 5, 7, 12, 14, 16 | `model=yolo26s_coco_fp16_int8` | 60.214（60.164–60.214） | 67.26（66.77–72.14） | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 6, 8, 11, 13, 18 | 全程 | 198.35 | 35.80 / 37.68 / 38.29 | 263.19 | SoC | 49.92 |
| 2, 4, 9, 10, 15, 17 | 全程 | 73.25 | 68.55 / 70.27 / 72.30 | 144.02 | SoC | 49.92 |
| 3, 5, 7, 12, 14, 16 | 全程 | 74.04 | 70.51 / 72.23 / 74.11 | 142.59 | SoC | 49.46 |

<a id="batch-ad6cc1125b324a749442711c5da4f828"></a>

### dual-schedule · 2026-12-28 07:12:15 UTC

`dual-replay` · 批次 `ad6cc1125b324a749442711c5da4f828` · completed（执行 16/16） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 warmup_seconds=2 benchmark_seconds=10 web_fps=0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 8, 9, 16 | `reid=false schedule=shared` | 60.200（60.000–60.200） | 70.09（66.21–76.34） | 100.00% | 0.000 | 4/4 |
| 2, 7, 10, 15 | `reid=true schedule=shared` | 60.200（60.100–60.200） | 67.62（65.65–78.08） | 100.00% | 0.000 | 4/4 |
| 3, 6, 11, 14 | `reid=false schedule=dedicated` | 45.700（45.500–46.200） | 83.00（82.30–85.92） | 75.91% | 0.000 | 0/4 |
| 4, 5, 12, 13 | `reid=true schedule=dedicated` | 45.850（45.300–46.300） | 82.89（79.21–88.88） | 76.16% | 0.000 | 0/4 |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 8, 9, 16 | 计量窗 | 60.18 | 69.25 / 71.15 / 71.00 | 135.80 | SoC | 45.31 |
| 2, 7, 10, 15 | 计量窗 | 60.88 | 69.35 / 70.90 / 71.45 | 140.85 | SoC | 45.31 |
| 3, 6, 11, 14 | 计量窗 | 47.95 | 78.55 / 79.20 / 0.00 | 106.21 | SoC | 45.31 |
| 4, 5, 12, 13 | 计量窗 | 48.64 | 78.30 / 79.45 / 0.20 | 111.10 | SoC | 45.31 |

<a id="batch-3126dbaadccc4a01813ff814af0e4084"></a>

### dual-soak · 2026-12-28 08:11:41 UTC

`dual-replay` · 批次 `3126dbaadccc4a01813ff814af0e4084` · completed（执行 1/1） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=10 benchmark_seconds=600 web_fps=0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `固定配置` | 59.892 | 73.94 | 99.82% | 0.000 | 1/1 |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 76.72 | 69.43 / 71.21 / 72.78 | 143.15 | SoC | 49.92 |

<a id="batch-ff3d81989cf54b9a9b17bd5ba0198318"></a>

### dual-sync · 2026-12-28 07:19:19 UTC

`dual-replay` · 批次 `ff3d81989cf54b9a9b17bd5ba0198318` · completed（执行 4/4） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `sync_tolerance_ms=5` | 60.400 | 67.28 | 100.00% | 0.000 | 1/1 |
| 2 | `sync_tolerance_ms=10` | 60.400 | 69.00 | 100.00% | 0.000 | 1/1 |
| 3 | `sync_tolerance_ms=20` | 60.400 | 68.48 | 100.00% | 0.000 | 1/1 |
| 4 | `sync_tolerance_ms=40` | 60.300 | 70.37 | 99.83% | 0.000 | 1/1 |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 58.79 | 67.90 / 69.30 / 70.50 | 140.89 | SoC | 47.15 |
| 2 | 计量窗 | 58.57 | 63.60 / 65.40 / 65.80 | 140.60 | SoC | 47.15 |
| 3 | 计量窗 | 69.23 | 62.50 / 64.00 / 64.40 | 141.04 | SoC | 47.15 |
| 4 | 计量窗 | 59.91 | 63.50 / 66.00 / 67.00 | 140.96 | SoC | 47.15 |

<a id="batch-c20911c200694d7c94495c214d491bd2"></a>

### dual-web · 2026-12-28 07:16:13 UTC

`dual-replay` · 批次 `c20911c200694d7c94495c214d491bd2` · completed（执行 4/4） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=2 benchmark_seconds=10`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `web_fps=0` | 60.100 | 66.35 | 99.83% | 0.000 | 1/1 |
| 2 | `web_fps=8` | 60.200 | 58.22 | 100.00% | 0.000 | 1/1 |
| 3 | `web_fps=15` | 60.200 | 59.33 | 100.00% | 0.000 | 1/1 |
| 4 | `web_fps=30` | 60.200 | 58.02 | 100.00% | 0.000 | 1/1 |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 59.43 | 69.40 / 71.30 / 71.50 | 141.03 | SoC | 46.23 |
| 2 | 计量窗 | 58.68 | 69.10 / 71.10 / 71.40 | 141.66 | SoC | 47.15 |
| 3 | 计量窗 | 61.04 | 69.40 / 71.30 / 71.50 | 141.46 | SoC | 47.15 |
| 4 | 计量窗 | 64.62 | 69.20 / 71.00 / 71.50 | 141.78 | SoC | 47.15 |

<a id="batch-3557be04f34d4da0a0e70731de78202b"></a>

### multi-avc · 2026-12-28 09:15:14 UTC

`multi-video` · 批次 `3557be04f34d4da0a0e70731de78202b` · completed（执行 4/4） · 时钟 `scheduled_media`

`model=yolo26s_800x608_int8 duration_seconds=10.0 decoder=mpp decode_threads=1`

批内还存在差异，见 `detect_rate_policy`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `detect_fps=0 record=false` | 59.385 | 84.40 | 49.34% | 120.363 | — |
| 2 | `detect_fps=8 record=false` | 31.974 | 97.86 | 26.49% | 120.700 | — |
| 3 | `detect_fps=0 record=true` | 58.164 | 84.85 | 48.34% | 120.311 | — |
| 4 | `detect_fps=8 record=true` | 31.876 | 103.95 | 26.49% | 120.333 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 全程 | 44.23 | 77.09 / 77.55 / 77.36 | 158.46 | SoC | 47.15 |
| 2 | 全程 | 30.14 | 50.20 / 33.90 / 32.70 | 157.20 | SoC | 46.23 |
| 3 | 全程 | 324.45 | 76.27 / 76.45 / 76.45 | 161.96 | SoC | 49.00 |
| 4 | 全程 | 303.38 | 47.55 / 35.82 / 35.64 | 160.91 | SoC | 49.00 |

<a id="batch-a05083a9826e4aa9af6cd0a98d68d7e6"></a>

### multi-decode · 2026-12-28 09:14:36 UTC

`multi-video` · 批次 `a05083a9826e4aa9af6cd0a98d68d7e6` · partial（执行 3/3） · 时钟 `scheduled_media`

`model=yolo26s_800x608_int8 duration_seconds=10 record=false detect_fps=0`

批次未完整通过。仅列各次观测，不合并重复。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `decode_threads=1 decoder=opencv` | — | — | — | — | partial |
| 2 | `decode_threads=2 decoder=opencv` | 52.867 | 117.59 | 43.96% | 120.270 | — |
| 3 | `decode_threads=1 decoder=mpp` | 59.441 | 83.85 | 49.42% | 120.277 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 2 | 全程 | 565.76 | 74.36 / 74.45 / 74.82 | 263.77 | SoC | 49.92 |
| 3 | 全程 | 47.60 | 74.36 / 74.73 / 74.36 | 158.62 | SoC | 48.08 |

<a id="batch-84fbdc1fa8174b98992fcde14069d28c"></a>

### multi-output · 2026-12-28 08:10:51 UTC

`multi-video` · 批次 `84fbdc1fa8174b98992fcde14069d28c` · partial（执行 4/4） · 时钟 `scheduled_media`

`model=yolo26s_800x608_int8 duration_seconds=10.0`

批内还存在差异，见 `detect_rate_policy`。

批次未完整通过。仅列各次观测，不合并重复。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `detect_fps=0 record=false` | — | — | — | — | partial |
| 2 | `detect_fps=8 record=false` | — | — | — | — | partial |
| 3 | `detect_fps=0 record=true` | — | — | — | — | failed |
| 4 | `detect_fps=8 record=true` | — | — | — | — | partial |

<a id="batch-d192be3915354cc78f64cf937bfe6e2b"></a>

### dma-camera · 2026-12-28 07:07:27 UTC

`single-camera` · 批次 `d192be3915354cc78f64cf937bfe6e2b` · completed（执行 8/8） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2 warmup_seconds=3 benchmark_seconds=20 web_fps=0 stabilize=false detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 4, 5, 8 | `cpu_copy=false` | 30.025（30.000–30.050） | 57.87（57.34–58.98） | 100.00% | 30.025 | — |
| 2, 3, 6, 7 | `cpu_copy=true` | 30.000（30.000–30.050） | 68.06（67.65–68.68） | 100.00% | 30.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 4, 5, 8 | 计量窗 | 31.89 | 49.02 / 50.20 / 0.00 | 125.49 | SoC | 45.31 |
| 2, 3, 6, 7 | 计量窗 | 43.74 | 49.44 / 50.80 / 0.00 | 131.62 | SoC | 46.23 |

<a id="batch-c085ff72ebfb451793baa4927f433f76"></a>

### single-soak · 2026-12-28 08:41:26 UTC

`single-camera` · 批次 `c085ff72ebfb451793baa4927f433f76` · completed（执行 1/1） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2 warmup_seconds=10 benchmark_seconds=600 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `固定配置` | 30.005 | 67.52 | 100.00% | 30.005 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 136.42 | 49.07 / 50.98 / 0.00 | 125.12 | SoC | 50.85 |

<a id="batch-3faec0e970f84e23ada79bec14efe5b3"></a>

### buffers · 2026-12-28 07:29:41 UTC

`single-replay` · 批次 `3faec0e970f84e23ada79bec14efe5b3` · completed（执行 8/8） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `cpu_copy=false surface_count=3` | 30.200 | 72.46 | 100.00% | 30.200 | — |
| 2 | `cpu_copy=true surface_count=3` | 30.200 | 69.38 | 100.00% | 30.200 | — |
| 3 | `cpu_copy=false surface_count=6` | 30.200 | 62.92 | 100.00% | 30.200 | — |
| 4 | `cpu_copy=true surface_count=6` | 30.200 | 70.38 | 100.00% | 30.200 | — |
| 5 | `cpu_copy=false surface_count=8` | 30.200 | 63.40 | 100.00% | 30.200 | — |
| 6 | `cpu_copy=true surface_count=8` | 30.200 | 70.47 | 100.00% | 30.200 | — |
| 7 | `cpu_copy=false surface_count=12` | 30.200 | 66.48 | 100.00% | 30.200 | — |
| 8 | `cpu_copy=true surface_count=12` | 30.200 | 75.00 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 116.25 | 35.55 / 24.68 / 29.38 | 155.16 | SoC | 46.23 |
| 2 | 计量窗 | 124.06 | 30.40 / 27.85 / 32.25 | 163.17 | SoC | 46.23 |
| 3 | 计量窗 | 109.93 | 18.40 / 37.83 / 34.98 | 155.12 | SoC | 46.23 |
| 4 | 计量窗 | 133.65 | 29.77 / 29.15 / 29.60 | 162.97 | SoC | 47.15 |
| 5 | 计量窗 | 113.93 | 31.10 / 28.60 / 29.10 | 154.82 | SoC | 46.23 |
| 6 | 计量窗 | 131.70 | 32.00 / 27.70 / 29.50 | 163.25 | SoC | 46.23 |
| 7 | 计量窗 | 115.53 | 34.30 / 26.80 / 28.20 | 155.03 | SoC | 46.23 |
| 8 | 计量窗 | 141.09 | 29.02 / 35.55 / 24.23 | 163.07 | SoC | 46.23 |

<a id="batch-d8a98503f2e141879426a4e36f58e0e5"></a>

### cores · 2026-12-28 07:20:39 UTC

`single-replay` · 批次 `d8a98503f2e141879426a4e36f58e0e5` · completed（执行 12/12） · 时钟 `arrival`

`model=yolo26s_coco_int8 warmup_seconds=2 benchmark_seconds=10 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `core_masks=default replay_paced=true` | 24.300 | 93.64 | 80.73% | 30.100 | — |
| 2 | `core_masks=default replay_paced=false` | 24.100 | 139.78 | 47.63% | 50.600 | — |
| 3 | `core_masks=1 replay_paced=true` | 24.300 | 102.28 | 80.73% | 30.100 | — |
| 4 | `core_masks=1 replay_paced=false` | 24.300 | 128.99 | 43.47% | 55.900 | — |
| 5 | `core_masks=3 replay_paced=true` | 22.600 | 97.33 | 75.08% | 30.100 | — |
| 6 | `core_masks=3 replay_paced=false` | 22.900 | 164.22 | 48.41% | 47.300 | — |
| 7 | `core_masks=7 replay_paced=true` | 22.500 | 97.63 | 74.75% | 30.100 | — |
| 8 | `core_masks=7 replay_paced=false` | 23.300 | 129.72 | 41.83% | 55.700 | — |
| 9 | `core_masks=1,2 replay_paced=true` | 30.100 | 63.18 | 100.00% | 30.100 | — |
| 10 | `core_masks=1,2 replay_paced=false` | 46.100 | 126.83 | 83.21% | 55.400 | — |
| 11 | `core_masks=1,2,4 replay_paced=true` | 30.100 | 62.26 | 100.00% | 30.100 | — |
| 12 | `core_masks=1,2,4 replay_paced=false` | 55.000 | 111.13 | 99.64% | 55.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 107.95 | 80.00 / 0.00 / 0.00 | 93.16 | SoC | 46.23 |
| 2 | 计量窗 | 199.43 | 79.10 / 0.00 / 0.00 | 93.23 | SoC | 47.15 |
| 3 | 计量窗 | 131.57 | 79.20 / 0.00 / 0.00 | 92.91 | SoC | 47.15 |
| 4 | 计量窗 | 194.72 | 79.80 / 0.00 / 0.00 | 93.37 | SoC | 47.15 |
| 5 | 计量窗 | 109.06 | 75.70 / 8.70 / 0.00 | 92.98 | SoC | 46.23 |
| 6 | 计量窗 | 192.44 | 74.35 / 7.83 / 0.00 | 93.03 | SoC | 47.15 |
| 7 | 计量窗 | 110.07 | 72.38 / 6.50 / 6.70 | 92.96 | SoC | 46.23 |
| 8 | 计量窗 | 199.75 | 75.17 / 6.58 / 6.90 | 93.23 | SoC | 46.23 |
| 9 | 计量窗 | 113.01 | 49.30 / 50.38 / 0.00 | 125.52 | SoC | 46.23 |
| 10 | 计量窗 | 216.61 | 78.33 / 80.33 / 0.00 | 125.61 | SoC | 47.15 |
| 11 | 计量窗 | 107.25 | 38.00 / 24.30 / 37.50 | 154.84 | SoC | 46.23 |
| 12 | 计量窗 | 227.25 | 62.48 / 67.75 / 66.67 | 155.47 | SoC | 48.08 |

<a id="batch-4d96ba2db5a2494cbcfbeab11098bb96"></a>

### dense-coco · 2026-12-28 08:25:07 UTC

`single-replay` · 批次 `4d96ba2db5a2494cbcfbeab11098bb96` · completed（执行 3/3） · 时钟 `arrival`

`core_masks=1,2,4 replay_paced=false warmup_seconds=0 benchmark_seconds=0 web_fps=0 stabilize=false detect_fps=0.0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `model=yolo26s_coco_fp16` | 16.393 | 507.77 | 100.00% | 16.393 | — |
| 2 | `model=yolo26s_coco_int8` | 64.416 | 150.16 | 100.00% | 64.416 | — |
| 3 | `model=yolo26s_coco_fp16_int8` | 63.224 | 142.28 | 100.00% | 63.224 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 全程 | 184.04 | 38.41 / 40.27 / 40.05 | 268.23 | 所有可读温区 | 46.23 |
| 2 | 全程 | 81.90 | 73.22 / 74.41 / 74.68 | 149.24 | 所有可读温区 | 47.15 |
| 3 | 全程 | 81.27 | 73.34 / 74.54 / 74.68 | 147.30 | 所有可读温区 | 47.15 |

<a id="batch-5b72f1ba8a3441b0af9a61b6abddd540"></a>

### dma-replay · 2026-12-28 07:03:51 UTC

`single-replay` · 批次 `5b72f1ba8a3441b0af9a61b6abddd540` · completed（执行 8/8） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2 replay_paced=true warmup_seconds=3 benchmark_seconds=20 web_fps=0 stabilize=false detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 4, 5, 8 | `cpu_copy=false` | 30.100（30.100–30.100） | 58.21（57.89–58.44） | 100.00% | 30.100 | — |
| 2, 3, 6, 7 | `cpu_copy=true` | 30.100（30.100–30.100） | 68.05（54.93–68.83） | 100.00% | 30.100 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 4, 5, 8 | 计量窗 | 38.94 | 49.48 / 50.56 / 0.00 | 126.22 | SoC | 46.69 |
| 2, 3, 6, 7 | 计量窗 | 53.10 | 49.69 / 50.80 / 0.00 | 132.39 | SoC | 47.61 |

<a id="batch-888af17389db47b5a47bbaf918acd4fc"></a>

### e2e · 2026-12-28 07:25:02 UTC

`single-replay` · 批次 `888af17389db47b5a47bbaf918acd4fc` · completed（执行 6/6） · 时钟 `arrival`

`core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `model=yolo26s_coco_int8` | 30.200 | 64.67 | 100.00% | 30.200 | — |
| 2 | `model=yolo26s_coco_e2e_int8` | 22.800 | 184.09 | 75.50% | 30.200 | — |
| 3 | `model=yolo26s_coco_fp16` | 16.700 | 234.63 | 55.30% | 30.200 | — |
| 4 | `model=yolo26s_coco_e2e_fp16` | 12.400 | 296.70 | 41.06% | 30.200 | — |
| 5 | `model=yolo26s_coco_fp16_int8` | 30.200 | 64.52 | 100.00% | 30.200 | — |
| 6 | `model=yolo26s_coco_e2e_fp16_int8` | 25.200 | 167.96 | 83.44% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 109.47 | 27.62 / 34.00 / 28.95 | 154.93 | SoC | 47.15 |
| 2 | 计量窗 | 302.62 | 22.57 / 23.07 / 22.88 | 166.59 | SoC | 48.08 |
| 3 | 计量窗 | 269.28 | 32.10 / 34.90 / 35.00 | 274.43 | SoC | 48.08 |
| 4 | 计量窗 | 294.88 | 24.05 / 26.05 / 25.65 | 285.18 | SoC | 48.08 |
| 5 | 计量窗 | 115.15 | 32.15 / 27.30 / 32.80 | 153.74 | SoC | 47.15 |
| 6 | 计量窗 | 292.05 | 24.98 / 25.75 / 25.85 | 169.04 | SoC | 47.15 |

<a id="batch-7d23494064e34a3c94dcb72c178208fe"></a>

### output · 2026-12-28 07:32:19 UTC

`single-replay` · 批次 `7d23494064e34a3c94dcb72c178208fe` · completed（执行 8/8） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 detect_fps=0.0`

批内还存在差异，见 `resource_scope、thermal_sensor`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `stabilize=false stream=false trace=false` | 30.200 | 50.07 | 100.00% | 30.200 | — |
| 2 | `stabilize=false stream=false trace=true` | 30.200 | 58.31 | 100.00% | 30.200 | — |
| 3 | `stabilize=true stream=false trace=false` | 30.200 | 73.03 | 100.00% | 30.200 | — |
| 4 | `stabilize=true stream=false trace=true` | 30.200 | 66.67 | 100.00% | 30.200 | — |
| 5 | `stabilize=false stream=true trace=false` | 30.200 | 58.32 | 100.00% | 30.200 | — |
| 6 | `stabilize=false stream=true trace=true` | 30.200 | 57.65 | 100.00% | 30.200 | — |
| 7 | `stabilize=true stream=true trace=false` | 30.200 | 88.24 | 100.00% | 30.200 | — |
| 8 | `stabilize=true stream=true trace=true` | 30.200 | 72.27 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 全程 | 39.57 | 33.00 / 36.91 / 19.91 | 147.78 | 所有可读温区 | 45.31 |
| 2 | 计量窗 | 41.64 | 26.95 / 29.50 / 33.05 | 151.73 | SoC | 45.31 |
| 3 | 全程 | 126.54 | 22.82 / 29.91 / 31.91 | 151.19 | 所有可读温区 | 45.31 |
| 4 | 计量窗 | 113.27 | 35.20 / 32.33 / 21.38 | 155.03 | SoC | 45.31 |
| 5 | 全程 | 39.46 | 36.36 / 28.00 / 23.91 | 149.35 | 所有可读温区 | 45.31 |
| 6 | 计量窗 | 42.08 | 29.23 / 24.05 / 36.83 | 153.59 | SoC | 45.31 |
| 7 | 全程 | 159.26 | 29.73 / 23.82 / 27.91 | 152.76 | 所有可读温区 | 45.31 |
| 8 | 计量窗 | 131.81 | 30.35 / 29.50 / 28.05 | 156.59 | SoC | 45.31 |

<a id="batch-1bbb9b679b71441588c359fab41d2af1"></a>

### overload · 2026-12-28 07:29:01 UTC

`single-replay` · 批次 `1bbb9b679b71441588c359fab41d2af1` · completed（执行 3/3） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1 replay_paced=false warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `infer_depth=1 queue_policy=latest` | 24.500 | 127.42 | 42.46% | 57.700 | — |
| 2 | `infer_depth=4 queue_policy=fifo` | 24.900 | 274.47 | 100.00% | 24.900 | — |
| 3 | `infer_depth=4 queue_policy=oldest` | 24.100 | 304.06 | 100.00% | 24.100 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 194.98 | 71.97 / 0.00 / 0.00 | 92.92 | SoC | 46.23 |
| 2 | 计量窗 | 92.90 | 71.60 / 0.00 / 0.00 | 93.10 | SoC | 46.23 |
| 3 | 计量窗 | 92.14 | 68.80 / 0.00 / 0.00 | 93.14 | SoC | 46.23 |

<a id="batch-3bf19fa022da4843a4e255f9e090c148"></a>

### packet · 2026-12-28 07:26:21 UTC

`single-replay` · 批次 `3bf19fa022da4843a4e255f9e090c148` · completed（执行 6/6） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `a76=false packet_policy=latest` | 30.200 | 64.06 | 100.00% | 30.200 | — |
| 2 | `a76=true packet_policy=latest` | 30.200 | 64.35 | 100.00% | 30.200 | — |
| 3 | `a76=false packet_policy=fifo` | 30.200 | 63.53 | 100.00% | 30.200 | — |
| 4 | `a76=true packet_policy=fifo` | 30.200 | 64.20 | 100.00% | 30.200 | — |
| 5 | `a76=false packet_policy=spsc` | 30.200 | 77.31 | 100.00% | 30.200 | — |
| 6 | `a76=true packet_policy=spsc` | 30.200 | 74.01 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 114.29 | 26.27 / 31.50 / 30.52 | 154.77 | SoC | 47.15 |
| 2 | 计量窗 | 116.11 | 29.90 / 29.55 / 29.25 | 155.20 | SoC | 47.15 |
| 3 | 计量窗 | 113.92 | 27.68 / 30.18 / 31.18 | 155.02 | SoC | 47.15 |
| 4 | 计量窗 | 115.91 | 29.98 / 29.55 / 29.68 | 155.33 | SoC | 46.23 |
| 5 | 计量窗 | 137.73 | 25.20 / 33.10 / 31.80 | 154.97 | SoC | 46.23 |
| 6 | 计量窗 | 142.62 | 30.15 / 29.45 / 30.32 | 155.41 | SoC | 47.15 |

<a id="batch-8b7fc756652243beb3a4169d54bc94f1"></a>

### precision · 2026-12-28 07:23:42 UTC

`single-replay` · 批次 `8b7fc756652243beb3a4169d54bc94f1` · completed（执行 6/6） · 时钟 `arrival`

`core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `model=yolo26s_coco_int8` | 30.200 | 63.95 | 100.00% | 30.200 | — |
| 2 | `model=yolo26s_coco_fp16` | 16.600 | 234.44 | 54.97% | 30.200 | — |
| 3 | `model=yolo26s_coco_fp16_int8` | 30.200 | 68.34 | 100.00% | 30.200 | — |
| 4 | `model=yolo26s_800x608_int8` | 30.200 | 68.23 | 100.00% | 30.200 | — |
| 5 | `model=yolo26s_800x608_fp16` | 14.700 | 258.46 | 48.68% | 30.200 | — |
| 6 | `model=rk_kl_divergence_hybrid_13` | 30.200 | 72.02 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 110.49 | 29.82 / 30.95 / 30.02 | 154.84 | SoC | 47.15 |
| 2 | 计量窗 | 269.05 | 32.90 / 35.10 / 34.45 | 274.07 | SoC | 48.08 |
| 3 | 计量窗 | 119.52 | 26.55 / 31.20 / 34.27 | 153.37 | SoC | 47.15 |
| 4 | 计量窗 | 122.68 | 39.50 / 36.25 / 35.05 | 145.43 | SoC | 46.23 |
| 5 | 计量窗 | 255.31 | 34.80 / 37.50 / 37.50 | 268.92 | SoC | 47.15 |
| 6 | 计量窗 | 98.18 | 39.02 / 44.40 / 44.62 | 162.93 | SoC | 48.08 |

<a id="batch-66fa4f34c93d4df58ed449fc27bdb9cc"></a>

### preview · 2026-12-28 07:34:08 UTC

`single-replay` · 批次 `66fa4f34c93d4df58ed449fc27bdb9cc` · completed（执行 2/2） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

批内还存在差异，见 `environment`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `preview=false` | 30.200 | 69.75 | 100.00% | 30.200 | — |
| 2 | `preview=true` | 30.200 | 70.52 | 100.00% | 29.900 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 111.37 | 24.62 / 31.88 / 33.17 | 155.00 | SoC | 45.31 |
| 2 | 计量窗 | 158.57 | 28.40 / 29.30 / 31.32 | 167.02 | SoC | 45.31 |

<a id="batch-fe5c6ed7ae0c41dcb4a4a3a3d435d9b2"></a>

### queues · 2026-12-28 07:27:41 UTC

`single-replay` · 批次 `fe5c6ed7ae0c41dcb4a4a3a3d435d9b2` · completed（执行 6/6） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `infer_depth=1 queue_policy=latest` | 30.200 | 67.33 | 100.00% | 30.200 | — |
| 2 | `infer_depth=4 queue_policy=oldest` | 30.200 | 64.05 | 100.00% | 30.200 | — |
| 3 | `infer_depth=1 queue_policy=fifo` | 30.200 | 70.68 | 100.00% | 30.200 | — |
| 4 | `infer_depth=4 queue_policy=fifo` | 30.200 | 67.09 | 100.00% | 30.200 | — |
| 5 | `infer_depth=8 queue_policy=fifo` | 30.200 | 63.83 | 100.00% | 30.200 | — |
| 6 | `infer_depth=16 queue_policy=fifo` | 30.200 | 63.01 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 117.74 | 32.65 / 26.10 / 30.95 | 154.96 | SoC | 47.15 |
| 2 | 计量窗 | 115.07 | 30.25 / 31.05 / 29.20 | 154.89 | SoC | 46.23 |
| 3 | 计量窗 | 128.54 | 26.07 / 28.80 / 33.55 | 155.16 | SoC | 47.15 |
| 4 | 计量窗 | 110.95 | 34.10 / 30.20 / 25.70 | 155.06 | SoC | 46.23 |
| 5 | 计量窗 | 114.84 | 24.50 / 32.10 / 34.20 | 155.08 | SoC | 46.23 |
| 6 | 计量窗 | 108.41 | 35.50 / 25.12 / 29.52 | 155.02 | SoC | 46.23 |

<a id="batch-6dcc177ee6cb45e48450299fbf5981bf"></a>

### single-web · 2026-12-28 07:18:18 UTC

`single-replay` · 批次 `6dcc177ee6cb45e48450299fbf5981bf` · completed（执行 4/4） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=2 benchmark_seconds=10 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `web_fps=0` | 30.100 | 66.69 | 100.00% | 30.100 | — |
| 2 | `web_fps=8` | 30.100 | 62.64 | 100.00% | 30.100 | — |
| 3 | `web_fps=15` | 30.100 | 64.45 | 100.00% | 30.100 | — |
| 4 | `web_fps=30` | 30.100 | 62.50 | 100.00% | 30.100 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 112.76 | 29.90 / 38.55 / 31.80 | 154.90 | SoC | 47.15 |
| 2 | 计量窗 | 109.27 | 31.65 / 36.23 / 32.05 | 155.47 | SoC | 47.15 |
| 3 | 计量窗 | 112.77 | 38.40 / 32.38 / 29.25 | 155.41 | SoC | 47.15 |
| 4 | 计量窗 | 114.84 | 30.32 / 36.55 / 33.35 | 155.46 | SoC | 47.15 |

<a id="batch-d7508101632d4aeda612cc27a2109949"></a>

### threads · 2026-12-28 07:31:27 UTC

`single-replay` · 批次 `d7508101632d4aeda612cc27a2109949` · completed（执行 4/4） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1,2,4 replay_paced=true warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `ordered_results=false worker_affinity=false` | 30.200 | 70.16 | 100.00% | 30.200 | — |
| 2 | `ordered_results=true worker_affinity=false` | 30.200 | 63.07 | 100.00% | 30.200 | — |
| 3 | `ordered_results=false worker_affinity=true` | 30.200 | 63.97 | 100.00% | 30.200 | — |
| 4 | `ordered_results=true worker_affinity=true` | 30.200 | 64.30 | 100.00% | 30.200 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | 计量窗 | 118.61 | 27.38 / 29.40 / 31.07 | 155.06 | SoC | 46.23 |
| 2 | 计量窗 | 108.70 | 26.45 / 36.45 / 27.80 | 154.99 | SoC | 46.23 |
| 3 | 计量窗 | 109.39 | 35.45 / 26.70 / 28.20 | 155.22 | SoC | 46.23 |
| 4 | 计量窗 | 115.73 | 31.85 / 32.70 / 23.68 | 155.12 | SoC | 46.23 |

<a id="batch-8496470690c04e708f44871ea8480bc1"></a>

### dense-tracking · 2026-12-28 08:03:55 UTC

`video` · 批次 `8496470690c04e708f44871ea8480bc1` · completed（执行 3/3） · 时钟 `file_wall`

`video_tracking=true video_flow=false detect_fps=0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `model=yolo26s_800x608_fp16` | 4.703 | 217.80 | 100.00% | 4.703 | — |
| 2 | `model=yolo26s_800x608_int8` | 16.803 | 47.20 | 100.00% | 16.803 | — |
| 3 | `model=rk_kl_divergence_hybrid_13` | 15.035 | 54.30 | 100.00% | 15.035 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | — | 72.81 | — / — / — | 172.04 | — | — |
| 2 | — | 68.75 | — / — / — | 134.18 | — | — |
| 3 | — | 62.10 | — / — / — | 139.25 | — | — |

<a id="batch-eb55610a2a2a478191b34bc3637e2eab"></a>

### detection-vs-tracking · 2026-12-28 07:34:35 UTC

`video` · 批次 `eb55610a2a2a478191b34bc3637e2eab` · completed（执行 2/2） · 时钟 `file_wall`

`model=yolo26s_800x608_fp16 video_flow=true detect_fps=0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `video_tracking=false` | 4.901 | 217.10 | 100.00% | 4.901 | — |
| 2 | `video_tracking=true` | 3.383 | 217.60 | 100.00% | 3.383 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | — | 70.90 | — / — / — | 171.80 | — | — |
| 2 | — | 97.25 | — / — / — | 207.80 | — | — |

<a id="batch-232787108b7b49ae899ebf956e4361ef"></a>

### preprocessing · 2026-12-28 07:44:45 UTC

`video` · 批次 `232787108b7b49ae899ebf956e4361ef` · completed（执行 2/2） · 时钟 `file_wall`

`model=yolo26s_800x608_fp16 video_tracking=false video_flow=true detect_fps=0`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `use_letterbox=true` | 4.994 | 217.00 | 100.00% | 4.994 | — |
| 2 | `use_letterbox=false` | 5.037 | 186.30 | 100.00% | 5.037 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | — | 69.85 | — / — / — | 171.68 | — | — |
| 2 | — | 71.14 | — / — / — | 171.92 | — | — |

<a id="batch-73849a8c0e6c45399b05f9f0dfd33834"></a>

### tracking · 2026-12-28 07:52:51 UTC

`video` · 批次 `73849a8c0e6c45399b05f9f0dfd33834` · completed（执行 4/4） · 时钟 `file_wall`

`model=yolo26s_800x608_fp16 video_tracking=true video_flow=true`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `detect_fps=0 lk_scale=1.0 stride_mode=dynamic video_model_async=false` | 3.458 | 217.80 | 100.00% | 3.458 | — |
| 2 | `detect_fps=4 lk_scale=1.0 stride_mode=fixed video_model_async=false` | 1.023 | 217.70 | 12.56% | 8.141 | — |
| 3 | `detect_fps=4 lk_scale=1.0 stride_mode=dynamic video_model_async=true` | 1.780 | 220.30 | 14.05% | 12.666 | — |
| 4 | `detect_fps=4 lk_scale=0.5 stride_mode=dynamic video_model_async=true` | 3.100 | 192.80 | 15.87% | 19.539 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1 | — | 96.79 | — / — / — | 207.95 | — | — |
| 2 | — | 149.95 | — / — / — | 207.51 | — | — |
| 3 | — | 197.51 | — / — / — | 210.98 | — | — |
| 4 | — | 226.76 | — / — / — | 184.38 | — | — |

## multi-initial.csv

SHA-256 `55e1840c8c211c96e27a1990c86afa4d2d4d2bbe4458091d956b353d00dd18ad`

<a id="batch-eba79c523dd544d799c325bb703724eb"></a>

### multi-avc · 2026-12-28 08:54:06 UTC

`multi-video` · 批次 `eba79c523dd544d799c325bb703724eb` · completed（执行 8/8） · 时钟 `scheduled_media`

`model=yolo26s_800x608_int8 duration_seconds=10.0 decoder=mpp decode_threads=1`

批内还存在差异，见 `detect_rate_policy`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 8 | `detect_fps=0 record=false` | 59.710（59.635–59.786） | 83.65（83.47–83.84） | 49.67% | 120.217 | — |
| 2, 7 | `detect_fps=8 record=false` | 31.978（31.973–31.983） | 98.87（97.70–100.04） | 26.49% | 120.716 | — |
| 3, 6 | `detect_fps=0 record=true` | 58.733（58.653–58.812） | 84.31（83.63–84.99） | 48.84% | 120.253 | — |
| 4, 5 | `detect_fps=8 record=true` | 31.894（31.870–31.917） | 99.79（98.51–101.06） | 26.49% | 120.398 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 8 | 全程 | 42.30 | 78.36 / 78.27 / 78.09 | 158.74 | SoC | 49.92 |
| 2, 7 | 全程 | 30.70 | 50.85 / 36.10 / 34.25 | 157.17 | SoC | 48.54 |
| 3, 6 | 全程 | 324.77 | 79.23 / 79.55 / 79.23 | 162.53 | SoC | 50.85 |
| 4, 5 | 全程 | 307.06 | 50.45 / 38.15 / 35.90 | 161.56 | SoC | 49.92 |

<a id="batch-3ceac5f63ef74cb187fc33f56915642e"></a>

### multi-decode · 2026-12-28 08:52:50 UTC

`multi-video` · 批次 `3ceac5f63ef74cb187fc33f56915642e` · partial（执行 6/6） · 时钟 `scheduled_media`

`model=yolo26s_800x608_int8 duration_seconds=10 record=false detect_fps=0`

批次未完整通过。仅列各次观测，不合并重复。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `decode_threads=1 decoder=opencv` | — | — | — | — | partial |
| 2 | `decode_threads=2 decoder=opencv` | 51.830 | 117.95 | 43.13% | 120.174 | — |
| 3 | `decode_threads=1 decoder=mpp` | 59.670 | 83.04 | 49.59% | 120.336 | — |
| 4 | `decode_threads=1 decoder=mpp` | 59.659 | 83.99 | 49.59% | 120.313 | — |
| 5 | `decode_threads=2 decoder=opencv` | 51.963 | 107.37 | 43.21% | 120.252 | — |
| 6 | `decode_threads=1 decoder=opencv` | 52.834 | 167.34 | 44.02% | 120.421 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 2 | 全程 | 567.77 | 69.82 / 69.91 / 69.91 | 263.92 | SoC | 50.85 |
| 3 | 全程 | 44.84 | 76.82 / 77.27 / 76.36 | 158.97 | SoC | 48.08 |
| 4 | 全程 | 42.35 | 75.27 / 75.36 / 75.09 | 158.84 | SoC | 49.00 |
| 5 | 全程 | 527.11 | 74.55 / 74.55 / 74.27 | 266.47 | SoC | 51.77 |
| 6 | 全程 | 441.22 | 72.64 / 70.73 / 71.73 | 244.73 | SoC | 50.85 |

## overload-before.csv

SHA-256 `06835cff4744ff0a3aaf4c8c2fae33d40a45cc07bf3decceae706b469f72265f`

<a id="batch-51d3156b4e494f4ebbe4c6f4255aea84"></a>

### overload · 2026-12-28 04:10:18 UTC

`single-replay` · 批次 `51d3156b4e494f4ebbe4c6f4255aea84` · partial（执行 3/3） · 时钟 `arrival`

`model=yolo26s_coco_int8 core_masks=1 replay_paced=false warmup_seconds=0.0 benchmark_seconds=10.0 web_fps=0 stabilize=true detect_fps=0.0`

批次未完整通过。仅列各次观测，不合并重复。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 输出 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `infer_depth=1 queue_policy=latest` | — | — | — | — | 缺少运行后核验 |
| 2 | `infer_depth=4 queue_policy=fifo` | — | — | — | — | partial |
| 3 | `infer_depth=4 queue_policy=oldest` | — | — | — | — | partial |

## ptq.csv

SHA-256 `6eb474b7ecb7ef9ee263051c976846218c0671a01436f14b671f558cd646a808`

<a id="batch-dc194b26f2e74104be868a2d7e9865b6"></a>

### ptq · 2026-12-28 06:37:49 UTC

`model-bench` · 批次 `dc194b26f2e74104be868a2d7e9865b6` · completed（执行 18/18） · 时钟 `prepared_rgb`

`warmup_seconds=2 benchmark_seconds=20`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 模型 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|
| 1, 6, 8, 11, 13, 18 | `model=yolo26s_800x608_fp16` | 13.275（12.800–14.600） | — |
| 2, 4, 9, 10, 15, 17 | `model=yolo26s_800x608_int8` | 61.475（60.600–62.300） | — |
| 3, 5, 7, 12, 14, 16 | `model=rk_kl_divergence_hybrid_13` | 52.125（50.850–52.600） | — |

## reid-before.csv

SHA-256 `dd88c1ab99d301d5b0fad7b53529ba3a46db1f4ec6a52fdbfe2e8263ac19f340`

<a id="batch-a7003559e4684bacb3bb1ff6be77d282"></a>

### dual-osnet · 2026-12-28 06:21:45 UTC

`dual-replay` · 批次 `a7003559e4684bacb3bb1ff6be77d282` · completed（执行 6/6） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

批内还存在差异，见 `assets_sha256`。

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 6 | `osnet_model=osnet_x0_25_fp16` | 60.214（60.214–60.214） | 66.92（65.52–68.33） | 100.00% | 0.000 | — |
| 2, 5 | `osnet_model=osnet_x0_25_int8` | 60.214（60.214–60.214） | 68.38（66.38–70.38） | 100.00% | 0.000 | — |
| 3, 4 | `osnet_model=osnet_x0_25_int8_fp16` | 60.214（60.214–60.214） | 62.89（61.30–64.47） | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 6 | 全程 | 74.59 | 68.72 / 70.50 / 72.07 | 143.72 | SoC | 49.46 |
| 2, 5 | 全程 | 75.65 | 69.21 / 70.98 / 72.44 | 143.39 | SoC | 49.00 |
| 3, 4 | 全程 | 71.96 | 68.80 / 70.60 / 72.27 | 143.57 | SoC | 49.00 |

<a id="batch-fff5602b6fe948599850404bb4b74a39"></a>

### dual-osnet-rate · 2026-12-28 06:15:55 UTC

`dual-replay` · 批次 `fff5602b6fe948599850404bb4b74a39` · completed（执行 8/8） · 时钟 `source_timestamp`

`model=yolo26s_coco_int8 osnet_model=osnet_x0_25_fp16 schedule=shared reid=true warmup_seconds=0 benchmark_seconds=0 web_fps=8`

| 批内序号 | 变化参数 | 检测 FPS | 检测 P99 ms | 覆盖率 | 预览 FPS | 达标轮数或排除原因 |
|---|---|---:|---:|---:|---:|---:|
| 1, 8 | `osnet_interval_ms=100` | 60.214（60.214–60.214） | 65.45（65.38–65.51） | 100.00% | 0.000 | — |
| 2, 7 | `osnet_interval_ms=50` | 60.214（60.214–60.214） | 70.63（70.48–70.78） | 100.00% | 0.000 | — |
| 3, 6 | `osnet_interval_ms=33` | 60.214（60.214–60.214） | 70.37（70.27–70.47） | 100.00% | 0.000 | — |
| 4, 5 | `osnet_interval_ms=20` | 60.214（60.214–60.214） | 70.44（70.36–70.52） | 100.00% | 0.000 | — |

| 批内序号 | 资源采样 | 进程 CPU % | NPU 0 / 1 / 2 % | 峰值 RSS MiB | 温度来源 | 最高 °C |
|---|---|---:|---:|---:|---|---:|
| 1, 8 | 全程 | 73.91 | 68.45 / 70.26 / 72.23 | 143.82 | SoC | 46.23 |
| 2, 7 | 全程 | 72.76 | 70.26 / 71.99 / 70.32 | 144.01 | SoC | 47.15 |
| 3, 6 | 全程 | 72.05 | 71.21 / 73.05 / 71.87 | 143.92 | SoC | 46.23 |
| 4, 5 | 全程 | 72.20 | 70.22 / 71.89 / 70.61 | 143.84 | SoC | 46.69 |
