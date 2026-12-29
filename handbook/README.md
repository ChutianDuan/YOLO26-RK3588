# VisionTrack 工程手册

这套手册把板端操作、算法原理、部署约束和实验证据分开。命令均在仓库根目录运行。仓库中保留原生入口，桌面、Web 和实验脚本可以独立使用。

## 阅读顺序

| 阶段 | 从哪里开始 | 能回答的问题 |
|---|---|---|
| 1 · 配好板子 | [快速启动](../README.md) · [板端环境](../环境配置.md) · [原生运行与推流](native.md) | 如何确认模型、系统库、DMA 堆和相机节点就绪，如何离开网页单独复现 |
| 2 · 看见第一帧 | [工作台操作](workbench.md) · [采集到显示](architecture.md) | 为什么 A、B 同步帧可以先有画面后有 ID，怎样从网页回到源帧 |
| 3 · 读懂算法和源码 | [源码学习路线](../学习路线.md) · [单摄防抖](../yolo_run/deploy/STABILIZATION.md) · [双路检测与关联](../yolo_run/deploy/DUAL_CAMERA.md) | 如何识别坐标系、轨迹更新、历史身份绑定和丢失重现 |
| 4 · 改模型 | [训练、转换与精度](models.md) · [配置登记](../configs/models/registry.json) | 两种 YOLO26 输出怎样解码，OSNet 的通道、归一化和相似度如何核验 |
| 5 · 查性能 | [实验与回归](experiments.md) · [双路 NPU 调度](../yolo_run/deploy/DUAL_NPU_SCHEDULING.md) · [多文件并发](../yolo_run/video/MULTI_VIDEO.md) | 如何区分速率、阶段瓶颈、共享核开销、队列替换和错过截止时间 |
| 6 · 交付 | [本次验收](validation.md) · [历史基线](history.md) · [发布前排查](troubleshooting.md) | 哪些数字来自实摄、回放或模型基准，哪些结论仍缺少现场证据 |

## 从问题找到代码

| 问题 | 先看 | 再看 |
|---|---|---|
| 参数怎样变为实际命令 | [统一入口](../scripts/dev.sh)、[场景清单](../configs/scenarios/catalog.json) | [参数校验](../edgevision/scenarios.py)、[进程与指纹](../edgevision/experiments.py) |
| 两路 USB 数据是否来自不同物理设备 | [双路 CLI](../yolo_run/camera/dual/dual_live_main.cpp) | [现场源与回放源](../yolo_run/camera/common/live_media.cpp)、[独立 YUYV 入口](../yolo_run/deploy/YUYV_CAPTURE.md) |
| MPP 何时交还缓冲 | [压缩包与输出面](../yolo_run/camera/common/live_media.cpp) | [复用条件](../yolo_run/image/reusable_slot.h)、[异常注入](../test/cpp/mpp_completion_test.cpp) |
| 框为什么落在这里 | [预处理](../yolo_run/image/image_processing.cpp)、[YOLO26 后处理](../yolo_run/model/yolo_postprocess.cpp) | [单路文件推理](../yolo_run/video/video_inference.cpp)、[坐标回映与评分](../edgevision/quality_io.py) |
| 两路同时有人时怎样发号 | [时间戳配对器](../yolo_run/camera/dual/frame_pairer.h)、[双路循环](../yolo_run/camera/dual/dual_live.cpp) | [ByteTrack](../yolo_run/tracking/byte_tracker.cpp)、[OSNet](../yolo_run/model/osnet_engine.cpp)、[身份关联](../yolo_run/tracking/person_reid.cpp) |
| 工作台如何跟随实时数据 | [JPEG 发布](../yolo_run/camera/common/web_frames.cpp)、[日志索引](../edgevision/replay.py) | [HTTP 边界](../edgevision/web.py)、[交互](../visiontrack/player.js)、[画面绘制](../visiontrack/render.js) |
| 为什么这组数字不可比 | [指标](../edgevision/metrics.py)、[Trace](../edgevision/traces.py) | [对比与回归](../edgevision/experiment_reports.py)、[检测和轨迹质量](../edgevision/quality.py) |

## 从实现追到测试证据

- `yolo_run/`、`yolo_model_rknn/` 和 `env/` 保留原位，原有模型相对路径和二进制名可以继续使用。[原生命令](native.md)适合隔离 SDK、相机和算法问题。`bash scripts/dev.sh lab plan` 可核对场景最终采用的模型与参数，场景默认值可能与直接调用程序不同。
- [技术文档](../docs/README.md)按相机、内存和文件视频解释当前源码。先用[测试指南](../test/README.md)复现实验，再从[分析索引](../test/analysis/README.md)查看按批次汇总的读数、历史证据和异常轮次。逐帧审计见 [Trace](../test/tools/trace/README.md)。
- 板端私有测试集、视频、编译目录、旧版日志、工作台素材和逐帧 JPEG 不进入仓库。全新检出时，缺少默认素材的场景会标注未就绪。可以用自己的输入、已登记的媒体编号或本机原始清单替代。`check` 与 `test` 使用同一套 CPU 回归。没有板端可选 Trace 夹具时跳过对应历史格式复核。
- 新实验运行到 `runs/<run_id>/` 中。原有 CSV、JSONL 和 Trace 可以按[实验手册](experiments.md)查询或导入。历史记录的来源、缺失字段和计时限制随报告保留。不要把不同机器的 `run.json` 直接视为可执行任务。
