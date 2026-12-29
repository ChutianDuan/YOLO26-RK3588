# 历史实验怎样用于当前选型

[工程手册](README.md) · [当前验收](validation.md) · [测试分析](../test/analysis/README.md)

同一块 RK3588A 上，输入节拍、图像预处理、模型契约、并发策略和统计窗口都曾变化。本页按决策列出可沿用的经验和需要重测的条件。每组数字只在对应实验中维护。

| 2026 年 | 当时提出的问题 | 保留下来的证据 | 当前如何复核 |
|---|---|---|---|
| 10 月 18 日 | 交通模型量化后，哪些类损失最大 | [一段视频的五条检测路径](../test/analysis/models.md#原视频的逐帧检测)、[误差分解](../test/analysis/models.md#rga-路径的分类误差) | 用[原视频同帧对照](models.md#交通模型的逐帧对照)，同样处理旋转、阈值与忽略区 |
| 10 月 18 日 | LK 灰度准备和缩放是否值得优化 | [固定与动态调度](../test/analysis/video.md#lk-灰度准备与图像尺度) | [单文件时序](../docs/video.md#单文件怎样使用迟到的检测)区分检测请求、实际调用和被接受的校正 |
| 10 月 19 日 | 在源帧率下能接受多少个检测结果 | [拉伸到 MJPEG 的精度与长测](../test/analysis/models.md#限速回放的模型选择) | [逐帧与定速回放](validation.md#量化与缺帧各影响多少召回)分开报告，不能把压缩、缩放和缺帧都算作量化误差 |
| 10 月 18 日至 11 月 18 日 | 压缩包复制、颜色、缓存或防抖改变了什么 | [DMA 与防抖](../test/analysis/capture.md#取消压缩包复制与开启防抖)、[外部输入故障](../test/analysis/video.md#两个实际故障) | 对照[分配身份、像素与设备等待](../docs/buffers.md)，保留相同画面上的 CPU 参考 |
| 11 月 19 日 | 多核掩码是否等同于多个 Worker | [算子、核心与内存](../test/analysis/models.md#核掩码和算子效率) | [当前单路对照](validation.md#单-context-多核与多个单核-context)与[三核固定输入](validation.md#ptq-吞吐的独立重测)分别验证 |
| 11 月下旬 | 常规回放全覆盖后，瓶颈在哪里 | [144 轮调度矩阵](../test/analysis/trace.md)、[联合追踪与实摄](../test/tools/trace/validation.md) | [逐帧审计](../test/tools/trace/README.md)区分驱动缺号、压缩包替换、解码池等待和迟到校正 |
| 12 月 2 日 | 如何为 OSNet 留出执行时间 | [双路回放与模拟交接](../test/analysis/capture.md#双路回放与身份交接) | 对照[派发间隔与队列深度](validation.md#缩短间隔与队列的代价)，单独核对漏关联与误合并 |
| 12 月 28 日 | 当前程序在固定输入下能否复核 | [矩阵与异常轮次](../test/analysis/matrices.md)、[分组对照](results/pipeline.md) | [重测协议](validation.md#双路重测协议)要求保留输入与程序指纹，现场双摄另验 |

## 四路文件与摄像头推流

- [四路十分钟](../test/analysis/video.md#四路十分钟全程计数)与[原生 Kalman 预测](../test/analysis/video.md#原生-kalman-预测版本)使用不同的检测预算和运行时长。区分请求次数、实际检测、不同源图上的预测和重复帧，再看[当前软硬解与录制](validation.md#h264-解码与文件录制)。
- [单路推流长测](../test/analysis/capture.md#推流与故障隔离)的截止点是板端编码完成。实机复核网络分发还要观察发布、传输、播放器缓冲和显示，见[推流排障](../yolo_run/deploy/STREAMING.md#故障与统计)。

## 哪些结论可以复算

测量日以各报告注明的日期和时区为准。旧记录有的仅剩报告或 JSON 摘要，有的保留短样例，不能重建缺失的逐帧分布。早期跟踪适配曾把不连续的源帧当作相邻标注的索引，连续漏检、碎片和抖动须用完整时间线重算。原读数保留当时口径，见[历史评分边界](../test/analysis/capture.md#交通回放的身份与定位)。
