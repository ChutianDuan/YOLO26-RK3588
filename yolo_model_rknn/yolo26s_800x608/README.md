# YOLO26s 800×608 交通目标检测

这三份权重用于交通场景下的 10 类目标检测，使用 RKNN-Toolkit2 2.5.0 转换为 RK3588 模型。板端使用 RKNN Runtime 2.5.0。类别 ID 从 0 开始，顺序见 [10 类标签表](../../yolo_run/deploy/classes.json)。

| 权重 | 精度 | 项目入口 |
| --- | --- | --- |
| [yolo26s_800x608_fp16.rknn](yolo26s_800x608_fp16.rknn) | FP16 浮点基线 | `yolo_run` 默认配置 |
| [yolo26s_800x608_int8.rknn](yolo26s_800x608_int8.rknn) | 训练后 INT8 量化 | `camera_run`、`camera_live` 和 `yolo_multi` 的默认交通模型 |
| [rk_kl_divergence_hybrid_13.rknn](rk_kl_divergence_hybrid_13.rknn) | 根据逐层量化误差分配 INT8 和 FP16 | 配合交通配置使用 `--model` 选择 |

- 输入宽 800、高 608。等比缩放并居中填充像素值 114，向 Runtime 提供 RGB UINT8 NHWC `[1,608,800,3]`。使用 `pass_through=0` 时，由模型处理像素归一化。
- `boxes [1,4,9975]` 给出填充后图像上的 `xyxy` 像素坐标，`scores [1,10,9975]` 给出类别分数。应用以浮点读取输出，执行 YOLO26 one-to-one 两阶段 Top-K（K=300），再把框坐标还原到原图。

项目使用 [单路文件配置](../../yolo_run/config.yaml) 和 [多路文件配置](../../yolo_run/config/video_multi.yaml) 加载这些权重。

## 如何选择精度

先看[板端 PTQ 对照](../../README.md#ptq-量化对比)。[张量实查](../../handbook/results/rk3588-20261228.json)记录每份权重的输入、输出、量化参数和运行库版本。[同片段的 6 类逐类 AP](../../handbook/validation.md#检测一致性与模型精度)可用于排查行人、车辆等类别对精度变化的敏感性。

预制输入模型基准包含取回输出和后处理，三核总 FPS 适用于筛选候选权重。部署前还需用实际目标尺寸、相机供帧、预处理方式和并发配置测覆盖率与尾延迟。现有混合版的原始逐层选择文件及完整校准集未随仓库分发。按[主机转换指南](../../handbook/models.md#转换量化与模拟器对照)得到的候选需要单独核对摘要和精度。
