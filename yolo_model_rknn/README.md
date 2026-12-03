# RK3588 模型权重

各目录按模型和输出接口组织。板端使用 RKNN Runtime 2.5.0 加载 `.rknn` 文件。选择 YOLO 权重时，配置中的输入尺寸、类别表和后处理接口须与模型匹配。

| 模型 | 用途和接口 | 权重精度 |
| --- | --- | --- |
| [YOLO26s 800×608](yolo26s_800x608/README.md) | 交通目标检测，10 类，`boxes` 和 `scores` 双输出 | FP16、INT8、混合 |
| [YOLO26s COCO 640×640](yolo26s_coco/README.md) | COCO 目标检测，80 类，`boxes` 和 `scores` 双输出 | FP16、INT8、混合 |
| [YOLO26s COCO 640×640 E2E](yolo26s_coco_e2e/README.md) | COCO 目标检测，80 类，内置 Top-K，输出 `[1,300,6]` | FP16、INT8、混合 |
| [OSNet x0.25](osnet_x0_25/README.md) | 跨摄像头行人重识别，输入 128×256 的行人裁剪，输出 512 维特征 | FP16、INT8、混合 |

仓库中的 `YoloEngine` 使用双输出权重。E2E 权重需要适配单输出的推理调用方。双路摄像头默认使用 COCO 双输出 INT8 做检测，使用 OSNet FP16 提取行人特征。运行入口见 [项目 README](../README.md) 和 [双摄部署说明](../yolo_run/deploy/DUAL_CAMERA.md)。
