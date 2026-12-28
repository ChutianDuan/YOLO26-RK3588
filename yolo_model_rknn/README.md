# RK3588 模型权重

各目录按模型和输出接口组织。板端使用 RKNN Runtime 2.5.0 加载 `.rknn` 文件。选择 YOLO 权重时，配置中的输入尺寸、类别表和后处理接口须与模型匹配。

| 模型 | 用途和接口 | 权重精度 |
| --- | --- | --- |
| [YOLO26s 800×608](yolo26s_800x608/README.md) | 交通目标检测，10 类，`boxes` 和 `scores` 双输出 | FP16、INT8、混合 |
| [YOLO26s COCO 640×640](yolo26s_coco/README.md) | COCO 目标检测，80 类，`boxes` 和 `scores` 双输出 | FP16、INT8、混合 |
| [YOLO26s COCO 640×640 E2E](yolo26s_coco_e2e/README.md) | COCO 目标检测，80 类，内置 Top-K，输出 `[1,300,6]` | FP16、INT8、混合 |
| [OSNet x0.25](osnet_x0_25/README.md) | 跨摄像头行人重识别，输入 128×256 的行人裁剪，输出 512 维特征 | FP16、INT8、混合 |

`YoloEngine` 默认使用双输出权重。图片、视频和单路场景要运行集成 Top-K 的 COCO 模型，请显式使用 [E2E 配置](../configs/models/coco_e2e.yaml)。双摄入口保留 COCO 双输出 INT8 检测和 OSNet FP16 行人特征提取的默认组合。

从仓库根目录运行 `bash scripts/dev.sh models verify` 核验 12 份权重及类别表。查看[模型开发、部署和质量评估](../handbook/models.md)、[板端查询结果](../handbook/results/rk3588-20261228.json)和[双摄部署说明](../yolo_run/deploy/DUAL_CAMERA.md)。

两份历史 COCO 资料中的源文件和图片路径已移除转换主机的账户与工程根目录。原有权重、校准图摘要、模拟器数值均保留。历史样例来自校准数据集，适合检查转换流程。请另用独立标注集验证精度。详见[历史记录与发布范围](../handbook/models.md#历史-coco-转换记录与发布范围)。
