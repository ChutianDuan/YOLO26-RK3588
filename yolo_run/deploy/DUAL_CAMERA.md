# 双 USB 摄像头 COCO 检测与跨镜头 ReID

`camera_multi_live` 使用 YOLO26s COCO640 INT8 和 OSNet x0.25 FP16。两路各自进行全部 80 类检测和 ByteTrack 跟踪，行人可获得跨镜头全局 ID。默认 `shared` 将三个 NPU 核用于 YOLO，Core 2 在同一个线程内用独立 Context 串行执行 YOLO 和 OSNet。`dedicated` 将 Core 0、1 分别固定给两路 YOLO，Core 2 只运行 OSNet。

[双路 NPU 调度、系统优化与实测](DUAL_NPU_SCHEDULING.md)

## 构建与启动

```bash
cd /home/yolo
cmake --preset rk3588-release -S yolo_run
cmake --build yolo_run/build-rk3588 --parallel 4 --target camera_multi_live
./yolo_run/build-rk3588/camera_multi_live --help
```

模型默认从仓库相对位置加载。OSNet 可用 `--osnet-model` 指定 FP16 文件的位置。模型包接口和 SHA256 校验见 [OSNet 板端说明](../../yolo_model_rknn/osnet_x0_25/README.md)。

两台 USB 设备都应支持 800×600、30 FPS、逐行扫描的 BT.601 full-range MJPEG 及 V4L2 DMA-BUF 采集。用 `v4l2-ctl --list-devices` 和 `v4l2-ctl -d "$cam0" --list-formats-ext` 核对采集节点和格式。两个 `--device` 参数的次序决定 `camera_id` 为 0 或 1。

```bash
cam0=/dev/v4l/by-path/第一台摄像头的采集节点
cam1=/dev/v4l/by-path/第二台摄像头的采集节点
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_multi_live \
  --device "$cam0" --device "$cam1" --output-dir "$out/live" \
  --schedule shared --reid on --preview off \
  --sync-tolerance-ms 20 --warmup-seconds 10 --benchmark-seconds 60
```

桌面环境可用 `--preview on` 查看两路并排画面。画面上的 `L` 是本路 ID，`G` 是全局 ID。`Ctrl+C`、预览窗口中的 `q` 或到达测量时长可结束运行。`--output-dir` 需要指向一个尚未创建的目录。

## 帧配对

两路 MJPEG 在解码前按源时间戳配对。`--sync-tolerance-ms` 默认为 20，配对要求绝对时间差不超过容差。程序按时间顺序比较目标帧前后的候选，每帧最多使用一次。每路最多保留两个待配帧，候选不足时最多等待约 50 ms。超差、等待过期或队列已满时丢弃旧帧。原时间戳继续用于跟踪和 ReID。预览只在同一对的两张画面都可用时刷新。配对精度以 V4L2 时间戳或出队时间为准，曝光同步取决于相机硬件。

## 回放与统计

将 `--device` 两项换成 `--replay /path/to/a/manifest.jsonl --replay /path/to/b/manifest.jsonl`。两份录像需要共用录制时钟或已经对齐到同一相对时间线。程序用双方最早的一帧确定回放起点，保留跨路时间偏移。同一份夹具输入两次可用于吞吐与同图一致性测试。

以下软件回归和固定输入基准需要板端本地的 `test/` 测试树。上面的双摄构建、实摄和回放命令可直接使用公开仓库。

```bash
cmake --preset rk3588-release -S test
cmake --build test/build-rk3588 --parallel 4 --target dual_live_test dual_inference_bench camera_multi_live
ctest --test-dir test/build-rk3588 --output-on-failure \
  -R '^(dual_live_core|dual_live_help|coco_core|live_core|multi_scheduler|multi_prediction|single_trace_format)$'
bench=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./test/build-rk3588/bin/dual_inference_bench \
  /path/to/frame.jpg 15 "$bench/prepared.json"
```

`dual_inference_bench` 使用三个已经准备好 RGB 输入的 Context，输出每核吞吐及绑定、执行、取输出、CPU 后处理耗时。双路运行可用 `--reid off` 测 YOLO 基线，再启用 ReID 对比两种调度。正式验收对同一输入预热 10 秒并测三轮各 60 秒，入选配置再测 600 秒。

- `summary.json` 给出各路有效源帧、真实检测、覆盖率、采集到检测 P50/P95/P99、队列替换和 OSNet 统计。`thresholds_passed` 要求运行正常到达计量时长、两路检测均完成校正，且各路达到至少 29.5 FPS、至少 99% 覆盖率和不超过 150 ms 的检测 P99。
- `events.jsonl` 的 `detection` 包括零目标帧。用 `(camera_id, frame_id, det_id)` 把异步 `association` 事件关联回原检测，`local_id` 仅在路内有效。`counted` 标记检测源帧是否属于计量窗。预览预测帧数在摘要单独统计。
- 两路检测记录用 `pair_id` 查找同一对帧。解码或推理阶段过载时，一对帧可能只有一条检测记录。`summary.json` 的 `frame_sync` 记录全程配对数和最大时间差，各路的 `sync_dropped` 记录配对阶段丢帧数。
- `samples.jsonl` 记录单调时间、CPU、RSS、可读取的温度、频率及 NPU 分核负载。JSONL 中 `rknn_run_ms` 是应用调用耗时。

## 缓冲与过载

两路各有独立的压缩包池和 12 个解码 Surface。YOLO 从原图 NV12 通过同步 RGA 写入每个 Context 独占的 RGB DMA-BUF。每路只保留一个待检帧，最多允许两个已经派发、尚未完成顺序校正的结果。OSNet 裁剪线程在 CPU 读取期持有对应原图租约，复制出独立的 128×256 RGB 小图后归还解码 Surface。每路最多排队八个裁剪。在 `shared` 模式下，如果有可派发的检测帧已等待 33 ms，Core 2 优先派发 YOLO。检测、裁剪和输出的过载计数分别记入摘要。

全局关联使用 0.65 余弦门槛、100 ms 采集批次及 3 秒跨镜头恢复窗口。建议用现场同步片段核对不同人的误合并和同一人在交接时的 ID 切换。显示与业务日志单独消费；当前帧的检测和局部跟踪可以在全局 ID 到达前发布。
