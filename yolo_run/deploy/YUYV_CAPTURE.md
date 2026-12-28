# USB YUYV 同步采集、断流与验证

`camera_run` 使用一个 RKNN Context，逐次完成 V4L2 采集、同步 RGA、YOLO 推理及 JSONL 输出。适合检查未压缩输入的颜色、stride、模型和采集稳定性。需要 MJPEG、轨迹或浏览器预览时，使用[单路实时入口](../README.md)或[双摄入口](DUAL_CAMERA.md)。

## 运行

在仓库根目录执行。将 `cam` 替换为空闲 USB 视频采集节点，优先选择 `/dev/v4l/by-path/*-video-index0`。驱动应支持逐行 800×600 YUYV、BT.601 limited 和 DMA-BUF 导入。程序请求 15 FPS，协商值记录在首行 `negotiated_fps`。

```bash
bash scripts/dev.sh build
cam=/dev/v4l/by-path/摄像头采集节点
v4l2-ctl -d "$cam" --list-formats-ext
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD yolo_run/build-rk3588/camera_run \
  --device "$cam" --io dmabuf --max-frames 150 \
  --output "$out/events.jsonl" --snapshot "$out/first.jpg"
tail -n 1 "$out/events.jsonl"
```

不指定 `--config` 时使用交通检测 800×608 INT8。`--snapshot` 可省略，其内容是带模型补边与标注的首帧，JSONL 中的检测坐标对应原始 800×600。输出路径须未创建。`--max-frames 0` 持续运行，收到 SIGINT 或 SIGTERM 后退出。`dequeued_count` 计已出队帧，含丢弃的陈旧帧和坏帧。`frame_count` 与 `inference_count` 计处理成功的帧。驱动序号缺口、坏帧和主动丢弃分别看 `driver_sequence_gaps`、`corrupt_dropped` 和 `stale_dropped`。

## 所有权与错误边界

1. [采集源](../camera/single/v4l2_camera.cpp)持有唯一视频 FD 及 2 至 4 个 DMA 槽。`DQBUF` 只取本轮已就绪的有限个槽，归还旧帧并保留最新有效帧。`image.owner` 保住该槽和采集状态，`image.dma` 保住实际分配。单线程使用，前一帧的最后一个租约释放前禁止再次 `next()`。
2. [预处理](../image/image_processing.cpp)以 `bytes_per_line / 2` 作为 YUYV 像素 stride。RGA 以 `IM_SYNC` 读取源槽、写独立的 RGB DMA-BUF。完成后[调用方](../camera/single/main.cpp)释放源帧，最后一个租约负责 `QBUF`。RKNN 和可选截图仍持有独立 RGB 缓冲。
3. 租约析构不抛异常。运行中 `QBUF` 失败会被记下，下一次 `next()` 或显式 `stop()` 报告。到达帧数上限、信号中止也必须调用 `stop()`，防止漏报末帧故障。停流后释放剩余租约不会再次入队。
4. 若 `STREAMOFF` 失败，在所有槽仍由采集状态持有时[关闭唯一视频 FD 以终止 I/O](https://docs.kernel.org/userspace-api/media/v4l/func-close.html)。消费者保留的已出队帧仍持有分配。若两步均失败，或 RGA 执行状态无法确认，仍按保护策略终止，避免设备尚在访问时复用内存。
5. [摘要](../metrics/camera_stats.cpp)保留首次错误。运行中发生断开、连续三次 1 秒超时、出队或归还失败、连续坏包时记录 `status=error`、`error_kind=capture_io`、`retryable_capture_error=true`。下游故障标为 `pipeline`。初始化或 JSONL 写入失败可能只有 stderr。
6. 仅在 `stop()` 发现最后一次 `QBUF` 或 `STREAMOFF` 失败时，仍以错误退出，摘要写入 `shutdown_error`、`error_kind=capture_shutdown`、`retryable_capture_error=false`，避免重跑已采完的时段。若运行中已有错误，停流错误另记，首个错误及其重试分类不变。

需要断流后重新尝试时，可用[统一实验入口](../../edgevision/experiments.py)，`reconnect_attempts` 默认 0，范围 0 至 5。每次重试重新检查原设备路径并单独记录运行段。不同段的相机序号和时长应分别分析。

```bash
bash scripts/dev.sh lab run camera-yuyv --input "$cam" \
  --set max_frames=150 --set reconnect_attempts=2
```

## 回归与故障注入

`yuyv_summary` 是 CPU 用例，检查正常完成、主动中止、运行故障与停流失败的分类。另两个[故障用例](../../test/cpp/camera_disconnect_test.cpp)需要真实、空闲的对应格式采集节点。测试程序仅通过链接选项 `--wrap=ioctl` 改变本进程指定调用的返回值。未设置 `YOLO_TEST_CAMERA` 时硬件用例跳过。设备分别支持两种格式时可顺序执行下列命令。

```bash
ctest --test-dir yolo_run/build-rk3588 -R '^yuyv_summary$' --output-on-failure
env -u LD_LIBRARY_PATH -u LD_PRELOAD YOLO_TEST_CAMERA="$cam" \
  ctest --test-dir yolo_run/build-rk3588 -R '^yuyv_disconnect$' -V --output-on-failure
env -u LD_LIBRARY_PATH -u LD_PRELOAD YOLO_TEST_CAMERA="$cam" \
  ctest --test-dir yolo_run/build-rk3588 -R '^camera_disconnect$' -V --output-on-failure
```

`yuyv_disconnect` 检查末帧 `QBUF` 与 `STREAMOFF` 同时失败时保留首因、单独停流失败时租约跨采集对象存活、重复停止、析构兜底、FD 计数和重新采集。`camera_disconnect` 覆盖 MJPEG 的重新入队、停流回收与重新采集。通过故障注入仍需另做真实拔插、重新枚举、分段重试与长稳验证。
