# 原生程序与本机部署

统一入口见[实验手册](experiments.md)。排查设备、比对原始事件或在现有服务里直接调用二进制时，可以绕开实验编排层。这里列出原生入口的默认行为。[场景配置](../configs/scenarios/catalog.json)会显式传参，例如单路回放默认选择 COCO INT8、关闭窗口并开 Trace。

## 原生入口

| 程序 | 输入 | 默认模型与行为 |
|---|---|---|
| `yolo_run` | 本地图片或视频 | 交通 10 类，800×608 FP16。视频异步检测目标为 4 FPS，中间帧使用 LK 和 ByteTrack。 |
| `camera_run` | USB YUYV，800×600，请求 15 FPS | 交通 INT8，V4L2 DMA-BUF 采集，单 Context 逐帧检测，可保存快照。 |
| `camera_live` | USB MJPEG，800×600，请求 30 FPS。也支持 JPEG 序列回放 | 交通 INT8，MPP 解码，三个独立单核 Context，ByteTrack/Kalman 跟踪。防抖和本地预览默认开启，推流默认关闭。 |
| `camera_multi_live` | 两台 USB MJPEG 摄像头或两路同步回放 | COCO640 INT8 双路检测，OSNet FP16 行人跨镜头关联。[启动与验收](../yolo_run/deploy/DUAL_CAMERA.md) |
| `yolo_multi` | 1～4 路本地视频 | 交通 INT8，三个单核 Worker 轮询各路就绪帧。各路独立跟踪、预测和输出。 |

以下命令从仓库根目录运行，使用系统动态库。每次运行用 `mktemp -d` 新建结果目录。摄像头默认按 USB 设备的持久名称打开。用 `v4l2-ctl --list-devices` 查看本机节点，必要时给摄像头命令加 `--device /dev/videoN`。

**本地图片或视频**　将输入路径替换为自己的文件。视频输入对应的标注输出扩展名使用 `.avi`。

```bash
input=/path/to/image.jpg
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/yolo_run \
  --input "$input" --output "$out/results.jsonl" --annotated "$out/marked.jpg"
```

**YUYV 逐帧检测**　采集 150 帧，保存检测记录和一张快照。

```bash
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_run \
  --io dmabuf --max-frames 150 --output "$out/results.jsonl" --snapshot "$out/frame.png"
```

**MJPEG 实时检测与跟踪**　以下命令适用于无桌面的板卡。结束时 JSONL 的 `summary` 给出 `frame_count`、`inference_count`、`accepted_results` 和各阶段丢帧计数。

```bash
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_live \
  --preview off --max-frames 300 --output "$out/live.jsonl"
```

**四路本地视频**　可传入四个不同文件。以下示例把同一个文件独立解码四次，关闭预览与录像，运行 10 秒。整体统计写入 `channels/summary.json`，每路另有检测与画面记录。

```bash
clip=/path/to/video.mp4
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/yolo_multi \
  --input "$clip" --input "$clip" --input "$clip" --input "$clip" \
  --duration-seconds 10 --preview off --record off --output-dir "$out/channels"
```

符合 [AVC1 格式限制](../yolo_run/video/MULTI_VIDEO.md#硬件文件解码约束)的文件可在命令中加入 `--decoder mpp`，直接从 DMA-BUF 的 NV12 图像进行 RGA 预处理。默认的 OpenCV 路径使用每路 1 个 FFmpeg 线程，可单独指定 `--decode-threads 2`。对比时检查各路实际检测、解码过期、输出重复、录制与错误计数。

## 可选的局域网推流

推流是单路画面分支的独立选项。VisionTrack 浏览器读取本机 JPEG 与事件，无需安装 MediaMTX。仅在已授权的受控局域网中启用下述独立发布程序。请先按现场策略检查 [MediaMTX 配置](../yolo_run/deploy/mediamtx.yml) 的监听地址及访问权限。Web 会话令牌只保护 VisionTrack API。

MPP 将画框后的图像编码为 H.264，程序封装 MPEG-TS 发往本机 UDP 12340。独立 FFmpeg 发布器复制码流给 MediaMTX。使用推流时可在板上执行 `sh yolo_run/deploy/install_mediamtx.sh` 将固定版本 v1.21.2 下载到项目目录。以下三组命令分别在仓库根目录的三个终端运行。

```bash
# 终端一：启动 MediaMTX，填写观看端可达的板端 IP
read -r -p '板端局域网 IP：' board_ip
MTX_WEBRTCADDITIONALHOSTS="$board_ip" ./tools/mediamtx/v1.21.2/mediamtx yolo_run/deploy/mediamtx.yml
```

```bash
# 终端二：从本机 UDP 接收并发布
/usr/bin/python3 yolo_run/deploy/publish_rtsp.py --input-port 12340 --url rtsp://127.0.0.1:8554/camera1
```

```bash
# 终端三：启动摄像头与编码器
out=$(mktemp -d)
env -u LD_LIBRARY_PATH -u LD_PRELOAD ./yolo_run/build-rk3588/camera_live \
  --preview off --stream on --output "$out/stream.jsonl"
```

浏览器地址为 `http://<板端IP>:8889/camera1`，RTSP 播放器地址为 `rtsp://<板端IP>:8554/camera1`。三个前台进程可分别用 Ctrl+C 结束。
