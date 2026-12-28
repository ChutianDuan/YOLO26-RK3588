#!/usr/bin/env bash
# Reproduce the finite board acceptance workload. Never write in a previous campaign.
set -euo pipefail
unset LD_LIBRARY_PATH LD_PRELOAD DISPLAY WAYLAND_DISPLAY
export PATH=/usr/bin:/bin
umask 077
if [[ $# -ne 3 || ($1 != before && $1 != after) ]]; then
    echo 'Usage: YOLO_TEST_CAMERA=/dev/… bash test/tools/run_board_compare.sh before|after BIN_DIR NEW_OUTPUT_DIR' >&2
    exit 2
fi
cd -- "$(dirname -- "$0")/../.."
phase=$1
release=$2
out=$3
camera=${YOLO_TEST_CAMERA:?set YOLO_TEST_CAMERA to the MJPEG camera for this campaign}
movie=${YOLO_TEST_REPLAY:-test/fixtures/long/manifest.jsonl}
handoff=${YOLO_TEST_HANDOFF:-test/fixtures/handoff}
image=${YOLO_TEST_IMAGE:-test/fixtures/traffic/0.jpg}
if [[ ! -c $camera || ! -f $movie || ! -f $handoff/a/manifest.jsonl || ! -f $handoff/b/manifest.jsonl || ! -f $image ]]; then
    echo 'Missing camera, two handoff manifests, long replay or image fixture.' >&2
    exit 2
fi
if fuser "$camera"; then echo 'Camera is in use' >&2; exit 1; fi
mkdir -- "$out"
mkdir -- "$out/bin"
bin=$out/bin
for program in yolo_run camera_live camera_multi_live yolo_multi camera_run; do
    cp -- "$release/$program" "$bin/"
done
sha256sum "$bin"/* "$movie" "$handoff"/{a,b}/manifest.jsonl "$image" > "$out/hashes.txt"
exec > "$out/benchmarks.log" 2>&1
run_dual() {
    local name=$1
    shift
    date -u
    "$bin/camera_multi_live" --replay "$movie" --replay "$movie" --output-dir "$out/$name" \
        --schedule shared --reid on --preview off --warmup-seconds 3 --benchmark-seconds 20 "$@" > "$out/$name.log" 2>&1
    grep -E 'detection_fps|detection_coverage|p99|thresholds_passed' "$out/$name/summary.json"
}
run_single() {
    local name=$1 trace=$2
    shift 2
    date -u
    taskset -c 4-7 "$bin/camera_live" --config yolo_run/config/camera_coco640.yaml \
        --model yolo_model_rknn/yolo26s_coco/yolo26s_coco_int8.rknn --preview off --stream off \
        --stabilize on --core-masks 1,2 --queue-policy latest --infer-depth 1 --surface-count 8 \
        --packet-fifo on --trace-dir "$out/$trace" --output "$out/$name.jsonl" "$@" > "$out/$name.log" 2>&1
}
"$bin/camera_multi_live" --replay "$handoff/a/manifest.jsonl" --replay "$handoff/b/manifest.jsonl" \
    --output-dir "$out/handoff" --reid on --preview off > "$out/handoff.log" 2>&1
for number in 1 2 3; do run_dual "shared-$number"; done
"$bin/yolo_run" --input "$image" --output "$out/image.jsonl" --annotated "$out/marked.jpg" > "$out/image.log" 2>&1
run_single single trace --replay "$movie" --warmup-seconds 3 --benchmark-seconds 15
if fuser "$camera"; then echo 'Camera is in use' >&2; exit 1; fi
run_single camera camera-trace --device "$camera" --warmup-seconds 2 --benchmark-seconds 10
if [[ $phase == after ]]; then
    for number in 1 2 3; do run_dual "web-$number" --web-fps 8; done
    run_single web-single webtrace --replay "$movie" --warmup-seconds 3 --benchmark-seconds 15 --web-fps 8
fi
date -u
