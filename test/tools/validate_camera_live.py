#!/usr/bin/python3
"""Serial native RK3588 replay/soak and BDD tracking validation. No tuning/install."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess

if __package__:
    from .paths import (bdd_evaluator, validate_traffic_fixture, fixture_image, SOURCE, LONG_FIXTURE,
                       TRAFFIC_FIXTURE, DEFAULT_DATASET, build_directory)
else:
    from paths import (bdd_evaluator, validate_traffic_fixture, fixture_image, SOURCE, LONG_FIXTURE,
                       TRAFFIC_FIXTURE, DEFAULT_DATASET, build_directory)

def save(path, value):
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def npu_average(resources):
    values = {str(core): [] for core in range(3)}
    for row in resources:
        for core, percent in re.findall(r'Core([012]):\s*(\d+)%', row.get('npu_load','')):
            values[core].append(int(percent))
    return {core: statistics.mean(samples) if samples else None for core,samples in values.items()}

def validated_events(rows: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    if not rows or rows[-1].get('type') != 'summary' or rows[-1].get('status') != 'completed':
        raise ValueError('camera_live run did not complete')
    summary = rows[-1]
    frames = [r for r in rows if r['type'] == 'frame']
    detections = [r for r in rows if r['type'] == 'detection']
    resources = [r for r in rows if r['type'] == 'resource']
    if (not frames or len(frames) != summary['frame_count'] or not detections
            or len(detections) != summary.get('accepted_results', len(detections))):
        raise ValueError('missing frame/detection events or summary count mismatch')
    for events in (frames, detections):
        if any(a['sequence'] >= b['sequence'] for a, b in zip(events, events[1:])):
            raise ValueError(f"non-monotonic {events[0]['type']} sequence")
    if any(r['correction_timestamp_ms'] is not None and r['correction_timestamp_ms'] > r['timestamp_ms'] for r in frames):
        raise ValueError('non-causal track correction')
    return frames, detections, resources


def run(binary, work, name, args, env, timeout=300):
    output, log = work / (name + '.jsonl'), work / (name + '.log')
    # Scoring uses source-image coordinates; keep the baseline full field of view.
    command = [str(binary), '--preview', 'off', '--stabilize', 'off', '--output', str(output), *map(str, args)]
    print('RUN', name, flush=True)
    with log.open('x') as f:
        p = subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f'{name} failed ({p.returncode}); see {log}')
    rows = read(output)
    frames, _, resources = validated_events(rows)
    if any(t['last_match_age_ms'] > 500 for r in frames for t in r['tracks']):
        raise ValueError(f'{name}: prediction age exceeds 500 ms')
    steady = [r for r in resources if r['frame_count'] >= 150]
    summary = rows[-1]
    checks = {
        'bounded_queues': summary['result_queue_peak'] <= 3 and summary['json_queue_peak'] <= 64,
        'no_decoded_pool_exhaustion': summary['decoded_pool_dropped'] == 0,
        'no_timestamp_drops': summary['source'].get('timestamp_dropped',0) == 0,
        'fd_stable_after_warmup': len(steady) >= 2 and max(r['fd_count'] for r in steady) == min(r['fd_count'] for r in steady),
        'rss_growth_under_4mb_after_warmup': len(steady) >= 2 and steady[-1]['rss_mb'] - steady[0]['rss_mb'] < 4,
    }
    record = dict(name=name, command=command, output=str(output), summary=summary, checks=checks,
                  npu_load_percent_sample_mean=npu_average(resources))
    save(work / (name + '.measurement.json'), record)
    print('DONE', name, 'frames',len(frames),'output_fps',round(summary['output_fps'],2),
          'inference_fps',round(summary['inference_fps'],2),'correction_p95_ms',summary['timing']['correction_age']['p95_ms'],flush=True)
    if not all(checks.values()):
        raise RuntimeError(f'{name} checks failed: {checks}')
    return record

def quality(output: Path, pack: Path) -> dict:
    compare, evaluator = bdd_evaluator(pack)
    manifest, labels, crowds = compare.load_context()
    # The reference evaluator tests adjacent dictionary keys (i - 1). Keep
    # original source IDs in the objects and use every annotation, including
    # those for which the real-time pipeline emitted no prediction.
    stride = manifest['ground_truth']['label_index_to_source_frame_stride']
    mapping = json.loads((pack / 'frame_map.json').read_text(encoding='utf-8'))
    if (type(stride) is not int or stride <= 0 or not isinstance(mapping, list) or not mapping
            or len(mapping) != len(labels)
            or any(not isinstance(row, dict) or type(row.get('label_index')) is not int
                   or type(row.get('frame_index')) is not int or row['label_index'] != i
                   or row['frame_index'] != i * stride or row['frame_index'] not in labels
                   for i, row in enumerate(mapping))):
        raise ValueError('BDD frame_map.json does not match the annotation timeline')
    timeline = [row['frame_index'] for row in mapping]
    predictions = {index: [] for index in labels}
    present = set()
    for row in read(output):
        if row.get('type') != 'frame':
            continue
        index = row['sequence']
        if index not in labels:
            continue
        present.add(index)
        for item in row['tracks']:
            cls = item['class_id']
            if cls not in manifest['annotated_class_ids'] or item['score'] < .25:
                continue
            b = item['bbox']
            box = (b[0]*1280/800,b[1]*720/600,b[2]*1280/800,b[3]*720/600)
            predictions[index].append(evaluator.ObjectRecord(index,str(item['track_id']),manifest['classes'][cls],box,item['score']))
    candidates, ignored = compare.suppress_ignored(predictions, labels, crowds, .5)
    metrics = evaluator.tracking_metrics(
        {i: labels[source] for i, source in enumerate(timeline)},
        {i: candidates.get(source, []) for i, source in enumerate(timeline)},
        .5, manifest['video']['fps'] / stride)
    # This scorer uses greedy frame pairs for IDF1 and retains ever_matched
    # across visibility gaps. Keep the distinction in exported results.
    metrics.update(tracking_evaluator='bdd_reference', tracking_timebase='label_index',
                   source_frame_stride=stride)
    errors = []
    for index, objects in labels.items():
        for a,b,iou in evaluator.match_frame(objects,candidates.get(index,[]),.5):
            gt, pred = objects[a].box,candidates[index][b].box
            errors.append((((gt[0]+gt[2]-pred[0]-pred[2])/2)**2 + ((gt[1]+gt[3]-pred[1]-pred[3])/2)**2)**.5)
    metrics.update(labeled_frames=len(labels), output_labeled_frames=len(present),
        missing_labeled_frames_scored_as_empty=len(labels)-len(present), ignored_predictions=ignored,
        mean_matched_center_error_px=statistics.mean(errors) if errors else None,
        p95_matched_center_error_px=evaluator.percentile(errors,.95),
        geometry='JPEG stretched to 800x600; predictions restored to original 1280x720 for GT',
        boundary='single existing BDD training sequence; not an independent industrial accuracy evaluation')
    return metrics

def p95(timing: dict) -> float | None:
    value = timing['p95_ms']
    return value if timing.get('count', 1) and value != timing.get('overflow_bin_ms', 4096) else None

def render(work, records, selected, qualities):
    def latency(timing):
        value = p95(timing)
        return '—' if value is None else f'{value:.0f}'

    rows = ['# camera_live 板端验证', '', '时间：'+datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(), '',
        'V4L2 800×600 MJPEG，请求 30 FPS；MPP→NV12→RGA→YOLO26 INT8；无屏输出仍执行 BGR 转换与画框。',
        '防抖关闭以保持原图坐标。实采 MJPEG 轮换 DMA-BUF，复制量见各次运行的 compressed_copy_bytes；延迟统计到板端输出。', '',
        '| 运行 | 输出帧 | 源 FPS | 输出 FPS | 检测 FPS | 输出延迟 P95 ms | 校正数据年龄 P95 ms | CPU % | 峰值 RSS MiB | 温度 °C |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for record in records:
        s = record['summary']
        rows.append(f'| {record["name"]} | {s["frame_count"]} | {s["source"]["observed_source_fps"]:.2f} | {s["output_fps"]:.2f} | '
            f'{s["inference_fps"]:.2f} | {latency(s["timing"]["output_latency"])} | {latency(s["timing"]["correction_age"])} | '
            f'{s["cpu_percent"]:.1f} | {s["resources"]["max_rss_mb"]:.2f} | {s["resources"]["max_temperature_c"]:.2f} |')
    rows += ['', '| 摄像头运行 | NPU Core0 / Core1 / Core2 采样均值 % |', '|---|---:|']
    for record in records:
        if record['name'].startswith('camera-'):
            averages = record.get('npu_load_percent_sample_mean',{})
            values = ' / '.join(f'{averages[str(i)]:.1f}' if averages.get(str(i)) is not None else 'n/a' for i in range(3))
            rows.append(f'| {record["name"]} | {values} |')
    rows += ['', 'NPU 值为第一帧和之后每 30 帧读取的驱动快照均值。采样无法精确覆盖整个运行区间。',
        '', (f'按同一夹具的校正年龄 P95 推荐 `{selected}`。差距不足 5% 时优先使用较少的 Context。'
             if selected else '部分模式缺少有效的校正年龄 P95，未推荐默认模式。'),
        '分位数按 1 ms 向上取整。超过 4095 ms 计入溢出桶。无样本或分位落在溢出桶时显示 —。', '',
        '## 交通视频预测框与 ID', '', '| 模式 | IDF1 | MOTA | ID 切换 | 平均匹配 IoU | 中心误差均值 / P95 px | 标注帧输出 / 总数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for mode,q in qualities.items():
        rows.append(f'| {mode} | {q["idf1"]:.4f} | {q["mota"]:.4f} | {q["id_switches"]} | {q["mean_matched_iou"]:.4f} | '
            f'{q["mean_matched_center_error_px"]:.2f} / {q["p95_matched_center_error_px"]:.2f} | {q["output_labeled_frames"]} / {q["labeled_frames"]} |')
    rows += ['', 'BDD100K 现有训练序列，1210 帧、202 个标注时刻。JPEG 拉伸至 800×600，评分前将框还原至 1280×720；'
        '按既有评测器忽略 crowd/distractor，IoU≥0.5，缺失输出帧按空预测评分。误差仅统计已匹配目标，不代表总体定位误差。',
        '该预处理和实时调度与既有 LK 离线基线不同，不能将指标差异完全归因于 Kalman 或 NPU 模式。', '',
        '## 验证边界', '', '实摄各模式输出帧数见表。源≥29.5 FPS 时要求输出≥29 FPS。'
        '源帧率不足则如实记录，未修改曝光、锁频、驱动或系统配置。FD/RSS 检查从第 150 个输出帧开始。',
        '实际显示、物理拔插、驱动卡死恢复、自动重连、多路和工业场景精度仍未验证。', '',
        '逐帧数据、命令、队列/丢帧/复制字节、阶段时延、资源采样和检查见同目录 JSONL、measurement.json 与 report.json。', '']
    (work/'report.md').write_text('\n'.join(rows))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build-dir', type=Path, default=build_directory('camera_live', 'live_npu_test'))
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--fixture', type=Path, default=LONG_FIXTURE)
    p.add_argument('--traffic-fixture', type=Path, default=TRAFFIC_FIXTURE)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    p.add_argument('--device', type=Path, default=os.getenv('YOLO_TEST_CAMERA') or None)
    p.add_argument('--replay-frames', type=int, default=900,
                   help='output limit per mode for the long fixture, default 900')
    p.add_argument('--soak-frames', type=int, default=3000)
    args = p.parse_args()
    if not args.device:
        p.error('specify --device or set YOLO_TEST_CAMERA')
    if min(args.soak_frames, args.replay_frames) < 180:
        p.error('soak/replay frames must be >=180 for two resource samples after warmup')
    traffic_rows = read(args.traffic_fixture)
    pack = args.dataset.resolve()
    bdd_evaluator(pack)
    validate_traffic_fixture(traffic_rows, json.loads((pack / 'manifest.json').read_text())['video'])
    work = args.output_dir.resolve(); work.mkdir(parents=True, exist_ok=False)
    save(work / 'traffic-jpeg-sha256.json',
         {r['file']: digest(fixture_image(args.traffic_fixture, r['file'])) for r in traffic_rows[1:]})
    env = dict(os.environ)
    for key in ('LD_LIBRARY_PATH','LD_PRELOAD'):
        env.pop(key,None)
    binary = args.build_dir.resolve()/'camera_live'
    environment = {'date_shanghai':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
        'platform':platform.platform(),'binary_sha256':digest(binary),'fixture_sha256':digest(args.fixture),
        'traffic_fixture_sha256':digest(args.traffic_fixture),
        'traffic_fixture_declared_source_sha256':traffic_rows[0].get('source_sha256'),
        'dataset_manifest_sha256':digest(pack/'manifest.json'),
        'model_sha256':digest(SOURCE.parent/'yolo_model_rknn/yolo26s_800x608/yolo26s_800x608_int8.rknn'),
        'mpp_sha256':digest(Path('/opt/rockchip/mpp/lib/librockchip_mpp.so')),
        'rga_sha256':digest(Path('/opt/rockchip/librga/lib/librga.so')),
        'rknn_sha256':digest(Path('/opt/rknn/runtime-2.5.0/lib/librknnrt.so'))}
    save(work/'environment.json',environment)
    with (work/'npu-equivalence.log').open('x') as f:
        subprocess.run([str(args.build_dir.resolve()/'live_npu_test')],stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=90)
    records=[]; replay=[]
    for mode in ('default','all','split'):
        record = run(binary,work,'replay-'+mode,['--replay',args.fixture.resolve(),'--npu-mode',mode,
                                                '--max-frames',args.replay_frames],env,
                     timeout=max(300, args.replay_frames / 10 + 60))
        if record['summary']['frame_count'] != args.replay_frames:
            raise ValueError(f'{mode}: replay ended before --replay-frames')
        records.append(record); replay.append(record)
    ages = {r['summary']['npu_mode']: p95(r['summary']['timing']['correction_age']) for r in replay}
    selected = None
    if None not in ages.values():
        best = min(ages.values())
        eligible = [mode for mode, value in ages.items() if value == best or value < best / .95]
        selected = min(eligible, key=lambda mode: (mode == 'split', ages[mode], mode != 'default'))
    qualities={}
    for mode in dict.fromkeys(('default',selected or 'default')):
        record=run(binary,work,'traffic-'+mode,['--replay',args.traffic_fixture.resolve(),'--npu-mode',mode],env)
        records.append(record); qualities[mode]=quality(Path(record['output']),args.dataset.resolve())
        save(work/('quality-'+mode+'.json'),qualities[mode])
    device = ['--device', args.device]
    for mode in ('default','all','split'):
        record=run(binary,work,'camera-'+mode,[*device,'--npu-mode',mode,'--max-frames',args.soak_frames],env,
                   timeout=max(300, args.soak_frames / 10 + 60))
        if record['summary']['frame_count'] != args.soak_frames:
            raise ValueError(f'{mode}: camera frame count differs from --soak-frames')
        source_fps=record['summary']['source']['observed_source_fps']
        record['performance_status']='pass' if source_fps>=29.5 and record['summary']['output_fps']>=29 else (
            'source_below_29.5_fps' if source_fps<29.5 else 'output_below_29_fps')
        records.append(record)
    save(work/'report.json',dict(selected_npu_mode=selected,records=records,quality=qualities,environment=environment))
    render(work,records,selected,qualities)
    if any(r.get('performance_status') == 'output_below_29_fps' for r in records):
        raise RuntimeError('output below 29 FPS with sufficient source FPS; see report.json')
    print('SELECTED',selected,flush=True)

if __name__=='__main__':
    main()
