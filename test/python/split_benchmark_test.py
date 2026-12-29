"""Accounting and timeline tests without opening any hardware device."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from benchmark_split_models import analyze, make_long_fixture, Monitor, native_build_commands, stats
from benchmark_multi_video import complete_run
from paths import validate_traffic_fixture
from validate_camera_live import quality, validated_events


class SplitBenchmarkTest(unittest.TestCase):
    def test_tracking_uses_every_annotation_including_missed_and_invisible_frames(self):
        # Use a different stride from the private recording. Only source frames
        # 0, 3, 12 and 18 were emitted and the person was invisible at 15.
        manifest = dict(video=dict(fps=30), ground_truth=dict(label_index_to_source_frame_stride=3),
                        annotated_class_ids=[0], classes=['person'])
        labels = {i: [i] if i != 15 else [] for i in range(0, 19, 3)}
        mapping = [dict(label_index=i, frame_index=n) for i, n in enumerate(labels)]
        track = dict(class_id=0, score=.8, track_id=1, bbox=[10, 20, 30, 40])
        compare, evaluator = mock.Mock(), mock.Mock()
        compare.load_context.return_value = manifest, labels, {}
        compare.suppress_ignored.side_effect = lambda predictions, *_: (predictions, 0)
        evaluator.ObjectRecord.side_effect = lambda source, *_: source
        evaluator.tracking_metrics.return_value = {}
        evaluator.match_frame.return_value = []
        with tempfile.TemporaryDirectory() as directory, mock.patch(
                'validate_camera_live.bdd_evaluator', return_value=(compare, evaluator)):
            pack = Path(directory)
            events = pack / 'events.jsonl'
            events.write_text(''.join(json.dumps(dict(type='frame', sequence=n, tracks=[track])) + '\n'
                                      for n in (0, 3, 12, 18)))
            path = pack / 'frame_map.json'
            path.write_text(json.dumps(mapping))
            result = quality(events, pack)
            actual, candidates, iou, fps = evaluator.tracking_metrics.call_args.args
            self.assertEqual((iou, fps), (.5, 10))
            self.assertEqual(actual, dict(enumerate(labels.values())))
            self.assertEqual(candidates, {0: [0], 1: [3], 2: [], 3: [], 4: [12], 5: [], 6: [18]})
            self.assertEqual(result['missing_labeled_frames_scored_as_empty'], 3)
            self.assertEqual(result['tracking_timebase'], 'label_index')
            self.assertEqual(result['tracking_evaluator'], 'bdd_reference')
            for bad in (None, {}, mapping[:-1], mapping[::-1], [mapping[1], *mapping[1:]],
                        [{}, *mapping[1:]], [dict(label_index=False, frame_index=0), *mapping[1:]]):
                path.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError, 'frame_map'):
                    quality(events, pack)

    def test_traffic_stretch_and_legacy_digest_handling(self):
        video = dict(width=1280, height=720, fps=30, decoded_frame_count=2, sha256='a' * 64)
        header = dict(type='mjpeg_fixture', width=800, height=600,
                      resize='stretch_800x600', negotiated_fps=30)
        frames = [dict(sequence=i, timestamp_ms=i*1000/30, file=f'{i}.jpg') for i in range(2)]
        validate_traffic_fixture([header, *frames], video)
        self.assertNotIn('source_sha256', header)
        validate_traffic_fixture([dict(header, source_sha256=video['sha256']), *frames], video)
        for changed in (dict(header, source_sha256='b'*64), dict(header, original_height=600),
                        dict(header, resize='letterbox_800x600'), dict(header, negotiated_fps=29)):
            with self.subTest(header=changed), self.assertRaises(ValueError):
                validate_traffic_fixture([changed, *frames], video)
        for invalid in (frames[:1], list(reversed(frames)), [frames[0], dict(frames[1], timestamp_ms=0)]):
            with self.subTest(frames=invalid), self.assertRaises(ValueError):
                validate_traffic_fixture([header, *invalid], video)

    def test_no_scoring_when_detected_events_or_frames_are_missing(self):
        frame = dict(type='frame', sequence=0, timestamp_ms=0, correction_timestamp_ms=None)
        detection = dict(type='detection', sequence=0)
        summary = dict(type='summary', status='completed', frame_count=1, accepted_results=1)
        self.assertEqual(validated_events([frame, detection, summary]), ([frame], [detection], []))
        for invalid in ([frame, summary], [detection, summary],
                        [frame, detection, dict(summary, accepted_results=2)],
                        [frame, detection, dict(summary, status='partial')],
                        [dict(frame, correction_timestamp_ms=1), detection, summary]):
            with self.subTest(events=invalid), self.assertRaises(ValueError):
                validated_events(invalid)

    def test_multi_run_requires_full_duration_and_channel_outputs(self):
        channel = dict(channel_id=0, inference_count=5, output_frames=12, event_dropped=0,
                       recorded_frames=0, scheduler=dict(busy=False, pending=False))
        result = dict(status='stopped', stop_reason='duration', channels=[channel])
        self.assertTrue(complete_run(result, 1, False))
        self.assertFalse(complete_run(result, 1, True))
        self.assertFalse(complete_run(result, 2, False))
        self.assertFalse(complete_run(dict(result, status='partial'), 1, False))
        self.assertFalse(complete_run(dict(result, stop_reason='signal'), 1, False))
        self.assertFalse(complete_run(dict(result, channels=[]), 1, False))

    def test_build_verification_supports_separate_production_and_test_trees(self):
        commands = native_build_commands(Path('/project/app/build/camera_live'),
                                         Path('/project/test/build/bin/live_npu_test'))
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[0][2], '/project/app/build')
        self.assertNotIn('live_npu_test', commands[0])
        self.assertEqual(commands[1][2], '/project/test/build')
        self.assertNotIn('camera_live', commands[1])
        self.assertEqual(len(native_build_commands(Path('/test/build/bin/camera_live'),
                                                   Path('/test/build/bin/live_npu_test'))), 1)

    def test_missing_samples_do_not_become_zero(self):
        self.assertIsNone(stats([None])['mean'])
        self.assertEqual(stats([None, 20, 40])['mean'], 30)

    def test_count_completed_results_in_fixed_wall_window(self):
        events = [{'type': 'camera_live', 'workers': 3, 'npu_mode': 'split'}]
        for seq in range(240):
            stamp = 10000 + seq * 1000 / 30
            events.append({'type': 'frame', 'sequence': seq, 'timestamp_ms': stamp,
                           'raw_timestamp_ms': seq * 1000 / 30, 'output_monotonic_ms': stamp + 5,
                           'output_latency_ms': 5, 'correction_timestamp_ms': None, 'correction_age_ms': None})
        for seq, worker in [(89, 0), (90, 1), (209, 2)]:
            events.append({'type': 'detection', 'sequence': seq, 'worker': worker,
                           'timestamp_ms': 10000 + seq * 1000 / 30,
                           'completed_ms': 10000 + seq * 1000 / 30 + 100,
                           'infer_ms': 90, 'preprocess_ms': 1, 'postprocess_ms': 1})
        events.append({'type': 'summary', 'status': 'completed', 'frame_count': 240,
                       'accepted_results': 3, 'inference_count': 4, 'late_results_dropped': 1,
                       'source': {'dequeued': 240}, 'result_queue_peak': 3, 'json_queue_peak': 2,
                       'decoded_pool_dropped': 0})
        result = analyze(events, [], 240, 30, 'short')
        self.assertTrue(all(result['checks'].values()))
        # seq89 completes inside the window; seq209 completes outside it.
        self.assertEqual(result['steady']['effective_detection_fps'], .5)
        self.assertEqual(result['steady']['source_detection_coverage'], 2 / 120)
        events[-1]['inference_count'] = 3
        self.assertFalse(analyze(events, [], 240, 30, 'short')['checks']['inference_accounting'])

    def test_long_fixture_has_no_time_or_sequence_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '0.jpg').write_bytes(b'fixture')
            original = root / 'manifest.jsonl'
            original.write_text(json.dumps({'type': 'mjpeg_fixture', 'width': 800, 'height': 600, 'negotiated_fps': 30}) + '\n' +
                                json.dumps({'file': '0.jpg', 'sequence': 0, 'timestamp_ms': 0}) + '\n')
            manifest, count = make_long_fixture(original, root / 'long', 600)
            data = [json.loads(line) for line in manifest.read_text().splitlines()][1:]
            self.assertEqual(count, 18001)
            self.assertGreaterEqual(data[-1]['timestamp_ms'], 600000)
            self.assertTrue(all(a['timestamp_ms'] < b['timestamp_ms'] and a['sequence'] < b['sequence'] for a, b in zip(data, data[1:])))
            self.assertEqual((manifest.parent / '0.jpg').resolve(), (root / '0.jpg').resolve())

    def test_repeated_source_files_and_invalid_soak_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'manifest.jsonl'
            (root / 'a.jpg').write_bytes(b'fixture')
            header = {'type': 'mjpeg_fixture', 'negotiated_fps': 2}
            frames = [{'file': 'a.jpg', 'sequence': i, 'timestamp_ms': i*500} for i in range(2)]
            source.write_text('\n'.join(json.dumps(row) for row in [header, *frames]))
            for i, duration in enumerate((0, -1, float('nan'), float('inf'))):
                with self.subTest(seconds=duration), self.assertRaises(ValueError):
                    make_long_fixture(source, root / f'invalid-{i}', duration)
            manifest, count = make_long_fixture(source, root / 'valid', 2)
            self.assertEqual(count, 5)
            self.assertEqual((manifest.parent / 'a.jpg').resolve(), root / 'a.jpg')
            source.write_text(json.dumps(header))
            with self.assertRaises(ValueError):
                make_long_fixture(source, root / 'empty', 1)

    def test_dma_aliases_are_counted_once(self):
        monitor = Monitor.__new__(Monitor)
        monitor.proc = Path('/fakeproc')
        monitor.read = lambda path: ('pos:\t0\nino:\t42\nsize:\t1048576\nexp_name:\tsystem\n'
                                     if 'fdinfo' in str(path) else None)
        result = monitor.dma_buffers([Path('/fakeproc/fd/3'), Path('/fakeproc/fd/4')])
        self.assertEqual(result, {'dmabuf_mib': 1, 'dmabuf_objects': 1})


if __name__ == '__main__':
    unittest.main()
