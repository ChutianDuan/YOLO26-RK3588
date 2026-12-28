import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import paths
from paths import WORKSPACE, TEST_ROOT, resolve_artifact, relocate_records, load_history
from stream_soak import loopback_config


class ToolPaths(unittest.TestCase):
    def test_prefer_main_build_without_mixing_binary_trees(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            main, legacy = root / 'yolo_run/build-rk3588', root / 'test/build-rk3588/bin'
            main.mkdir(parents=True)
            legacy.mkdir(parents=True)
            targets = ('camera_live', 'live_npu_test')
            with mock.patch.multiple(paths, DEFAULT_BUILD=main, LEGACY_BUILD=legacy):
                self.assertEqual(paths.build_directory(*targets), main)
                (main / targets[0]).touch()
                for name in targets:
                    (legacy / name).touch()
                self.assertEqual(paths.build_directory(*targets), legacy)
                (main / targets[1]).touch()
                self.assertEqual(paths.build_directory(*targets), main)

    def test_fixture_locations_without_private_archives(self):
        self.assertEqual(paths.TRAFFIC_FIXTURE, TEST_ROOT / 'fixtures/traffic/manifest.jsonl')
        self.assertEqual(paths.LONG_FIXTURE, TEST_ROOT / 'fixtures/long/manifest.jsonl')
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'manifest.jsonl'
            image = manifest.parent / 'a.jpg'
            image.touch()
            with self.assertRaises(ValueError):
                paths.fixture_image(manifest, 'a.jpg')
            image.write_bytes(b'fixture')
            self.assertEqual(paths.fixture_image(manifest, 'a.jpg'), image)
            for name in ('../a.jpg', str(image), 'a.png', 'missing.jpg'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    paths.fixture_image(manifest, name)

    def test_external_data_cannot_supply_evaluator_code(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / 'external'
            (pack / 'tools').mkdir(parents=True)
            manifest = {'video': {'path': 'video.mov'}, 'ground_truth': {'path': 'labels.json'}}
            (pack / 'manifest.json').write_text(json.dumps(manifest))
            for name in ('video.mov', 'labels.json', 'frame_map.json'):
                (pack / name).touch()
            for name in ('compare', 'evaluate_bdd100k_tracking'):
                (pack / 'tools' / f'{name}.py').write_text("raise AssertionError('unexpected import')")
            old_path = list(sys.path)
            with mock.patch.object(paths, 'BDD_TOOLS', root / 'missing-trusted-tools'):
                with self.assertRaises(FileNotFoundError):
                    paths.bdd_evaluator(pack)
            self.assertEqual(sys.path, old_path)

    def test_pack_paths_cannot_escape_or_follow_external_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pack = root / 'pack'
            pack.mkdir()
            (root / 'unrelated').touch()
            (pack / 'external').symlink_to(root / 'unrelated')
            (pack / 'labels.json').touch()
            self.assertEqual(paths.pack_file(pack, 'labels.json'), pack / 'labels.json')
            for bad in ('../unrelated', str(root / 'unrelated'), 'external', '.'):
                with self.subTest(name=bad), self.assertRaises(ValueError):
                    paths.pack_file(pack, bad)

    def test_stream_test_configuration_binds_only_loopback(self):
        template = (WORKSPACE / 'yolo_run/deploy/mediamtx.yml').read_text()
        result = loopback_config(template, 12345)
        self.assertIn('rtspAddress: 127.0.0.1:12345\n', result)
        self.assertIn('webrtc: false\n', result)
        self.assertNotIn('ips: []', result)
        with self.assertRaises(ValueError):
            loopback_config(template.replace('hls: false', 'hls: true'), 12345)

    def test_camera_tools_require_device_before_creating_output_or_children(self):
        tools = TEST_ROOT / 'tools'
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, YOLO_TEST_CAMERA=''), \
                mock.patch('subprocess.Popen', side_effect=AssertionError('unexpected process')):
            destination = Path(directory) / 'output'
            for name in ('validate_capture', 'benchmark_dma_capture', 'camera_soak', 'stream_soak',
                         'validate_camera_live'):
                flag = '--output' if name == 'stream_soak' else '--output-dir'
                with self.subTest(name=name), mock.patch.object(sys, 'argv', [name, flag, str(destination)]):
                    script = runpy.run_path(str(tools / f'{name}.py'))
                    errors = io.StringIO()
                    with self.assertRaises(SystemExit) as result, contextlib.redirect_stderr(errors):
                        script['main']()
                    self.assertEqual(result.exception.code, 2)
                    self.assertIn('YOLO_TEST_CAMERA', errors.getvalue())
                    self.assertFalse(destination.exists())
            self.assertIn('main', runpy.run_path(str(tools / 'soak_test.py')))


class HistoricalPaths(unittest.TestCase):
    def test_validation_prefix_and_boundary(self):
        self.assertEqual(resolve_artifact(WORKSPACE / 'yolo_run/validation/a/b.jsonl'), TEST_ROOT / 'validation/a/b.jsonl')
        sibling = WORKSPACE / 'yolo_run/validation-other/a'
        self.assertEqual(resolve_artifact(sibling), sibling)

    def test_camera_and_current_paths(self):
        self.assertEqual(resolve_artifact(WORKSPACE / 'Camera/x.jpg'), TEST_ROOT / 'camera/x.jpg')
        self.assertEqual(resolve_artifact(TEST_ROOT / 'validation/x'), TEST_ROOT / 'validation/x')

    def test_provenance_command_is_preserved(self):
        old = str(WORKSPACE / 'yolo_run/validation/x.jsonl')
        record = {'runs': [{'output': old, 'command': ['binary', old]}]}
        result = relocate_records(record)
        self.assertEqual(record['runs'][0]['output'], old)
        self.assertEqual(result['runs'][0]['command'], ['binary', old])
        self.assertEqual(result['runs'][0]['output'], str(TEST_ROOT / 'validation/x.jsonl'))

    def test_loading_report_preserves_original_file(self):
        # The path adapter must remain testable without old experiment outputs.
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'report.json'
            old = str(WORKSPACE / 'yolo_run/validation/example.jsonl')
            raw = json.dumps({'runs': [{'output': old, 'command': ['binary', old]}]}).encode()
            file.write_bytes(raw)
            relocated = load_history(file)
            self.assertEqual(relocated['runs'][0]['output'], str(TEST_ROOT / 'validation/example.jsonl'))
            self.assertEqual(relocated['runs'][0]['command'], ['binary', old])
            self.assertEqual(file.read_bytes(), raw)


if __name__ == '__main__':
    unittest.main()
