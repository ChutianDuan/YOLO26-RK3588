"""Shared build and fixture locations for the standalone board tests."""
import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType

TEST_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = TEST_ROOT.parent
SOURCE = WORKSPACE / 'yolo_run'
DEFAULT_BUILD = SOURCE / 'build-rk3588'
LEGACY_BUILD = TEST_ROOT / 'build-rk3588' / 'bin'
DEFAULT_DATASET = TEST_ROOT / 'rknn_video_compare_20261018_002d290d'
FIXTURES = TEST_ROOT / 'fixtures'
TRAFFIC_FIXTURE = FIXTURES / 'traffic/manifest.jsonl'
LONG_FIXTURE = FIXTURES / 'long/manifest.jsonl'
BDD_TOOLS = DEFAULT_DATASET / 'tools'


def build_directory(*targets: str) -> Path:
    """Use a single build for related executables. Explicit CLI paths always win."""
    for directory in (DEFAULT_BUILD, LEGACY_BUILD):
        if all((directory / name).is_file() for name in targets):
            return directory
    return DEFAULT_BUILD


def fixture_image(manifest: Path, name: str) -> Path:
    """Resolve a replay image before hashing it or linking it into a derived fixture."""
    if (not isinstance(name, str) or Path(name).name != name
            or Path(name).suffix.lower() not in {'.jpg', '.jpeg'}):
        raise ValueError('fixture file must be a JPEG basename')
    image = manifest.parent / name
    if not image.is_file() or not 0 < image.stat().st_size <= 960000:
        raise ValueError(f'missing, empty or oversized fixture JPEG: {name}')
    return image


def validate_traffic_fixture(rows: list[dict], video: dict) -> None:
    """The legacy scoring code reverses a 1280×720 to 800×600 stretch, never letterboxing."""
    if not rows or len(rows) - 1 != video['decoded_frame_count'] or len(rows) < 2:
        raise ValueError('full fixture frame count differs from dataset')
    header, fps = rows[0], video['fps']
    if ((video['width'], video['height']) != (1280, 720)
            or header.get('type') != 'mjpeg_fixture' or header.get('resize') != 'stretch_800x600'
            or (header.get('width'), header.get('height')) != (800, 600)
            or (header.get('original_width', 1280), header.get('original_height', 720)) != (1280, 720)):
        raise ValueError('legacy BDD scoring requires 1280x720 video and stretch_800x600 fixture')
    # The original board fixture predates source digests. Do not supply a digest on its behalf.
    if 'source_sha256' in header and header['source_sha256'] != video['sha256']:
        raise ValueError('traffic fixture source hash mismatch')
    if (not math.isfinite(fps) or fps <= 0
            or not math.isclose(header['negotiated_fps'], fps, rel_tol=1e-8)):
        raise ValueError('traffic fixture frame rate mismatch')
    for sequence, frame in enumerate(rows[1:]):
        if (type(frame.get('sequence')) is not int or frame['sequence'] != sequence
                or not math.isclose(frame['timestamp_ms'], sequence * 1000 / fps, abs_tol=1e-5)):
            raise ValueError(f'traffic fixture timeline mismatch at frame {sequence}')


def pack_file(pack: Path, relative: str) -> Path:
    """Reject special files and paths outside a local BDD data package."""
    path = (pack / relative).resolve()
    if (Path(relative).is_absolute() or '..' in Path(relative).parts
            or not path.is_relative_to(pack.resolve()) or not path.is_file()):
        raise ValueError(f'invalid BDD package entry: {relative}')
    return path


def bdd_evaluator(pack: Path) -> tuple[ModuleType, ModuleType]:
    """Use the trusted local reference implementation. --dataset supplies data only."""
    manifest = json.loads(pack_file(pack, 'manifest.json').read_text())
    pack_file(pack, manifest['ground_truth']['path'])
    pack_file(pack, 'frame_map.json')
    names = ('evaluate_bdd100k_tracking', 'compare')
    for name in names:
        source = BDD_TOOLS / f'{name}.py'
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f'install the local BDD reference evaluator at {source}')
        loaded = sys.modules.get(name)
        if loaded is not None and Path(loaded.__file__).resolve() != source.resolve():
            raise RuntimeError(f'unexpected evaluator module already imported: {name}')
    bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(BDD_TOOLS))
    try:
        tracker, compare = (importlib.import_module(name) for name in names)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = bytecode
    compare.ROOT = pack
    return compare, tracker


def resolve_artifact(value):
    """Only known relocated prefixes are rewritten; raw records stay untouched."""
    path = Path(value)
    for old, new in ((WORKSPACE / 'yolo_run/validation', TEST_ROOT / 'validation'),
                     (WORKSPACE / 'Camera', TEST_ROOT / 'camera')):
        try:
            return new / path.relative_to(old)
        except ValueError:
            pass
    return path


def relocate_records(value):
    if isinstance(value, list):
        return [relocate_records(v) for v in value]
    if isinstance(value, dict):
        return {k: str(resolve_artifact(v)) if k in ('output', 'config') and isinstance(v, str)
                else relocate_records(v) for k, v in value.items()}
    return value


def load_history(path):
    return relocate_records(json.loads(resolve_artifact(path).read_text()))
