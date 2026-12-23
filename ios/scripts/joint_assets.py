"""Pin the two serving heads, their ball detector and the shared player detector."""
import hashlib
import json
from pathlib import Path

PREFIX = 'serving-models/joint-v1/'
MANIFEST = PREFIX + 'manifest.json'
MANIFEST_HASH = '262ec12c495dbb41e811f0fc7f668e9c74447bacbf4f754387d25728fe4dd141'
BALL_HASH = '34731b18ce8e0531aeacb77b232d1ecbc96bc41de0888772f98d22f54e3ef897'
BALL_HEAD = {
    'name': 'ball-head.onnx', 'sizeBytes': 138215,
    'sha256': '0316ce0dc213dcb21e2cad6819840aaa48ab8d5d340a579b3bb776a9514cbf8b',
}


def inventory():
    ios = Path(__file__).resolve().parents[1]
    source = ios.parent / 'models/serving-side/joint-v1/manifest.json'
    manifest = source if source.is_file() else ios / 'Fixtures' / MANIFEST
    data = manifest.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != MANIFEST_HASH:
        raise ValueError('Unexpected joint serving manifest')
    model = json.loads(data)
    if model['files']['ball']['sha256'] != BALL_HASH:
        raise ValueError('The iOS ball head requires the pinned detector')
    files = {PREFIX + asset['name']: asset for asset in [*model['files'].values(), model['playerDetector']]}
    files[PREFIX + BALL_HEAD['name']] = BALL_HEAD
    return data, files


def payloads():
    repo = Path(__file__).resolve().parents[2]
    data, files = inventory()
    yield MANIFEST, data
    for target, asset in files.items():
        folder = {
            'player-appearance-fp32.onnx': 'android/app/src/main/assets',
            BALL_HEAD['name']: 'ios/Models',
        }.get(asset['name'], 'models/serving-side/joint-v1')
        raw = (repo / folder / asset['name']).read_bytes()
        if len(raw) != asset['sizeBytes'] or hashlib.sha256(raw).hexdigest() != asset['sha256']:
            raise ValueError('Joint serving asset checksum or size mismatch: ' + target)
        yield target, raw
