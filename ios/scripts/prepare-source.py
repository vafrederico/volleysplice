"""Explicit source manifest. No credentials, video corpus, or build output is uploaded."""
import argparse
import base64
import gzip
import io
import hashlib
import json
from pathlib import Path
import tarfile
import joint_assets

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--fast', action='store_true',
                    help='Store gzip blocks without compression for fast local network transfers')
args = parser.parse_args()
args.output.parent.mkdir(parents=True, exist_ok=True)
with tarfile.open(args.output, 'w:gz', compresslevel=0 if args.fast else 9) as archive:
    for folder in ('Sources', 'Tests', 'App', 'scripts', 'VolleySplice.xcodeproj'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and (path.suffix in ('.swift', '.py', '.sh', '.ps1', '.plist', '.xcprivacy', '.pbxproj', '.xcscheme', '.h', '.mm') or ('Assets.xcassets' in path.parts and path.suffix in ('.json', '.png'))):
                if path.suffix == '.sh':
                    # Windows checkouts may use CRLF; uploaded shell scripts must execute on macOS.
                    data = path.read_bytes().replace(b'\r\n', b'\n')
                    entry = archive.gettarinfo(str(path), arcname=str(path.relative_to(root)))
                    entry.size = len(data)
                    archive.addfile(entry, io.BytesIO(data))
                else:
                    archive.add(path, arcname=path.relative_to(root))
    archive.add(root / 'Package.swift', arcname='Package.swift')
    ort_package = Path('Dependencies/ONNXRuntime/Package.swift')
    archive.add(root / ort_package, arcname=ort_package.as_posix())
    ort_bindings = root / 'Dependencies/ONNXRuntime/Bindings'
    if ort_bindings.is_dir():
        for path in sorted(ort_bindings.rglob('*')):
            if path.is_file() and (path.suffix in ('.h', '.mm', '.json') or path.name == 'LICENSE'):
                archive.add(path, arcname=path.relative_to(root).as_posix())
    # Reuse the published portable graphs; iOS retains native FP32 embeddings.
    neural_manifest = root.parent / 'models/distilled-large/ios-manifest.json'
    manifest = json.loads(neural_manifest.read_text(encoding='utf-8'))
    archive.add(neural_manifest, arcname='Fixtures/rally-models/manifest.json')
    for variant in manifest['variants'].values():
        for asset in variant['files'].values():
            relative = Path(variant['directory']) / asset['name']
            payload = root.parent / 'prod/public/runtime/rally-models' / relative
            data = payload.read_bytes()
            if len(data) != asset['sizeBytes'] or hashlib.sha256(data).hexdigest() != asset['sha256']:
                raise ValueError('Pinned iOS neural asset differs: ' + str(relative))
            archive.add(payload, arcname='Fixtures/rally-models/' + relative.as_posix())
    archive.add(root.parent / 'THIRD_PARTY_NOTICES.md', arcname='Fixtures/THIRD_PARTY_NOTICES.md')
    serving_manifest = root.parent / 'models/serving-side/web-manifest.json'
    serving = json.loads(serving_manifest.read_text(encoding='utf-8'))
    archive.add(serving_manifest, arcname='Fixtures/serving-models/manifest.json')
    for name, payload in joint_assets.payloads():
        entry = tarfile.TarInfo('Fixtures/' + name)
        entry.size = len(payload)
        archive.addfile(entry, io.BytesIO(payload))
    for selection, variant in serving['variants'].items():
        if variant['encoderSha256'] != manifest['variants'][selection]['files']['encoder']['sha256']:
            raise ValueError('Serving head does not match iOS rally encoder')
        asset = variant['file']
        relative = Path(variant['directory']) / asset['name']
        payload = root.parent / 'prod/public/runtime/serving-models' / relative
        data = payload.read_bytes()
        if len(data) != asset['sizeBytes'] or hashlib.sha256(data).hexdigest() != asset['sha256']:
            raise ValueError('Pinned iOS serving asset differs: ' + str(relative))
        archive.add(payload, arcname='Fixtures/serving-models/' + relative.as_posix())
    archive.add(root / 'Tests/Fixtures/neural-runtime-golden.json', arcname='Fixtures/neural-runtime-golden.json')
    archive.add(root / 'Tests/Fixtures/neural-serving-golden.json', arcname='Fixtures/neural-serving-golden.json')
    for name in ('TorchVision-0.26.0-BSD-3-Clause.txt', 'DINOv2-Apache-2.0.txt',
                 'ONNX-Runtime-1.24.2-MIT.txt', 'ONNX-Runtime-1.24.2-ThirdPartyNotices.txt'):
        archive.add(root.parent / 'models/distilled-large/licenses' / name, arcname='Fixtures/licenses/' + name)
    archive.add(root.parent / 'android/app/src/main/res/drawable-xxxhdpi/volleysplice_logo.png', arcname='Fixtures/volleysplice_logo.png')
    for path in (root.parent / 'android/app/src/main/assets').glob('*.json'):
        archive.add(path, arcname='Fixtures/' + path.name)
    archive.add(root.parent / 'tests/fixtures/on-device-y9-golden.json', arcname='Fixtures/golden.json')
    archive.add(root.parent / 'tests/fixtures/suppression-policy-golden.json', arcname='Fixtures/suppression-policy-golden.json')
    archive.add(root.parent / 'tests/fixtures/portable-review-preferences.json', arcname='Fixtures/portable-review-preferences.json')
    archive.add(root.parent / 'tests/fixtures/explicit-rally-groups.json', arcname='Fixtures/explicit-rally-groups.json')
    # Exact tiny media fixtures from Android's rotation/export instrumentation.
    fixture_root = root.parent / 'android/app/src/androidTest/assets'
    for name in ('overlay-fixture', 'overlay-fixture-90', 'overlay-fixture-180', 'overlay-fixture-270'):
        video = base64.b64decode((fixture_root / (name + '.mp4.b64')).read_bytes())
        video_info = tarfile.TarInfo('Fixtures/' + name + '.mp4')
        video_info.size = len(video)
        archive.addfile(video_info, io.BytesIO(video))
    # Tiny UI/export fixtures derived from Android's instrumentation clip; see Tests/Fixtures/README.md.
    for fixture in ('ios-editor-fixture', 'ios-export-fixture'):
        video = base64.b64decode((root / ('Tests/Fixtures/' + fixture + '.mp4.b64')).read_bytes())
        fixture_info = tarfile.TarInfo('Fixtures/' + fixture + '.mp4')
        fixture_info.size = len(video)
        archive.addfile(fixture_info, io.BytesIO(video))
    raw = gzip.decompress((root.parent / 'tests/fixtures/on-device-y9-base-features.bin.gz').read_bytes())
    info = tarfile.TarInfo('Fixtures/base.bin')
    info.size = len(raw)
    archive.addfile(info, io.BytesIO(raw))
print(args.output)
