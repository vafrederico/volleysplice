import importlib.util
import copy
import hashlib
import json
from pathlib import Path
import plistlib
import struct
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location('audit_release', Path(__file__).parents[1] / 'audit-release.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def executable(minimum=17, kind=2):
    return struct.pack('<8I', 0xfeedfacf, 0x100000c, 0, kind, 1, 24, 0, 0) + \
        struct.pack('<6I', 0x32, 24, 2, minimum << 16, 26 << 16, 0)


class ReleaseResourceTests(unittest.TestCase):
    def setUp(self):
        self.manifest_path = Path(__file__).parents[2] / 'App/PrivacyInfo.xcprivacy'
        self.manifest = plistlib.loads(self.manifest_path.read_bytes())
        self.files = {name: b'{}' for name in audit.MODELS}
        self.files.update({'PrivacyInfo.xcprivacy': self.manifest_path.read_bytes(),
                           'Info.plist': plistlib.dumps({'CFBundleExecutable': 'VolleySplice',
                                                        'MinimumOSVersion': '17.0',
                                                        'ITSAppUsesNonExemptEncryption': False}),
                           'volleysplice_logo.png': b'logo', 'VolleySplice': executable()})
        self.neural = copy.deepcopy(audit.expected_neural_resources())
        for variant in self.neural['variants'].values():
            for role, asset in variant['files'].items():
                payload = ('synthetic-' + variant['directory'] + '-' + role).encode()
                asset['sha256'] = hashlib.sha256(payload).hexdigest()
                asset['sizeBytes'] = len(payload)
                self.files['rally-models/' + variant['directory'] + '/' + asset['name']] = payload
        self.files[audit.NEURAL_MANIFEST] = json.dumps(self.neural).encode()
        serving = audit.expected_serving_resources()
        self.files[audit.SERVING_MANIFEST] = json.dumps(serving).encode()
        self.files.update(audit.joint_assets.payloads())
        repository = Path(__file__).resolve().parents[3]
        for variant in serving['variants'].values():
            name = 'serving-models/' + variant['directory'] + '/' + variant['file']['name']
            self.files[name] = (repository / 'prod/public/runtime' / name).read_bytes()
        self.licenses = {'licenses/' + name: ('Synthetic license: ' + name).encode() for name in audit.LICENSE_NAMES}
        self.licenses['THIRD_PARTY_NOTICES.md'] = b'Synthetic notices'
        self.files.update(self.licenses)

    def checked(self, files):
        return audit.audit(files, files.__getitem__, self.manifest, self.neural, self.licenses)

    def test_export_compliance_requires_boolean_false(self):
        for extra in [{}, {'ITSAppUsesNonExemptEncryption': True}, {'ITSAppUsesNonExemptEncryption': 'false'}]:
            files = self.files | {'Info.plist': plistlib.dumps({'CFBundleExecutable': 'VolleySplice'} | extra)}
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'NonExemptEncryption'):
                self.checked(files)

    def test_archive_and_exported_ipa(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'App.xcarchive'
            app = archive / 'Products/Applications/VolleySplice.app'
            app.mkdir(parents=True)
            ipa = root / 'App.ipa'
            with zipfile.ZipFile(ipa, 'w') as exported:
                for name, content in self.files.items():
                    (app / name).parent.mkdir(parents=True, exist_ok=True)
                    (app / name).write_bytes(content)
                    exported.writestr('Payload/VolleySplice.app/' + name, content)
            models = root / 'models.json'
            models.write_text(json.dumps(self.neural), encoding='utf-8')
            audit.audit_release(archive, ipa, self.manifest_path, root / 'audit.json', models, self.licenses)
            report = json.loads((root / 'audit.json').read_text(encoding='utf-8'))
            self.assertEqual(len(report['ipa']['neural_assets']), 13)
            self.assertEqual(report['archive']['neural_assets'], report['ipa']['neural_assets'])
            # A fixture introduced during export must fail even if the archive is clean.
            with zipfile.ZipFile(ipa, 'a') as exported:
                exported.writestr('Payload/VolleySplice.app/base.bin', b'test')
            with self.assertRaisesRegex(ValueError, 'test resources'):
                audit.audit_release(archive, ipa, self.manifest_path, root / 'audit.json', models, self.licenses)

    def test_fixture_and_unreviewed_resource_rejection(self):
        for name in ['golden.json', 'base.bin', 'ios-editor-fixture.mp4', 'Tests/input.txt',
                     'PlugIns/Test.xctest/Info.plist', 'unknown-model.json', 'unexpected.onnx',
                     'rally-models/recall/extra.onnx', 'rally-models/private.txt', 'licenses/unreviewed.txt']:
            with self.subTest(name=name), self.assertRaises(ValueError):
                files = self.files | {name: b'test'}
                self.checked(files)

    def test_missing_manifest_or_production_model(self):
        for name, payload in audit.joint_assets.payloads():
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.checked(self.files | {name: bytes(len(payload))})
            with self.subTest(missing=name), self.assertRaises(ValueError):
                self.checked({k: v for k, v in self.files.items() if k != name})
        for name in ['PrivacyInfo.xcprivacy', next(iter(audit.MODELS)), audit.NEURAL_MANIFEST,
                     'rally-models/recall/encoder.onnx', audit.SERVING_MANIFEST,
                     'serving-models/f1/head.onnx', 'licenses/DINOv2-Apache-2.0.txt']:
            files = self.files.copy()
            del files[name]
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.checked(files)

    def test_altered_and_nested_tracking_manifest(self):
        changed = self.manifest | {'NSPrivacyTracking': True}
        for name in ['PrivacyInfo.xcprivacy', 'Frameworks/SDK.framework/PrivacyInfo.xcprivacy']:
            files = self.files | {name: plistlib.dumps(changed)}
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.checked(files)

    def test_graph_config_size_hash_and_manifest_are_pinned(self):
        for name in ['rally-models/recall/encoder.onnx', 'rally-models/f1/temporal.onnx',
                     'rally-models/f1/pipeline.json', 'serving-models/recall/head.onnx', 'serving-models/f1/head.onnx']:
            for payload in [self.files[name] + b'x', b'X' * len(self.files[name])]:
                with self.subTest(name=name, size=len(payload)), self.assertRaisesRegex(ValueError, 'checksum or size'):
                    self.checked(self.files | {name: payload})
        modified = copy.deepcopy(self.neural)
        modified['defaultVariant'] = 'high-f1'
        with self.assertRaisesRegex(ValueError, 'manifest differs'):
            self.checked(self.files | {audit.NEURAL_MANIFEST: json.dumps(modified).encode()})

    def test_notice_content_and_manifest_cannot_expand_the_allowlist(self):
        for name in self.licenses:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'license notice differs'):
                self.checked(self.files | {name: self.files[name] + b'changed'})
        invalid = copy.deepcopy(self.neural)
        invalid['variants']['high-f1']['files']['encoder']['name'] = '../unreviewed.onnx'
        with self.assertRaisesRegex(ValueError, 'Invalid pinned neural asset'):
            audit.neural_assets(invalid)
        invalid = copy.deepcopy(self.neural)
        invalid['variants']['unexpected'] = invalid['variants']['high-f1']
        with self.assertRaisesRegex(ValueError, 'Incompatible pinned neural manifest'):
            audit.neural_assets(invalid)

    def test_pinned_graphs_and_notices_match_the_source_tree(self):
        repository = Path(__file__).resolve().parents[3]
        for name, asset in audit.neural_assets(audit.expected_neural_resources()).items():
            content = (repository / 'prod/public/runtime' / name).read_bytes()
            self.assertEqual(len(content), asset['sizeBytes'])
            self.assertEqual(hashlib.sha256(content).hexdigest(), asset['sha256'])
        self.assertEqual(set(audit.expected_license_resources()), set(self.licenses))

    def test_clean_sdk_privacy_resource_is_reviewed_without_allowing_models(self):
        files = self.files | self.framework_files() | {'Frameworks/onnxruntime.framework/PrivacyInfo.xcprivacy': plistlib.dumps(self.manifest)}
        self.assertIn('Frameworks/onnxruntime.framework/PrivacyInfo.xcprivacy', self.checked(files)['privacy_manifests'])

    def framework_files(self, minimum='17.0', binary_minimum=17):
        return {'Frameworks/onnxruntime.framework/Info.plist': plistlib.dumps({
                    'CFBundleExecutable': 'onnxruntime', 'MinimumOSVersion': minimum}),
                'Frameworks/onnxruntime.framework/onnxruntime': executable(binary_minimum, 6)}

    def test_framework_stub_plist_mismatch_reproduces_itms_90208(self):
        with self.assertRaisesRegex(ValueError, '15.1 is below Mach-O requirement 17.0'):
            self.checked(self.files | self.framework_files('15.1'))
        result = self.checked(self.files | self.framework_files())
        self.assertEqual(result['deployment_versions']['Frameworks/onnxruntime.framework']['declared'], '17.0')

    def test_framework_cannot_require_newer_os_than_app(self):
        with self.assertRaisesRegex(ValueError, 'exceeds the app'):
            self.checked(self.files | self.framework_files('18.0', 18))

    def test_missing_or_malformed_framework_cannot_skip_version_audit(self):
        files = self.files | self.framework_files()
        del files['Frameworks/onnxruntime.framework/Info.plist']
        with self.assertRaisesRegex(ValueError, 'Missing embedded framework Info.plist'):
            self.checked(files)
        with self.assertRaisesRegex(ValueError, 'Mach-O executable'):
            self.checked(self.files | self.framework_files() | {'Frameworks/onnxruntime.framework/onnxruntime': b'broken'})


if __name__ == '__main__':
    unittest.main()
