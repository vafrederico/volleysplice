"""Credential-free checks for the release helper's signing and upload steps."""
import datetime
import importlib.util
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("ci_release", Path(__file__).parents[1] / "ci-release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


class ReleaseValidationTests(unittest.TestCase):
    def test_base64_from_powershell_or_clipboard(self):
        with patch.dict(os.environ, {"TEST_RELEASE_SECRET": "aGVs\r\nbG8=\n"}):
            self.assertEqual(release.decode_secret("TEST_RELEASE_SECRET"), b"hello")

    def profile(self):
        return {
            "TeamIdentifier": ["ABCDE12345"],
            "ApplicationIdentifierPrefix": ["OLDPREFIX1"],
            "Entitlements": {"application-identifier": "OLDPREFIX1." + release.BUNDLE_ID},
            "ExpirationDate": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1),
            "UUID": "12345678-1234-1234-1234-123456789abc",
        }

    def test_valid_store_profile_with_legacy_app_prefix(self):
        release.validate_profile(self.profile(), "ABCDE12345")

    def test_wrong_team_app_and_expired_profile(self):
        for field, value in [
            ("TeamIdentifier", ["OTHER12345"]),
            ("Entitlements", {"application-identifier": "OLDPREFIX1.com.other.app"}),
            ("ExpirationDate", datetime.datetime(2020, 1, 1)),
            ("UUID", "../../unexpected"),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                profile = self.profile()
                profile[field] = value
                release.validate_profile(profile, "ABCDE12345")

    def test_non_store_profiles(self):
        for extra in [{"ProvisionedDevices": ["device"]}, {"ProvisionsAllDevices": True},
                      {"Entitlements": {"application-identifier": "OLDPREFIX1." + release.BUNDLE_ID,
                                        "get-task-allow": True}}]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                release.validate_profile(self.profile() | extra, "ABCDE12345")

    def test_version_input(self):
        for version, build, valid in [("1.0.0", "1", True), ("1.2.3", "9999", True),
                                      ("1.0", "1", False), ("1.0.0", "0", False),
                                      ("1.0.0", "10000", False), ("1.0.0", "1\nEVIL=1", False)]:
            with self.subTest(version=version, build=build), patch.dict(os.environ, {
                "RELEASE_VERSION": version, "RELEASE_BUILD_NUMBER": build,
            }):
                if valid:
                    release.validate()
                else:
                    with self.assertRaises(ValueError):
                        release.validate()

    resume_error = ("2026-12-11 22:13:39.615 ERROR: [ContentDelivery.Uploader.ABCD] "
                    "Failed to create URL for 'CDUploaderStateInfoResumeFilePath'. "
                    "The file doesn’t exist. (4) The file doesn’t exist.\n")
    receipt = ("UPLOAD SUCCEEDED with no errors\n"
               "Delivery UUID: 12345678-1234-1234-1234-123456789abc\n"
               "No errors uploading archive at '/tmp/VolleySplice.ipa'.\n")
    rejection = ("2026-11-20 22:55:09.750 ERROR: [altool.test] "
                 "A required agreement is missing or has expired. (403) (12)\n")

    def run_upload(self, output, code=0):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {
            "ASC_KEY_ID": "ABCDE12345", "ASC_ISSUER_ID": "test-issuer", "ASC_PRIVATE_KEY_P8": "test-key",
        }), patch.object(release, "run", return_value=subprocess.CompletedProcess([], code, output)) as run, \
                patch("builtins.print") as log:
            release.upload(Path(folder))
            self.assertEqual(run.call_args.kwargs["stderr"], subprocess.STDOUT)
            log.assert_called_once_with(output, end="", flush=True)

    def test_confirmed_upload_with_missing_resume_file(self):
        self.run_upload(self.resume_error + self.receipt)

    def test_upload_fails_on_unconfirmed_or_unrelated_errors_even_with_zero_exit(self):
        for output in (self.rejection, self.resume_error, self.resume_error + self.rejection + self.receipt,
                       self.resume_error.replace("(4)", "(403)") + self.receipt):
            with self.subTest(output=output), self.assertRaisesRegex(ValueError, "App Store Connect upload failed"):
                self.run_upload(output)

    def test_nonzero_exit_always_fails_upload(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_upload(self.resume_error + self.receipt, code=1)


if __name__ == "__main__":
    unittest.main()
