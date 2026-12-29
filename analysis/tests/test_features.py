from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from analysis.config import (
    AUDIO_NORMALIZED_FEATURE_VERSION,
    FEATURE_VERSION,
    NOISE_NORMALIZED_AUDIO_FEATURE_SET,
    FeatureConfig,
    feature_version_for_config,
)
from analysis.features import (
    NVDEC_VIDEO_DECODER,
    OPENCV_VIDEO_DECODER,
    FeatureSequence,
    VideoMetadata,
    _cache_key,
    _frame_features,
    _sampled_frame_indexes,
    cached_features,
    contextualize,
    extract_features,
    visual_rows,
    feature_names,
    percentile_rank_values,
    probe_video,
)


try:
    import cv2
except Exception:  # dependency test must also tolerate binary/ABI import failures
    cv2 = None


class CacheIntegrityTests(unittest.TestCase):
    def test_nvdec_metadata_probe_does_not_open_an_opencv_decoder(self) -> None:
        probed = {
            "width": 1920,
            "height": 1080,
            "fps": 60.0,
            "frame_count": 600,
            "duration": 10.1,
            "has_audio": True,
        }

        with (
            patch("analysis.features._ffprobe_info", return_value=probed),
            patch(
                "analysis.features._cv2",
                side_effect=AssertionError("NVDEC metadata must not open OpenCV"),
            ),
        ):
            metadata = probe_video("source.mp4", video_decoder=NVDEC_VIDEO_DECODER)

        self.assertEqual(metadata.frame_count, 600)
        self.assertEqual(metadata.duration, 10.0)

    def test_nvdec_uses_distinct_versioned_cache_identity(self) -> None:
        config = FeatureConfig()

        opencv = _cache_key(
            Path("/tmp/source.mp4"),
            config,
            None,
            "a" * 64,
            OPENCV_VIDEO_DECODER,
        )
        nvdec = _cache_key(
            Path("/tmp/source.mp4"),
            config,
            None,
            "a" * 64,
            NVDEC_VIDEO_DECODER,
        )

        self.assertNotEqual(opencv, nvdec)

    def test_nvdec_sampling_indexes_match_historical_nearest_frame_rule(self) -> None:
        metadata = VideoMetadata(2.0, 1920, 1080, 60.0, 120, True)

        indexes = _sampled_frame_indexes(metadata, 2.0)

        self.assertEqual(indexes, [0, 30, 60, 90])

    def test_audio_feature_set_is_opt_in_and_round_trips(self) -> None:
        legacy = FeatureConfig()
        enhanced = FeatureConfig(
            audio_feature_set=NOISE_NORMALIZED_AUDIO_FEATURE_SET
        )

        self.assertNotIn("audio_feature_set", legacy.to_dict())
        self.assertEqual(
            FeatureConfig.from_dict(legacy.to_dict()).audio_feature_set, "legacy-v2"
        )
        self.assertEqual(FeatureConfig.from_dict(enhanced.to_dict()), enhanced)
        self.assertEqual(feature_version_for_config(legacy), FEATURE_VERSION)
        self.assertEqual(
            feature_version_for_config(enhanced), AUDIO_NORMALIZED_FEATURE_VERSION
        )
        self.assertNotEqual(
            _cache_key(Path("/tmp/source.mp4"), legacy, None, "a" * 64),
            _cache_key(Path("/tmp/source.mp4"), enhanced, None, "a" * 64),
        )

        with self.assertRaisesRegex(ValueError, "require use_audio"):
            FeatureConfig(
                use_audio=False,
                audio_feature_set=NOISE_NORMALIZED_AUDIO_FEATURE_SET,
            ).validate()
        with self.assertRaisesRegex(ValueError, "at least a 16000 Hz"):
            FeatureConfig(
                audio_sample_rate=8000,
                audio_feature_set=NOISE_NORMALIZED_AUDIO_FEATURE_SET,
            ).validate()

    def test_old_feature_config_defaults_to_raw_sequence_values(self) -> None:
        legacy = FeatureConfig().to_dict()
        legacy.pop("sequence_normalization")

        loaded = FeatureConfig.from_dict(legacy)

        self.assertEqual(loaded.sequence_normalization, "none")

    def test_percentile_rank_uses_average_ranks_for_ties(self) -> None:
        values = np.asarray(
            [[0.0, 7.0], [0.0, 7.0], [2.0, 7.0], [4.0, 7.0]],
            dtype=np.float32,
        )

        ranked = percentile_rank_values(values)

        np.testing.assert_allclose(
            ranked[:, 0],
            np.asarray([1 / 6, 1 / 6, 2 / 3, 1.0], dtype=np.float32),
            rtol=0.0,
            atol=1e-7,
        )
        np.testing.assert_array_equal(ranked[:, 1], np.full(4, 0.5, dtype=np.float32))

    def test_contextualize_records_sequence_normalization_in_values(self) -> None:
        sequence = FeatureSequence(
            times=np.asarray([0.0, 1.0, 2.0], dtype=np.float64),
            values=np.asarray([[10.0], [30.0], [20.0]], dtype=np.float32),
            names=("motion",),
            metadata=VideoMetadata(3.0, 1280, 720, 30.0, 90, False),
        )
        config = FeatureConfig(
            use_optical_flow=False,
            context_offsets_seconds=(0.0,),
            sequence_normalization="percentile-rank",
        )

        values, names = contextualize(sequence, config)

        np.testing.assert_array_equal(
            values[:, 0],
            np.asarray([0.0, 1.0, 0.5], dtype=np.float32),
        )
        self.assertEqual(names, ("t+0s/motion",))

    def test_same_size_same_mtime_content_change_invalidates_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="volleycut-cache-integrity-") as directory:
            root = Path(directory)
            video = root / "source.bin"
            cache_dir = root / "cache"
            video.write_bytes(b"first")
            original_stat = video.stat()
            config = FeatureConfig(use_optical_flow=False, context_offsets_seconds=(0.0,))
            metadata = VideoMetadata(1.0, 1280, 720, 30.0, 30, False)

            def sequence(value: float) -> FeatureSequence:
                return FeatureSequence(
                    times=np.asarray([0.0], dtype=np.float64),
                    values=np.full((1, len(feature_names(config))), value, dtype=np.float32),
                    names=feature_names(config),
                    metadata=metadata,
                )

            with patch("analysis.features.extract_features", return_value=sequence(1.0)):
                first = cached_features("source", video, config, None, cache_dir)
            video.write_bytes(b"other")
            os.utime(video, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            with patch("analysis.features.extract_features", return_value=sequence(2.0)) as extractor:
                second = cached_features("source", video, config, None, cache_dir)

            extractor.assert_called_once()
            self.assertEqual(len(list(cache_dir.glob("*.npz"))), 2)
            self.assertEqual(float(first.values[0, 0]), 1.0)
            self.assertEqual(float(second.values[0, 0]), 2.0)

    def test_decoder_change_cannot_reuse_an_opencv_cache(self) -> None:
        with tempfile.TemporaryDirectory(prefix="volleycut-cache-decoder-") as directory:
            root = Path(directory)
            video = root / "source.bin"
            cache_dir = root / "cache"
            video.write_bytes(b"video")
            config = FeatureConfig(use_optical_flow=False, context_offsets_seconds=(0.0,))
            sequence = FeatureSequence(
                times=np.asarray([0.0], dtype=np.float64),
                values=np.ones((1, len(feature_names(config))), dtype=np.float32),
                names=feature_names(config),
                metadata=VideoMetadata(1.0, 1280, 720, 30.0, 30, False),
            )

            with patch("analysis.features.extract_features", return_value=sequence):
                cached_features(
                    "source",
                    video,
                    config,
                    None,
                    cache_dir,
                    video_decoder=OPENCV_VIDEO_DECODER,
                )
            with patch("analysis.features.extract_features", return_value=sequence) as extractor:
                cached_features(
                    "source",
                    video,
                    config,
                    None,
                    cache_dir,
                    video_decoder=NVDEC_VIDEO_DECODER,
                )

            extractor.assert_called_once()
            self.assertEqual(len(list(cache_dir.glob("*.npz"))), 2)


@unittest.skipUnless(cv2 is not None, "OpenCV is not available to the test interpreter")
class RealFeatureExtractionTests(unittest.TestCase):
    def test_default_visual_rows_match_sequential_motion_and_keep_source_keys(self):
        config = FeatureConfig(resize_width=64, resize_height=36)
        frames = np.random.default_rng(25).integers(256, size=(7, 96, 160, 3), dtype=np.uint8)
        keys = [0, 4, 7, 15, 16, 20, 26]
        rows = visual_rows(zip(keys, frames), config, encode=lambda k, frame: (k, int(frame[0, 0, 0])))
        previous = None
        for (key, values, extra), expected_key, frame in zip(rows, keys, frames, strict=True):
            expected, previous = _frame_features(frame, previous, config)
            self.assertEqual(key, expected_key)
            self.assertEqual(extra, (key, frame[0, 0, 0]))
            self.assertEqual(values.tobytes(), expected.tobytes())

    def make_video(self, path: Path) -> None:
        assert cv2 is not None
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"MJPG"),
            8.0,
            (160, 96),
        )
        if not writer.isOpened():
            self.skipTest("OpenCV MJPG VideoWriter is unavailable")
        try:
            for index in range(8):
                frame = np.zeros((96, 160, 3), dtype=np.uint8)
                frame[:, :, 1] = 35
                cv2.rectangle(frame, (10 + 12 * index, 30), (34 + 12 * index, 60), (255, 255, 255), -1)
                writer.write(frame)
        finally:
            writer.release()

    def test_real_extraction_valid_cache_hit_and_invalid_cache_recovery(self) -> None:
        with tempfile.TemporaryDirectory(prefix="volleycut-feature-test-") as directory:
            root = Path(directory)
            video = root / "moving-box.avi"
            cache_dir = root / "cache"
            self.make_video(video)
            config = FeatureConfig(
                analysis_fps=4.0,
                resize_width=64,
                resize_height=36,
                grid_size=2,
                use_optical_flow=False,
                context_offsets_seconds=(0.0,),
            )

            extracted = extract_features(video, config, roi=(0.05, 0.05, 0.9, 0.9))

            self.assertEqual(extracted.names, feature_names(config))
            self.assertEqual(extracted.values.shape, (len(extracted.times), len(extracted.names)))
            self.assertGreaterEqual(len(extracted.times), 3)
            self.assertTrue(np.all(np.diff(extracted.times) > 0))
            self.assertTrue(np.isfinite(extracted.values).all())
            self.assertEqual(extracted.metadata.width, 160)
            self.assertEqual(extracted.metadata.height, 96)
            self.assertAlmostEqual(extracted.metadata.fps, 8.0, places=1)

            cached = cached_features(
                "moving-box",
                video,
                config,
                (0.05, 0.05, 0.9, 0.9),
                cache_dir,
            )
            cache_files = list(cache_dir.glob("*.npz"))
            self.assertEqual(len(cache_files), 1)
            cache_path = cache_files[0]
            with patch(
                "analysis.features.extract_features",
                side_effect=AssertionError("valid cache should avoid extraction"),
            ):
                cache_hit = cached_features(
                    "moving-box",
                    video,
                    config,
                    (0.05, 0.05, 0.9, 0.9),
                    cache_dir,
                )
            np.testing.assert_array_equal(cache_hit.times, cached.times)
            np.testing.assert_array_equal(cache_hit.values, cached.values)

            np.savez_compressed(
                cache_path,
                times=cached.times[::-1],
                values=cached.values[::-1],
                names=np.asarray(cached.names),
                metadata_json=json.dumps(asdict(cached.metadata), sort_keys=True),
            )
            with patch("analysis.features.extract_features", wraps=extract_features) as extractor:
                repaired = cached_features(
                    "moving-box",
                    video,
                    config,
                    (0.05, 0.05, 0.9, 0.9),
                    cache_dir,
                )
            extractor.assert_called_once()
            self.assertTrue(np.all(np.diff(repaired.times) > 0))
            self.assertTrue(np.isfinite(repaired.values).all())


if __name__ == "__main__":
    unittest.main()
