"""Config loading must fail loudly on anything malformed.

Regression tests for the review findings: a config typo that silently falls
back to a default is the failure mode this module exists to prevent.
"""

from __future__ import annotations

import copy

import pytest
import yaml

from face_validation.config import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    CaptureConfig,
    ConfigError,
    DetectorConfig,
    Ramp,
    Trapezoid,
    VideoValidationConfig,
    load_config,
)


@pytest.fixture
def raw() -> dict:
    with DEFAULT_CONFIG_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def write_and_load(tmp_path, data: dict):
    path = tmp_path / "test.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path)


class TestDefaultConfigIsValid:
    def test_default_loads(self):
        cfg = load_config()
        assert cfg.detector is not None
        assert cfg.quality is not None

    def test_weights_are_all_known_components(self):
        from face_validation.config import KNOWN_WEIGHTS

        assert set(load_config().quality.weights) <= KNOWN_WEIGHTS

    def test_video_validation_pose_capture_loads(self):
        pose_capture = load_config().video_validation.pose_capture
        assert pose_capture.side_min_abs_yaw_deg > 0
        assert pose_capture.vertical_min_abs_pitch_deg > 0


class TestUnknownKeysRejected:
    def test_misspelled_detector_key_raises(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["detector"]["score_threhsold"] = 0.9
        del data["detector"]["score_threshold"]
        with pytest.raises(ConfigError, match="score_threhsold"):
            write_and_load(tmp_path, data)

    def test_misspelled_weight_raises(self, tmp_path, raw):
        """The one that matters most: a dropped weight silently reweights the
        whole score, and nothing downstream would notice."""
        data = copy.deepcopy(raw)
        data["quality"]["weights"]["sharpnes"] = data["quality"]["weights"].pop("sharpness")
        with pytest.raises(ConfigError, match="sharpnes"):
            write_and_load(tmp_path, data)

    def test_misspelled_illumination_mix_key_raises(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        mix = data["quality"]["illumination_mix"]
        mix["brightnes"] = mix.pop("brightness")
        with pytest.raises(ConfigError):
            write_and_load(tmp_path, data)

    def test_unknown_top_level_section_raises(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["enrolment"] = {"foo": 1}
        with pytest.raises(ConfigError, match="enrolment"):
            write_and_load(tmp_path, data)


class TestTypeStrictness:
    def test_quoted_boolean_is_rejected(self, tmp_path, raw):
        """`mirror: "false"` is truthy under bool() — it must not turn mirroring on."""
        data = copy.deepcopy(raw)
        data["capture"]["mirror"] = "false"
        with pytest.raises(ConfigError, match="mirror"):
            write_and_load(tmp_path, data)

    def test_scalar_providers_is_rejected(self, tmp_path, raw):
        """A bare string would become a list of single characters under list()."""
        data = copy.deepcopy(raw)
        data["detector"]["providers"] = "CPUExecutionProvider"
        with pytest.raises(ConfigError, match="providers"):
            write_and_load(tmp_path, data)

    def test_boolean_where_number_expected_is_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["gates"]["min_det_score"] = True
        with pytest.raises(ConfigError, match="min_det_score"):
            write_and_load(tmp_path, data)

    def test_string_number_is_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["gates"]["max_motion"] = "1.5"
        with pytest.raises(ConfigError, match="max_motion"):
            write_and_load(tmp_path, data)


class TestRangeValidation:
    def test_inverted_ramp_rejected(self):
        with pytest.raises(ConfigError, match="poor"):
            Ramp.from_dict({"poor": 200.0, "good": 40.0}, "test.ramp")

    def test_misordered_trapezoid_rejected(self):
        with pytest.raises(ConfigError, match="hard_low"):
            Trapezoid.from_dict(
                {"hard_low": 50, "low": 200, "high": 95, "hard_high": 170}, "test.trap"
            )

    def test_zero_centering_offset_rejected(self, tmp_path, raw):
        """Dividing by this in the scorer; zero would zero out every face."""
        data = copy.deepcopy(raw)
        data["quality"]["normalize"]["centering"]["max_offset"] = 0.0
        with pytest.raises(ConfigError, match="max_offset"):
            write_and_load(tmp_path, data)

    def test_inverted_brightness_gate_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["gates"]["brightness_min"] = 220.0
        with pytest.raises(ConfigError, match="brightness"):
            write_and_load(tmp_path, data)

    def test_negative_weight_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["weights"]["sharpness"] = -0.3
        with pytest.raises(ConfigError, match="sharpness"):
            write_and_load(tmp_path, data)

    def test_all_zero_weights_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["weights"] = dict.fromkeys(data["quality"]["weights"], 0.0)
        with pytest.raises(ConfigError, match="weights"):
            write_and_load(tmp_path, data)

    def test_illumination_mix_must_sum_to_one(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["quality"]["illumination_mix"] = {"brightness": 0.5, "contrast": 0.2}
        with pytest.raises(ConfigError, match="sum"):
            write_and_load(tmp_path, data)

    def test_out_of_range_score_threshold_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["detector"]["score_threshold"] = 1.5
        with pytest.raises(ConfigError, match="score_threshold"):
            write_and_load(tmp_path, data)

    def test_negative_pose_capture_threshold_rejected(self):
        with pytest.raises(ConfigError, match="side_min_abs_yaw_deg"):
            VideoValidationConfig.from_dict(
                {
                    "pose_capture": {
                        "side_min_abs_yaw_deg": -1.0,
                        "side_min_nose_offset_ratio": 0.08,
                        "vertical_min_abs_pitch_deg": 20.0,
                    }
                }
            )


class TestDetSizeStrideAlignment:
    def test_non_multiple_of_32_rejected(self):
        """SCRFD anchor grids are input/stride; a ragged size mispairs every
        prediction after the first feature-map row."""
        with pytest.raises(ConfigError, match="multiple of 32"):
            DetectorConfig.from_dict({"model_path": "m.onnx", "det_size": [641, 640]})

    def test_multiple_of_32_accepted(self):
        cfg = DetectorConfig.from_dict({"model_path": "m.onnx", "det_size": [320, 640]})
        assert cfg.det_size == (320, 640)

    def test_non_integer_det_size_rejected(self):
        with pytest.raises(ConfigError, match="det_size"):
            DetectorConfig.from_dict({"model_path": "m.onnx", "det_size": [640.0, 640.0]})


class TestPathResolution:
    def test_relative_paths_resolve_against_project_root_not_config_location(self, tmp_path, raw):
        """A config kept outside the repo must still find ./models/."""
        data = copy.deepcopy(raw)
        cfg = write_and_load(tmp_path, data)
        assert cfg.resolve_path("models/det_500m.onnx") == PROJECT_ROOT / "models" / "det_500m.onnx"

    def test_absolute_paths_pass_through(self, tmp_path, raw):
        cfg = write_and_load(tmp_path, copy.deepcopy(raw))
        absolute = tmp_path / "elsewhere.onnx"
        assert cfg.resolve_path(str(absolute)) == absolute

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nope.yaml")


class TestGuideValidation:
    def test_fill_min_not_below_fill_max_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["guide"]["fill_min"] = 1.2
        data["guide"]["fill_max"] = 1.0
        with pytest.raises(ConfigError, match="fill_min"):
            write_and_load(tmp_path, data)

    def test_zero_radius_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["guide"]["radius_x"] = 0.0
        with pytest.raises(ConfigError, match="radius"):
            write_and_load(tmp_path, data)

    def test_center_out_of_frame_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data["guide"]["center_x"] = 1.4
        with pytest.raises(ConfigError, match="center_x"):
            write_and_load(tmp_path, data)

    def test_fill_max_above_one_is_allowed(self, tmp_path, raw):
        """A face may be slightly larger than the guide's inner diameter."""
        data = copy.deepcopy(raw)
        data["guide"]["fill_max"] = 1.1
        cfg = write_and_load(tmp_path, data)
        assert cfg.guide.fill_max == pytest.approx(1.1)


class TestEmbedValidation:
    def test_margin_above_two_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data.setdefault("embed", {})["match_min_margin"] = 3.0
        with pytest.raises(ConfigError, match="match_min_margin"):
            write_and_load(tmp_path, data)

    def test_blank_model_path_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data.setdefault("embed", {})["model_path"] = ""
        with pytest.raises(ConfigError, match="model_path"):
            write_and_load(tmp_path, data)

    def test_similarity_out_of_range_rejected(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data.setdefault("embed", {})["match_min_similarity"] = 1.5
        with pytest.raises(ConfigError, match="match_min_similarity"):
            write_and_load(tmp_path, data)

    def test_defaults_when_absent(self, tmp_path, raw):
        data = copy.deepcopy(raw)
        data.pop("embed", None)
        cfg = write_and_load(tmp_path, data)
        assert cfg.embed.model_name == "w600k_mbf"
        assert cfg.embed.model_path == "models/w600k_mbf.onnx"


class TestCaptureValidation:
    def test_bad_fourcc_length_rejected(self):
        with pytest.raises(ConfigError, match="fourcc"):
            CaptureConfig.from_dict({"fourcc": "MJP"})

    def test_negative_camera_index_rejected(self):
        with pytest.raises(ConfigError, match="webcam_index"):
            CaptureConfig.from_dict({"webcam_index": -1})

    def test_empty_capture_section_uses_defaults(self):
        cfg = CaptureConfig.from_dict({})
        assert cfg.width == 1280 and cfg.mirror is True
