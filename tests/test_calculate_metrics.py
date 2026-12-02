import json
from types import SimpleNamespace

import numpy as np
import pytest

from faivor.calculate_metrics import MetricsCalculator

OUTPUT = "outcome"


def make_calculator(predictions, outcomes, metadata=None, inputs=None, output=OUTPUT):
    model_metadata = SimpleNamespace(
        output=output,
        metadata=metadata if metadata is not None else {},
        model_name="test-model",
    )
    expected = [{output: o} for o in outcomes]
    return MetricsCalculator(model_metadata, predictions, expected, inputs)


@pytest.fixture
def binary_data():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    probs = np.clip(0.3 * y + rng.uniform(0.05, 0.65, size=y.size), 0.01, 0.99)
    return probs.tolist(), y.tolist()


@pytest.fixture
def csv_and_column_metadata(tmp_path, binary_data):
    probs, _ = binary_data
    csv_path = tmp_path / "data.csv"
    rows = ["group;age"] + [f"{'a' if i % 2 else 'b'};{20 + i}" for i in range(len(probs))]
    csv_path.write_text("\n".join(rows), encoding="utf-8")

    column_metadata_path = tmp_path / "column_metadata.json"
    column_metadata_path.write_text(json.dumps({
        "columns": [
            {"name_csv": "group", "categorical": True},
            {"name_csv": "age", "categorical": False},
        ]
    }), encoding="utf-8")
    return csv_path, column_metadata_path


class TestPrepareData:
    def test_filters_invalid_samples(self):
        calc = make_calculator(
            predictions=[0.1, 0.2, 0.3, float("nan"), 0.5, "bad", 0.7],
            outcomes=[0, "x", 1, 1, "", 1, "1"],
        )
        calc.expected_outputs[0] = {"other": 0}
        y_true, y_pred, valid = calc.prepare_data()

        assert valid == [2, 6]
        np.testing.assert_array_equal(y_true, [1.0, 1.0])
        np.testing.assert_array_equal(y_pred, [0.3, 0.7])

    @pytest.mark.parametrize("predictions, outcomes", [([], []), ([0.1], [])])
    def test_empty_input_raises(self, predictions, outcomes):
        with pytest.raises(ValueError, match="cannot be empty"):
            make_calculator(predictions, outcomes).prepare_data()

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="same length"):
            make_calculator([0.1, 0.2], [1]).prepare_data()

    def test_no_valid_data_raises(self):
        with pytest.raises(ValueError, match="No valid numeric data"):
            make_calculator([0.1, 0.2], ["x", ""]).prepare_data()


class TestSensitiveValues:
    def test_returns_values_for_valid_indices(self):
        inputs = [{"sex": "f"}, {"sex": "m"}, {"sex": "f"}]
        calc = make_calculator([0.1] * 3, [0, 1, 0], {"sensitive_attribute": "sex"}, inputs)
        np.testing.assert_array_equal(calc.get_sensitive_values([0, 2]), ["f", "f"])

    def test_none_without_attribute_or_inputs(self):
        inputs = [{"sex": "f"}]
        assert make_calculator([0.1], [0], {}, inputs).get_sensitive_values([0]) is None
        assert make_calculator([0.1], [0], {"sensitive_attribute": "sex"}).get_sensitive_values([0]) is None

    def test_none_when_attribute_absent_from_inputs(self):
        calc = make_calculator([0.1], [0], {"sensitive_attribute": "sex"}, [{"age": 3}])
        assert calc.get_sensitive_values([0]) is None


def test_get_categorical_features_from_json(tmp_path):
    path = tmp_path / "cols.json"
    path.write_text(json.dumps({"columns": [
        {"name_csv": "a", "categorical": True},
        {"name_csv": "b", "name_model": "b_model", "categorical": True},
        {"name_csv": "c", "categorical": False},
        {"name_csv": "d"},
    ]}))
    calc = make_calculator([0.1], [0])
    assert calc.get_categorical_features_from_json(path) == ["a", "b_model"]


class TestComputeMetricsForCategory:
    @staticmethod
    def metric(function_name, regular_name, compute):
        return SimpleNamespace(function_name=function_name, regular_name=regular_name, compute=compute)

    def test_general_and_special_cases(self):
        calc = make_calculator([0.1], [0])
        y = np.array([0, 1])
        metrics = [
            self.metric("f", "sum", lambda t, p: float(np.sum(t + p))),
            self.metric("demographic_parity_ratio", "dpr", lambda t, p, s: 0.5),
            self.metric("feature_importance_ratio", "fir", lambda t, p, feature_importance: 2.0),
        ]
        out = {}
        calc._compute_metrics_for_category(metrics, "cat", y, y, out)
        assert out["cat.sum"] == 2.0
        assert out["cat.dpr"] == "Requires sensitive attributes (not computed)"
        assert out["cat.fir"] == "Requires feature importances (not computed)"

        out = {}
        calc._compute_metrics_for_category(
            metrics, "cat", y, y, out,
            sensitive_values=np.array(["a", "b"]), feature_importance={"x": 1},
        )
        assert out["cat.dpr"] == 0.5
        assert out["cat.fir"] == 2.0

    def test_metric_error_is_captured(self):
        def boom(t, p):
            raise RuntimeError("boom")

        out = {}
        make_calculator([0.1], [0])._compute_metrics_for_category(
            [self.metric("f", "bad", boom)], "cat", np.array([0]), np.array([0]), out
        )
        assert out["cat.bad"] == "Error: boom"


class TestPreprocessProbabilityValues:
    calc = make_calculator([0.1], [0])

    def test_valid_probabilities_unchanged(self):
        y = np.array([0.0, 0.5, 1.0])
        out, msg = self.calc.preprocess_probability_values(y)
        np.testing.assert_array_equal(out, y)
        assert msg == "No transformation needed"

    def test_logits_use_sigmoid(self):
        out, msg = self.calc.preprocess_probability_values(np.array([-3.0, 0.0, 3.0]))
        np.testing.assert_allclose(out, 1 / (1 + np.exp(-np.array([-3.0, 0.0, 3.0]))))
        assert "sigmoid" in msg

    def test_shifted_range_uses_min_max_scaling(self):
        out, msg = self.calc.preprocess_probability_values(np.array([0.5, 1.0, 1.5]))
        np.testing.assert_allclose(out, [0.0, 0.5, 1.0])
        assert "min-max" in msg

    def test_constant_out_of_range_is_clipped(self):
        out, msg = self.calc.preprocess_probability_values(np.array([1.5, 1.5]))
        np.testing.assert_array_equal(out, [1.0, 1.0])
        assert "clipping" in msg


def test_prepare_probability_data_drops_non_binary_labels():
    calc = make_calculator([0.2, 0.4, 0.9, 0.7], [0, 2, 1, 1])
    y_true, y_prob, valid, msg = calc.prepare_probability_data()
    np.testing.assert_array_equal(y_true, [0, 1, 1])
    np.testing.assert_array_equal(y_prob, [0.2, 0.9, 0.7])
    assert valid == [0, 2, 3]
    assert msg == "No transformation needed"


class TestCalculateMetrics:
    def test_classification_returns_all_categories(self, binary_data):
        probs, y = binary_data
        result = make_calculator(probs, y, {"model_type": "classification"}).calculate_metrics()
        prefixes = {k.split(".")[0] for k in result}
        assert {"discrimination", "overall_performance", "calibration"} <= prefixes

    def test_data_errors_are_wrapped(self):
        with pytest.raises(ValueError, match="Data preparation failed"):
            make_calculator([], []).calculate_metrics()


class TestThresholdMetrics:
    def test_contains_curves_and_per_threshold_series(self, binary_data):
        probs, y = binary_data
        result = make_calculator(probs, y).calculate_threshold_metrics()

        assert {"roc_curve", "pr_curve", "threshold_metrics", "calibration_curve",
                "violin_data", "probability_preprocessing"} <= set(result)
        assert 0.0 <= result["roc_curve"]["auc"] <= 1.0
        thresholds = result["threshold_metrics"]["thresholds"]
        assert len(thresholds) == 101
        for name, values in result["threshold_metrics"].items():
            assert len(values) == 101, name
        json.dumps(result)

    def test_probability_preprocessing_is_reported(self):
        result = make_calculator([-3.0, 3.0, -2.0, 2.0], [0, 1, 0, 1]).calculate_threshold_metrics()
        assert "sigmoid" in result["probability_preprocessing"]


class TestSubgroupMetrics:
    def test_metrics_per_subgroup_value(self, binary_data, csv_and_column_metadata):
        probs, y = binary_data
        csv_path, _ = csv_and_column_metadata
        calc = make_calculator(probs, y)
        result = calc.calculate_subgroup_metrics(csv_path, ["group", "missing"])

        assert set(result["group"]) == {"a", "b"}
        assert result["group"]["a"]["sample_size"] + result["group"]["b"]["sample_size"] == len(probs)
        assert result["missing"] == {"error": "Feature 'missing' not found in data"}


class TestAllMetrics:
    def test_classification_with_probabilities(self, binary_data, csv_and_column_metadata):
        probs, y = binary_data
        csv_path, column_path = csv_and_column_metadata
        result = make_calculator(probs, y).calculate_all_metrics_from_json(csv_path, column_path)

        assert result["model_info"] == {"name": "test-model", "type": "classification"}
        assert "overall" in result
        assert "roc_curve" in result["threshold_metrics"]
        assert set(result["subgroups"]) == {"group"}

    def test_hard_labels_skip_threshold_metrics(self, csv_and_column_metadata):
        csv_path, column_path = csv_and_column_metadata
        y = [0, 1] * 30
        result = make_calculator([float(v) for v in y], y).calculate_all_metrics_from_json(csv_path, column_path)
        assert "threshold_metrics" not in result

    def test_save_metrics_to_json(self, binary_data, csv_and_column_metadata, tmp_path):
        probs, y = binary_data
        csv_path, column_path = csv_and_column_metadata
        output = tmp_path / "nested" / "metrics.json"
        make_calculator(probs, y).save_metrics_to_json_from_metadata(output, csv_path, column_path)

        saved = json.loads(output.read_text(encoding="utf-8"))
        assert saved["model_info"]["name"] == "test-model"
        assert "overall" in saved
