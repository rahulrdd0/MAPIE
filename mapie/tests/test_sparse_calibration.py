"""Regression tests for sparse array-split calibration bins."""

import numpy as np

from mapie.metrics.calibration import (
    expected_calibration_error,
    top_label_ece,
)


class TestSparseArraySplitECE:
    def test_single_observation(self) -> None:
        score = expected_calibration_error(
            np.array([1]), np.array([0.75]), split_strategy="array split"
        )
        np.testing.assert_allclose(score, 0.25)

    def test_tied_scores(self) -> None:
        # The two 0.75 scores share a bin; the 0.25 score is separate.
        scores = np.array([0.75, 0.25, 0.75])
        correct = np.array([1, 1, 0])
        score = expected_calibration_error(
            correct, scores, num_bins=5, split_strategy="array split"
        )
        np.testing.assert_allclose(score, 5 / 12)

    def test_confidence_ece(self) -> None:
        probabilities = np.array([[0.75, 0.25], [0.25, 0.75]])
        score = expected_calibration_error(
            np.array([1, 1]), probabilities, split_strategy="array split"
        )
        np.testing.assert_allclose(score, 0.25)

    def test_classwise_ece(self) -> None:
        probabilities = np.array([[0.75, 0.25], [0.25, 0.75]])
        score = expected_calibration_error(
            np.array([1, 1]),
            probabilities,
            split_strategy="array split",
            classwise=True,
            class_labels=np.array([0, 1]),
        )
        np.testing.assert_allclose(score, 0.25)

    def test_previously_valid_bin_count(self) -> None:
        score = expected_calibration_error(
            np.array([1]),
            np.array([0.75]),
            num_bins=2,
            split_strategy="array split",
        )
        np.testing.assert_allclose(score, 0.25)


class TestSparseArraySplitTopLabelECE:
    def test_sparse_predicted_label(self) -> None:
        # The full sample has five rows, but only one predicts class 0.
        y_true = np.array([0, 1, 1, 0, 1])
        probabilities = np.array([[0.75, 0.25]] + [[0.25, 0.75]] * 4)
        score = top_label_ece(
            y_true, probabilities, num_bins=3, split_strategy="array split"
        )
        # The group errors are 0.25 and 0.0, respectively.
        np.testing.assert_allclose(score, 0.125)

    def test_sparse_predicted_label_separate_scores(self) -> None:
        y_true = np.array([0, 1, 1, 0, 1])
        predicted = np.array([0, 1, 1, 1, 1])
        confidence = np.full(5, 0.75)
        score = top_label_ece(
            y_true,
            confidence,
            y_score_arg=predicted,
            num_bins=3,
            split_strategy="array split",
        )
        np.testing.assert_allclose(score, 0.125)
