import math

import numpy as np
import pytest

from segprod.metrics import ConfusionMatrix


def test_hand_computed_three_class_case():
    label = np.array([[0, 0, 1], [1, 2, 2]])
    pred = np.array([[0, 1, 1], [1, 2, 0]])
    cm = ConfusionMatrix(3)
    cm.update(pred, label)
    # class 0: TP 1, FP 1 (last pixel), FN 1 (second pixel) -> 1/3
    # class 1: TP 2, FP 1 (second pixel), FN 0           -> 2/3
    # class 2: TP 1, FP 0, FN 1 (last pixel)             -> 1/2
    np.testing.assert_allclose(cm.iou(), [1 / 3, 2 / 3, 1 / 2])
    assert cm.miou() == pytest.approx(0.5)
    assert cm.pixel_accuracy() == pytest.approx(4 / 6)


def test_perfect_prediction_is_one():
    label = np.array([0, 1, 2, 2, 1])
    cm = ConfusionMatrix(3)
    cm.update(label, label)
    assert cm.miou() == 1.0


def test_ignore_index_pixels_do_not_count():
    label = np.array([0, 255, 1, 255])
    pred = np.array([0, 1, 1, 0])
    cm = ConfusionMatrix(2)
    cm.update(pred, label)
    assert cm.mat.sum() == 2
    assert cm.miou() == 1.0


def test_class_absent_from_labels_and_preds_is_left_out():
    cm = ConfusionMatrix(3)
    cm.update(np.array([0, 1, 1]), np.array([0, 1, 0]))
    iou = cm.iou()
    assert math.isnan(iou[2])
    # class 0: TP 1, FN 1 -> 1/2; class 1: TP 1, FP 1 -> 1/2
    assert cm.miou() == pytest.approx(0.5)


def test_class_predicted_but_never_labelled_scores_zero():
    cm = ConfusionMatrix(3)
    cm.update(np.array([2, 1]), np.array([1, 1]))
    assert cm.iou()[2] == 0.0
    assert cm.miou() == pytest.approx((0.5 + 0.0) / 2)


def test_counts_are_summed_over_the_split_not_averaged_per_image():
    a_pred, a_label = np.array([1, 1, 1, 1]), np.array([1, 1, 1, 1])
    b_pred, b_label = np.array([0, 0]), np.array([1, 1])
    split = ConfusionMatrix(2)
    split.update(a_pred, a_label)
    split.update(b_pred, b_label)
    whole = ConfusionMatrix(2)
    whole.update(np.concatenate([a_pred, b_pred]), np.concatenate([a_label, b_label]))
    np.testing.assert_array_equal(split.mat, whole.mat)
    # class 1: TP 4, FN 2 -> 4/6; class 0: TP 0, FP 2 -> 0
    assert split.miou() == pytest.approx((4 / 6 + 0) / 2)


def test_out_of_range_values_raise():
    cm = ConfusionMatrix(2)
    with pytest.raises(ValueError):
        cm.update(np.array([2]), np.array([0]))
    with pytest.raises(ValueError):
        cm.update(np.array([0]), np.array([3]))
    with pytest.raises(ValueError):
        cm.update(np.array([0, 1]), np.array([0]))


def test_summary_names_classes():
    cm = ConfusionMatrix(2)
    cm.update(np.array([0, 1]), np.array([0, 1]))
    s = cm.summary(("bg", "fg"))
    assert s["iou"] == {"bg": 1.0, "fg": 1.0}
    assert s["miou"] == 1.0
