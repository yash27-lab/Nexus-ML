use ndarray::array;
use nexus_ml::metrics::{classification_accuracy, predict_classes};
use nexus_ml::Tensor;

#[test]
fn binary_accuracy_rejects_mismatched_dimensions() {
    let x = Tensor::new(array![[1.0, 2.0]].into_dyn(), false);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nexus_ml::metrics::binary_accuracy(&x, &array![true, true].into_dyn())
    }));
    assert!(result.is_err());
}

#[test]
fn confusion_matrix_empty_batch() {
    let x = Tensor::new(ndarray::ArrayD::zeros(vec![0, 3]), false);
    assert_eq!(
        nexus_ml::metrics::confusion_matrix(&x, &[]),
        ndarray::Array2::<usize>::zeros((3, 3))
    );
}

#[test]
fn top_k_full_class_count_is_perfect() {
    let x = Tensor::new(array![[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]].into_dyn(), false);
    assert_eq!(nexus_ml::metrics::top_k_accuracy(&x, &[0, 2], 3), 1.0);
}

#[test]
fn binary_accuracy_measures_mixed_predictions() {
    let x = Tensor::new(array![-1.0, 0.0, 2.0, -2.0].into_dyn(), false);
    assert_eq!(
        nexus_ml::metrics::binary_accuracy(&x, &array![false, true, false, false].into_dyn()),
        0.75
    );
}

#[test]
fn binary_predictions_use_zero_threshold() {
    let x = Tensor::new(array![[-1000.0, 0.0, 1000.0]].into_dyn(), false);
    assert_eq!(
        nexus_ml::metrics::predict_binary(&x),
        array![[false, true, true]].into_dyn()
    );
}

#[test]
fn top_k_accuracy_resolves_ties_by_index() {
    let logits = Tensor::new(array![[2.0, 2.0, 1.0], [1.0, 3.0, 2.0]].into_dyn(), false);
    assert_eq!(nexus_ml::metrics::top_k_accuracy(&logits, &[1, 2], 1), 0.0);
    assert_eq!(nexus_ml::metrics::top_k_accuracy(&logits, &[1, 2], 2), 1.0);
}

#[test]
fn confusion_matrix_counts_errors_by_actual_class() {
    let logits = Tensor::new(array![[2.0, 1.0], [1.0, 2.0], [2.0, 1.0]].into_dyn(), false);
    assert_eq!(
        nexus_ml::metrics::confusion_matrix(&logits, &[0, 0, 1]),
        array![[1, 1], [1, 0]]
    );
}

#[test]
fn accuracy_uses_logits_and_breaks_ties_by_first_class() {
    let logits = Tensor::new(array![[2.0, 2.0, -1.0], [-1.0, -2.0, 3.0]].into_dyn(), true);
    assert_eq!(predict_classes(&logits), vec![0, 2]);
    assert_eq!(classification_accuracy(&logits, &[0, 1]), 0.5);
    assert!(logits.grad().is_none());
}

#[test]
#[should_panic(expected = "class index out of range")]
fn accuracy_rejects_invalid_class() {
    let logits = Tensor::new(array![[1.0, 2.0]].into_dyn(), false);
    classification_accuracy(&logits, &[2]);
}

#[test]
#[should_panic(expected = "logits must be finite")]
fn prediction_rejects_nan() {
    let logits = Tensor::new(array![[f32::NAN, 2.0]].into_dyn(), false);
    predict_classes(&logits);
}
