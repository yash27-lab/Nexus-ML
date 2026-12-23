use crate::Tensor;

/// Return the largest-logit class for each row, choosing the first class on ties.
/// Requires finite logits in a matrix with at least one class.
pub fn predict_classes(logits: &Tensor) -> Vec<usize> {
    let data = logits
        .data()
        .into_dimensionality::<ndarray::Ix2>()
        .expect("prediction requires a logits matrix");
    assert!(data.ncols() > 0, "prediction requires at least one class");
    assert!(data.iter().all(|v| v.is_finite()), "logits must be finite");
    data.outer_iter()
        .map(|row| {
            let mut best = 0;
            for (index, value) in row.iter().enumerate().skip(1) {
                if *value > row[best] {
                    best = index;
                }
            }
            best
        })
        .collect()
}

/// Fraction of correctly classified rows. Labels must be valid indices.
pub fn classification_accuracy(logits: &Tensor, labels: &[usize]) -> f32 {
    let predictions = predict_classes(logits);
    assert!(!labels.is_empty(), "accuracy requires at least one label");
    assert_eq!(
        predictions.len(),
        labels.len(),
        "one label required per row"
    );
    let classes = logits.shape()[1];
    assert!(
        labels.iter().all(|&label| label < classes),
        "class index out of range"
    );
    let correct = predictions
        .iter()
        .zip(labels)
        .filter(|(p, y)| p == y)
        .count();
    correct as f32 / labels.len() as f32
}
