use crate::Tensor;

/// Fraction of binary predictions matching boolean targets.
pub fn binary_accuracy(logits: &Tensor, targets: &ndarray::ArrayD<bool>) -> f32 {
    let predictions = predict_binary(logits);
    assert_eq!(
        predictions.shape(),
        targets.shape(),
        "binary accuracy shape mismatch"
    );
    assert!(
        !predictions.is_empty(),
        "binary accuracy requires nonempty inputs"
    );
    predictions
        .iter()
        .zip(targets.iter())
        .filter(|(p, t)| p == t)
        .count() as f32
        / predictions.len() as f32
}

/// Classify each finite binary logit using zero as the probability-0.5 threshold.
/// The output has the same shape as the input; ties are classified positive.
pub fn predict_binary(logits: &Tensor) -> ndarray::ArrayD<bool> {
    let data = logits.data();
    assert!(data.iter().all(|v| v.is_finite()), "logits must be finite");
    data.mapv(|v| v >= 0.0)
}

/// Fraction of labels among each row's k highest logits, with ties by class index.
pub fn top_k_accuracy(logits: &Tensor, labels: &[usize], k: usize) -> f32 {
    let data = logits
        .data()
        .into_dimensionality::<ndarray::Ix2>()
        .expect("prediction requires a logits matrix");
    assert!(k > 0 && k <= data.ncols(), "invalid top-k");
    assert!(
        !labels.is_empty() && labels.len() == data.nrows(),
        "one label required per row"
    );
    assert!(
        labels.iter().all(|&label| label < data.ncols()),
        "class index out of range"
    );
    assert!(data.iter().all(|v| v.is_finite()), "logits must be finite");
    let correct = data
        .outer_iter()
        .zip(labels)
        .filter(|(row, label)| {
            let value = row[**label];
            row.iter()
                .enumerate()
                .filter(|(i, v)| **v > value || (**v == value && *i < **label))
                .count()
                < k
        })
        .count();
    correct as f32 / labels.len() as f32
}

/// Count actual-class rows and predicted-class columns for each sample.
pub fn confusion_matrix(logits: &Tensor, labels: &[usize]) -> ndarray::Array2<usize> {
    let predictions = predict_classes(logits);
    let classes = logits.shape()[1];
    assert_eq!(
        predictions.len(),
        labels.len(),
        "one label required per row"
    );
    assert!(
        labels.iter().all(|&label| label < classes),
        "class index out of range"
    );
    let mut matrix = ndarray::Array2::zeros((classes, classes));
    for (&actual, predicted) in labels.iter().zip(predictions) {
        matrix[[actual, predicted]] += 1;
    }
    matrix
}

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
