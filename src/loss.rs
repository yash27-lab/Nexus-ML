use crate::Tensor;
use ndarray::ArrayD;

/// Mean binary cross entropy from finite logits and targets in [0, 1].
/// Shapes must match exactly; targets are treated as constants.
pub fn binary_cross_entropy_with_logits(logits: &Tensor, targets: &Tensor) -> Tensor {
    assert_eq!(
        logits.shape(),
        targets.shape(),
        "binary loss shape mismatch"
    );
    assert!(logits.numel() > 0, "binary loss requires nonempty inputs");
    assert!(
        logits.data().iter().all(|v| v.is_finite()),
        "logits must be finite"
    );
    assert!(
        targets.data().iter().all(|v| (0.0..=1.0).contains(v)),
        "targets must be in [0, 1]"
    );
    let targets = targets.detach();
    let one = Tensor::new(ndarray::arr0(1.0).into_dyn(), false);
    // Avoid log(sigmoid(x)) and subtracting nearly equal large values.
    logits
        .scale(-1.0)
        .softplus()
        .mul(&targets)
        .add(&logits.softplus().mul(&one.sub(&targets)))
        .mean()
}

/// Mean negative log likelihood for a [batch, classes] matrix of finite logits.
/// Supply exactly one zero-based class index per row. No softmax is needed.
pub fn cross_entropy_loss(logits: &Tensor, labels: &[usize]) -> Tensor {
    let shape = logits.shape();
    assert!(
        shape.len() == 2 && shape[0] > 0 && shape[1] > 0,
        "cross_entropy_loss requires a nonempty logits matrix"
    );
    assert!(
        logits.data().iter().all(|v| v.is_finite()),
        "logits must be finite"
    );
    logits.log_softmax(1).gather_rows(labels).mean().scale(-1.0)
}

/// Mean Huber loss: quadratic near zero, linear beyond delta.
/// Targets broadcast and do not receive gradients. Delta must be positive.
pub fn huber_loss(predictions: &Tensor, targets: &Tensor, delta: f32) -> Tensor {
    assert!(
        delta.is_finite() && delta > 0.0,
        "Huber delta must be finite and positive"
    );
    predictions
        .sub(&targets.detach())
        .unary_with_grad(
            |x| {
                if x.abs() <= delta {
                    0.5 * x * x
                } else {
                    delta * (x.abs() - 0.5 * delta)
                }
            },
            |x, _| x.clamp(-delta, delta),
        )
        .mean()
}

/// Mean absolute error, with zero subgradient for exact matches.
///
/// Like MSE, the operation broadcasts targets and does not differentiate them.
pub fn l1_loss(predictions: &Tensor, targets: &Tensor) -> Tensor {
    predictions.sub(&targets.detach()).abs().mean()
}

/// Mean squared error over the broadcast prediction and target shapes.
///
/// Targets are treated as constants. Panics if the broadcast result is empty.
pub fn mse_loss(predictions: &Tensor, targets: &Tensor) -> Tensor {
    let pred_data = predictions.data();
    let target_data = targets.data();

    // (pred - target)^2
    let diff = &pred_data - &target_data;
    assert!(!diff.is_empty(), "mse_loss requires nonempty inputs");
    let squared_diff = &diff * &diff;

    // Mean over all elements
    let n_elements = squared_diff.len() as f32;
    let sum = squared_diff.sum();
    let mean_loss = sum / n_elements;

    let result_data = ndarray::Array::from_elem((1,), mean_loss).into_dyn();
    let requires_grad = predictions.node.borrow().requires_grad;

    let mut result_node = crate::autograd::Node::new(result_data, requires_grad);

    if requires_grad {
        let pred_clone = predictions.clone();
        let pred_shape = pred_data.shape().to_vec();

        result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
            if pred_clone.node.borrow().requires_grad {
                let upstream_grad = grad[[0]]; // scalar gradient from upstream
                                               // d(MSE)/d(pred) = 2 * (pred - target) / N
                let grad_pred = (&diff * (2.0 / n_elements)) * upstream_grad;
                let grad_pred = crate::autograd::reduce_grad_to_shape(grad_pred, &pred_shape);
                pred_clone.node.borrow_mut().add_grad(grad_pred);
            }
        }));
        result_node.parents = vec![predictions.clone()];
    }

    Tensor {
        node: std::rc::Rc::new(std::cell::RefCell::new(result_node)),
    }
}
