use ndarray::array;
use nexus_ml::optim::{AdamW, Optimizer, SGD};
use nexus_ml::Tensor;

#[test]
fn invalid_decay_does_not_change_optimizer() {
    let mut opt = AdamW::new(vec![], 0.1);
    let original = opt.weight_decay();
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| opt.set_weight_decay(-1.0)));
    assert!(result.is_err());
    assert_eq!(opt.weight_decay(), original);
}

#[test]
fn value_clipping_rejects_nonfinite_without_partial_update() {
    let a = parameter(1.0);
    let b = parameter(1.0);
    a.scale(3.0).backward();
    b.scale(f32::INFINITY).backward();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nexus_ml::optim::clip_grad_value(&[a.clone(), b], 1.0)
    }));
    assert!(result.is_err());
    assert_eq!(a.grad().unwrap()[[0]], 3.0);
}

#[test]
fn gradient_norm_handles_large_finite_values() {
    let x = parameter(1.0);
    x.scale(f32::MAX).backward();
    assert_eq!(
        nexus_ml::optim::grad_norm(std::slice::from_ref(&x)),
        f64::from(f32::MAX)
    );
}

#[test]
fn adamw_custom_decay_controls_zero_gradient_update() {
    let x = parameter(2.0);
    let mut opt = AdamW::new(vec![x.clone()], 0.1);
    opt.set_weight_decay(0.5);
    assert_eq!(opt.weight_decay(), 0.5);
    x.scale(0.0).backward();
    opt.step();
    close(x.data()[[0]], 1.9);
}

#[test]
fn gradient_value_clipping_preserves_sign() {
    let x = Tensor::new(array![1.0, 1.0, 1.0].into_dyn(), true);
    x.backward_with_grad(array![-3.0, 0.5, 4.0].into_dyn());
    nexus_ml::optim::clip_grad_value(std::slice::from_ref(&x), 2.0);
    assert_eq!(x.grad().unwrap(), array![-2.0, 0.5, 2.0].into_dyn());
}

#[test]
fn gradient_norm_deduplicates_and_skips_missing() {
    let a = parameter(1.0);
    let b = parameter(1.0);
    a.scale(3.0).backward();
    assert_eq!(nexus_ml::optim::grad_norm(&[a.clone(), a, b]), 3.0);
}

#[test]
fn zero_clip_limit() {
    let x = parameter(1.0);
    x.scale(5.0).backward();
    assert_eq!(
        nexus_ml::optim::clip_grad_norm(std::slice::from_ref(&x), 0.0),
        5.0
    );
    assert_eq!(x.grad().unwrap()[[0]], 0.0);
}

#[test]
fn sgd_rate_schedule_controls_following_steps() {
    let x = parameter(2.0);
    let mut opt = SGD::new(vec![x.clone()], 0.1);
    x.scale(2.0).backward();
    opt.step();
    opt.set_learning_rate(0.05);
    assert_eq!(opt.learning_rate(), 0.05);
    opt.step();
    close(x.data()[[0]], 1.7);
}

#[test]
fn adamw_rate_change_retains_optimizer_state() {
    let x = parameter(2.0);
    let mut opt = AdamW::new(vec![x.clone()], 0.1);
    x.scale(2.0).backward();
    opt.step();
    opt.zero_grad();
    x.scale(-1.0).backward();
    opt.set_learning_rate(0.05);
    assert_eq!(opt.learning_rate(), 0.05);
    opt.step();
    // The accumulated positive first moment still lowers the parameter.
    assert!(x.data()[[0]] < 1.898);
}

#[test]
#[should_panic(expected = "learning rate must be finite and nonnegative")]
fn invalid_learning_rate_is_rejected() {
    SGD::new(vec![], f32::NAN);
}

#[test]
fn clipping_respects_global_norm_and_shared_parameters() {
    let a = parameter(1.0);
    let b = parameter(1.0);
    a.scale(3.0).backward();
    b.scale(4.0).backward();
    let norm = nexus_ml::optim::clip_grad_norm(&[a.clone(), a.clone(), b.clone()], 2.5);
    assert_eq!(norm, 5.0);
    close(a.grad().unwrap()[[0]], 1.5);
    close(b.grad().unwrap()[[0]], 2.0);
    assert_eq!(nexus_ml::optim::clip_grad_norm(&[a.clone(), b], 5.0), 2.5);
    close(a.grad().unwrap()[[0]], 1.5);
}

#[test]
fn clipping_nonfinite_gradients_leaves_finite_gradients_untouched() {
    let a = parameter(1.0);
    let b = parameter(1.0);
    a.scale(3.0).backward();
    b.scale(f32::INFINITY).backward();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nexus_ml::optim::clip_grad_norm(&[a.clone(), b], 1.0);
    }));
    assert!(result.is_err());
    assert_eq!(a.grad().unwrap()[[0]], 3.0);
}

#[test]
fn sgd_shared_parameter_is_updated_once() {
    let x = parameter(2.0);
    let independent = parameter(2.0);
    x.square().backward();
    independent.square().backward();
    SGD::new(vec![x.clone(), x.clone(), independent.clone()], 0.1).step();
    close(x.data()[[0]], 1.6);
    close(independent.data()[[0]], 1.6);
}

#[test]
fn adamw_shared_parameter_is_updated_once() {
    let x = parameter(2.0);
    x.square().backward();
    AdamW::new(vec![x.clone(), x.clone()], 0.1).step();
    close(x.data()[[0]], 1.898);
}

#[test]
fn adamw_delayed_parameter_uses_first_step_bias_correction() {
    let early = parameter(1.0);
    let late = parameter(2.0);
    let mut opt = AdamW::new(vec![early.clone(), late.clone()], 0.1);
    for _ in 0..5 {
        opt.zero_grad();
        early.square().backward();
        opt.step();
    }
    opt.zero_grad();
    late.square().backward();
    opt.step();
    close(late.data()[[0]], 1.898);
}

#[test]
fn adam_multi_step() {
    let x = parameter(2.0);
    let mut o = AdamW::new(vec![x.clone()], 0.01);
    for _ in 0..20 {
        o.zero_grad();
        x.mul(&x).backward();
        o.step();
    }
    let v = x.data()[[0]];
    assert!(v.is_finite() && v < 2.0 && v > 0.0);
}

#[test]
fn adam_zero_gradient() {
    let x = parameter(2.0);
    let zero = Tensor::new(array![0.0].into_dyn(), false);
    x.mul(&zero).backward();
    AdamW::new(vec![x.clone()], 0.1).step();
    close(x.data()[[0]], 1.998);
}

#[test]
fn adam_shape() {
    let x = Tensor::new(array![1.0, 2.0, 3.0].into_dyn(), true);
    x.sum().backward();
    AdamW::new(vec![x.clone()], 0.1).step();
    assert_eq!(x.data().shape(), &[3]);
    assert!(x.data().iter().all(|v| v.is_finite()));
}

#[test]
fn adam_negative() {
    let x = parameter(-2.0);
    x.mul(&x).backward();
    AdamW::new(vec![x.clone()], 0.1).step();
    close(x.data()[[0]], -1.898);
}

#[test]
fn adam_zero_grad() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    let mut o = AdamW::new(vec![x.clone()], 0.1);
    o.zero_grad();
    o.step();
    assert!(x.grad().is_none());
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn adam_first_step() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    AdamW::new(vec![x.clone()], 0.1).step();
    close(x.data()[[0]], 1.898);
}

#[test]
fn adam_zero_rate() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    AdamW::new(vec![x.clone()], 0.0).step();
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn adam_no_gradient() {
    let x = parameter(2.0);
    AdamW::new(vec![x.clone()], 0.1).step();
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn adam_empty() {
    let mut o = AdamW::new(vec![], 0.1);
    o.step();
    o.zero_grad();
}

#[test]
fn sgd_unregistered() {
    let x = parameter(2.0);
    let y = parameter(3.0);
    x.mul(&y).backward();
    SGD::new(vec![x], 0.1).step();
    assert_eq!(y.data()[[0]], 3.0);
}

#[test]
fn sgd_shape() {
    let x = Tensor::new(array![[1.0, 2.0], [3.0, 4.0]].into_dyn(), true);
    x.sum().backward();
    SGD::new(vec![x.clone()], 0.1).step();
    assert_eq!(x.data().shape(), &[2, 2]);
    close(x.data()[[1, 1]], 3.9);
}

#[test]
fn sgd_zero_grad() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    let mut o = SGD::new(vec![x.clone()], 0.1);
    o.zero_grad();
    assert!(x.grad().is_none());
    o.step();
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn sgd_retains_gradient() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    SGD::new(vec![x.clone()], 0.1).step();
    assert_eq!(x.grad().unwrap()[[0]], 4.0);
}

#[test]
fn sgd_negative() {
    let x = parameter(-2.0);
    x.mul(&x).backward();
    SGD::new(vec![x.clone()], 0.1).step();
    close(x.data()[[0]], -1.6);
}

#[test]
fn sgd_positive() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    SGD::new(vec![x.clone()], 0.1).step();
    close(x.data()[[0]], 1.6);
}

#[test]
fn sgd_zero_rate() {
    let x = parameter(2.0);
    x.mul(&x).backward();
    SGD::new(vec![x.clone()], 0.0).step();
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn sgd_no_gradient() {
    let x = parameter(2.0);
    SGD::new(vec![x.clone()], 0.1).step();
    assert_eq!(x.data()[[0]], 2.0);
}

#[test]
fn sgd_empty() {
    let mut o = SGD::new(vec![], 0.1);
    o.step();
    o.zero_grad();
}

fn parameter(value: f32) -> Tensor {
    Tensor::new(array![value].into_dyn(), true)
}

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
}
