use ndarray::array;
use nexus_ml::loss::{l1_loss, mse_loss};
use nexus_ml::Tensor;

#[test]
fn single_class_cross_entropy_is_zero() {
    let x = Tensor::new(array![[8.0], [-9.0]].into_dyn(), true);
    let loss = nexus_ml::loss::cross_entropy_loss(&x, &[0, 0]);
    assert_eq!(loss.data()[[0]], 0.0);
    loss.backward();
    assert_eq!(x.grad().unwrap(), array![[0.0], [0.0]].into_dyn());
}

#[test]
fn binary_soft_target_gradient() {
    let x = Tensor::new(array![0.0].into_dyn(), true);
    let target = Tensor::new(array![0.25].into_dyn(), true);
    nexus_ml::loss::binary_cross_entropy_with_logits(&x, &target).backward();
    assert_eq!(x.grad().unwrap()[[0]], 0.25);
    assert!(target.grad().is_none());
}

#[test]
fn cross_entropy_scaled_gradient() {
    let x = Tensor::new(array![[0.0, 0.0]].into_dyn(), true);
    nexus_ml::loss::cross_entropy_loss(&x, &[1])
        .scale(3.0)
        .backward();
    assert_eq!(x.grad().unwrap(), array![[1.5, -1.5]].into_dyn());
}

#[test]
fn huber_loss_caps_outlier_gradient() {
    let p = Tensor::new(array![-4.0, 0.5, 4.0].into_dyn(), true);
    let t = Tensor::new(ndarray::arr0(0.0).into_dyn(), false);
    let loss = nexus_ml::loss::huber_loss(&p, &t, 1.0);
    assert!((loss.data()[[0]] - 7.125 / 3.0).abs() < 1e-6);
    loss.backward();
    assert_eq!(
        p.grad().unwrap(),
        array![-1.0 / 3.0, 0.5 / 3.0, 1.0 / 3.0].into_dyn()
    );
}

#[test]
fn gradcheck_huber_loss() {
    let p = Tensor::new(array![-4.0, 0.5, 4.0].into_dyn(), true);
    let target = Tensor::new(ndarray::arr0(0.0).into_dyn(), false);
    nexus_ml::gradcheck::assert_grad_check("huber_loss", &[p], |x| {
        nexus_ml::loss::huber_loss(&x[0], &target, 1.0)
    });
}

#[test]
fn binary_loss_handles_extreme_logits_and_constant_targets() {
    let logits = Tensor::new(array![-1000.0, 1000.0, -1000.0, 1000.0].into_dyn(), true);
    let targets = Tensor::new(array![0.0, 1.0, 1.0, 0.0].into_dyn(), true);
    let loss = nexus_ml::loss::binary_cross_entropy_with_logits(&logits, &targets);
    assert_eq!(loss.data()[[0]], 500.0);
    loss.backward();
    assert_eq!(
        logits.grad().unwrap(),
        array![0.0, 0.0, -0.25, 0.25].into_dyn()
    );
    assert!(targets.grad().is_none());
}

#[test]
fn gradcheck_binary_loss() {
    let logits = Tensor::new(array![-2.0, 0.5, 1.0].into_dyn(), true);
    let targets = Tensor::new(array![0.0, 0.25, 1.0].into_dyn(), false);
    nexus_ml::gradcheck::assert_grad_check("binary_loss", &[logits], |x| {
        nexus_ml::loss::binary_cross_entropy_with_logits(&x[0], &targets)
    });
}

#[test]
fn multiclass_cross_entropy_gradient_and_value() {
    let logits = Tensor::new(array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]].into_dyn(), true);
    let loss = nexus_ml::loss::cross_entropy_loss(&logits, &[0, 2]);
    assert!((loss.data()[[0]] - 3.0_f32.ln()).abs() < 1e-6);
    loss.backward();
    let expected = array![
        [-1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, -1.0 / 3.0]
    ];
    for (a, b) in logits.grad().unwrap().iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn gradcheck_cross_entropy() {
    let logits = Tensor::new(
        array![[0.5, 0.0, -0.5], [-0.25, 0.75, 0.1]].into_dyn(),
        true,
    );
    nexus_ml::gradcheck::assert_grad_check("cross_entropy", &[logits], |x| {
        nexus_ml::loss::cross_entropy_loss(&x[0], &[0, 2])
    });
}

#[test]
fn cross_entropy_extreme_misclassification_stays_finite() {
    let logits = Tensor::new(array![[1000.0, -1000.0]].into_dyn(), true);
    let loss = nexus_ml::loss::cross_entropy_loss(&logits, &[1]);
    assert_eq!(loss.data()[[0]], 2000.0);
    loss.backward();
    assert_eq!(logits.grad().unwrap(), array![[1.0, -1.0]].into_dyn());
}

#[test]
fn l1_loss_preserves_prediction_shape_and_ignores_target_gradients() {
    let p = Tensor::new(array![[3.0], [0.0]].into_dyn(), true);
    let t = Tensor::new(array![[1.0, 3.0]].into_dyn(), true);
    let loss = l1_loss(&p, &t);
    assert_eq!(loss.data()[[0]], 1.5);
    loss.backward();
    assert_eq!(p.grad().unwrap(), array![[0.25], [-0.5]].into_dyn());
    assert!(t.grad().is_none());
}

#[test]
fn gradcheck_l1_loss_away_from_kinks() {
    let a = Tensor::new(array![1.0, -2.0, 3.0].into_dyn(), true);
    let target = Tensor::new(array![0.5].into_dyn(), false);
    nexus_ml::gradcheck::assert_grad_check("l1_loss", &[a], |x| l1_loss(&x[0], &target));
}

#[test]
#[should_panic(expected = "mse_loss requires nonempty inputs")]
fn empty_mse_does_not_produce_nan() {
    let p = Tensor::new(ndarray::ArrayD::zeros(vec![0, 2]), true);
    let t = Tensor::new(ndarray::ArrayD::zeros(vec![1, 2]), false);
    mse_loss(&p, &t);
}

#[test]
fn perfect_match() {
    let p = Tensor::new(array![[1.0, 2.0], [3.0, 4.0]].into_dyn(), true);
    let t = Tensor::new(p.data(), false);
    let loss = mse_loss(&p, &t);
    assert_eq!(loss.data()[[0]], 0.0);
    loss.backward();
    assert_eq!(p.grad().unwrap().shape(), &[2, 2]);
    assert!(p.grad().unwrap().iter().all(|x| *x == 0.0));
}

#[test]
fn scaled_gradient() {
    let p = Tensor::new(array![2.0, 3.0].into_dyn(), true);
    let t = Tensor::new(array![1.0, 1.0].into_dyn(), false);
    let scale = Tensor::new(array![4.0].into_dyn(), false);
    mse_loss(&p, &t).mul(&scale).backward();
    assert_eq!(p.grad().unwrap(), array![4.0, 8.0].into_dyn());
    assert!(t.grad().is_none());
}

#[test]
fn broadcast_gradient() {
    let p = Tensor::new(ndarray::arr0(2.0).into_dyn(), true);
    let t = Tensor::new(array![0.0, 1.0].into_dyn(), false);
    let loss = mse_loss(&p, &t);
    assert_eq!(loss.data()[[0]], 2.5);
    loss.backward();
    let g = p.grad().unwrap();
    assert_eq!(g.ndim(), 0);
    assert_eq!(g[[]], 3.0);
}
