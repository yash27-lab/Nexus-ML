use ndarray::array;
use nexus_ml::loss::{l1_loss, mse_loss};
use nexus_ml::Tensor;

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
