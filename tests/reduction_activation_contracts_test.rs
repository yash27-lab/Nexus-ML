use ndarray::{array, ArrayD};
use nexus_ml::Tensor;

#[test]
#[should_panic(expected = "mean requires a nonempty tensor")]
fn empty_mean_is_rejected() {
    tensor(ndarray::ArrayD::zeros(vec![3, 0])).mean();
}

#[test]
fn empty_sum_has_valid_zero_value_and_empty_gradient() {
    let x = tensor(ndarray::ArrayD::zeros(vec![3, 0]));
    let sum = x.sum();
    assert_eq!(sum.data()[[0]], 0.0);
    sum.backward();
    assert_eq!(x.grad().unwrap().shape(), &[3, 0]);
}

#[test]
fn sigmoid_preserves_small_representable_tail_gradients() {
    let x = tensor(array![-90.0, -20.0, 20.0, 90.0].into_dyn());
    let y = x.sigmoid();
    assert!(y.data()[[0]] > 0.0);
    y.backward();
    let g = x.grad().unwrap();
    assert!(g.iter().all(|v| *v > 0.0 && v.is_finite()));
    assert_eq!(g[[0]], g[[3]]);
    assert_eq!(g[[1]], g[[2]]);
}

#[test]
fn activation_chain() {
    let x = tensor(array![0.0].into_dyn());
    x.sigmoid().tanh().backward();
    let t = 0.5_f32.tanh();
    close(x.grad().unwrap()[[0]], (1.0 - t * t) * 0.25);
}

#[test]
fn tanh_extremes() {
    let x = tensor(array![-1000.0, 1000.0].into_dyn());
    let y = x.tanh();
    assert_eq!(y.data(), array![-1.0, 1.0].into_dyn());
    y.backward();
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn tanh_odd() {
    let x = tensor(array![-0.75, 0.75].into_dyn());
    let data = x.tanh().data();
    close(data[[0]], -data[[1]]);
}

#[test]
fn tanh_zero() {
    let x = tensor(array![0.0].into_dyn());
    let y = x.tanh();
    close(y.data()[[0]], 0.0);
    y.backward();
    close(x.grad().unwrap()[[0]], 1.0);
}

#[test]
fn sigmoid_extremes() {
    let x = tensor(array![-1000.0, 1000.0].into_dyn());
    let y = x.sigmoid();
    assert_eq!(y.data(), array![0.0, 1.0].into_dyn());
    y.backward();
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn sigmoid_grad() {
    let x = tensor(array![0.0].into_dyn());
    x.sigmoid().backward();
    close(x.grad().unwrap()[[0]], 0.25);
}

#[test]
fn sigmoid_zero() {
    let x = tensor(array![0.0].into_dyn());
    close(x.sigmoid().data()[[0]], 0.5);
}

#[test]
fn sub_broadcast() {
    let x = tensor(array![1.0, 2.0, 3.0].into_dyn());
    let s = tensor(ndarray::arr0(2.0).into_dyn());
    x.sub(&s).sum().backward();
    close(s.grad().unwrap()[[]], -3.0);
}

#[test]
fn sub_right() {
    let a = tensor(array![3.0, 4.0].into_dyn());
    let b = tensor(array![1.0, 2.0].into_dyn());
    a.sub(&b).backward();
    assert_eq!(b.grad().unwrap(), array![-1.0, -1.0].into_dyn());
    assert_eq!(a.grad().unwrap(), array![1.0, 1.0].into_dyn());
}

#[test]
fn sub_self() {
    let x = tensor(array![2.0, 3.0].into_dyn());
    let y = x.sub(&x);
    assert_eq!(y.data(), array![0.0, 0.0].into_dyn());
    y.backward();
    assert_eq!(x.grad().unwrap(), array![0.0, 0.0].into_dyn());
}

#[test]
fn mean_scaled() {
    let x = tensor(array![1.0, 2.0].into_dyn());
    let scale = Tensor::new(array![4.0].into_dyn(), false);
    x.mean().mul(&scale).backward();
    assert_eq!(x.grad().unwrap(), array![2.0, 2.0].into_dyn());
}

#[test]
fn mean_singleton() {
    let x = tensor(array![7.0].into_dyn());
    let y = x.mean();
    close(y.data()[[0]], 7.0);
    y.backward();
    close(x.grad().unwrap()[[0]], 1.0);
}

#[test]
fn mean_grad() {
    let x = tensor(array![2.0, 4.0, 6.0, 8.0].into_dyn());
    x.mean().backward();
    assert_eq!(x.grad().unwrap(), array![0.25, 0.25, 0.25, 0.25].into_dyn());
}

#[test]
fn mean_value() {
    let x = tensor(array![2.0, 4.0, 6.0, 8.0].into_dyn());
    let y = x.mean();
    assert_eq!(y.data().shape(), &[1]);
    close(y.data()[[0]], 5.0);
}

#[test]
fn sum_scaled() {
    let x = tensor(array![1.0, 2.0].into_dyn());
    let scale = Tensor::new(array![3.0].into_dyn(), false);
    x.sum().mul(&scale).backward();
    assert_eq!(x.grad().unwrap(), array![3.0, 3.0].into_dyn());
}

#[test]
fn sum_matrix() {
    let x = tensor(array![[1.0, 2.0], [3.0, 4.0]].into_dyn());
    x.sum().backward();
    assert_eq!(x.grad().unwrap().shape(), &[2, 2]);
    assert!(x.grad().unwrap().iter().all(|v| *v == 1.0));
}

#[test]
fn sum_grad() {
    let x = tensor(array![1.0, 2.0, 3.0].into_dyn());
    x.sum().backward();
    assert_eq!(x.grad().unwrap(), array![1.0, 1.0, 1.0].into_dyn());
}

#[test]
fn sum_value() {
    let x = tensor(array![1.0, -2.0, 4.0].into_dyn());
    let y = x.sum();
    assert_eq!(y.data().shape(), &[1]);
    close(y.data()[[0]], 3.0);
}

fn tensor(data: ArrayD<f32>) -> Tensor {
    Tensor::new(data, true)
}

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
}
