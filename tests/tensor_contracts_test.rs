use ndarray::array;
use nexus_ml::Tensor;

#[test]
fn detached_tensor_does_not_propagate_gradients_to_source() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    let y = x.mul(&x).detach();
    let z = Tensor::new(array![3.0].into_dyn(), true);
    y.mul(&z).backward();
    assert_eq!(z.grad().unwrap()[[0]], 4.0);
    assert!(x.grad().is_none());
    assert!(y.grad().is_none());
    assert!(!y.requires_grad());
}

#[test]
fn tensor_metadata_distinguishes_scalars_and_empty_arrays() {
    let scalar = Tensor::new(ndarray::arr0(1.0).into_dyn(), true);
    assert!(scalar.shape().is_empty());
    assert_eq!(scalar.numel(), 1);
    assert!(scalar.requires_grad());
    let empty = Tensor::new(ndarray::ArrayD::zeros(vec![2, 0]), false);
    assert_eq!(empty.shape(), vec![2, 0]);
    assert_eq!(empty.numel(), 0);
    assert!(!empty.requires_grad());
}

#[test]
fn deep_graph_backward_uses_iterative_traversal() {
    let x = Tensor::new(array![1.0].into_dyn(), true);
    let offset = Tensor::new(array![1.0].into_dyn(), false);
    let mut chain = vec![x.clone()];
    for _ in 0..4096 {
        chain.push(chain.last().unwrap().add(&offset));
    }
    chain.last().unwrap().backward();
    assert_eq!(x.grad().unwrap()[[0]], 1.0);
    // Drop newest nodes first so graph destruction is not itself recursive.
    while chain.pop().is_some() {}
}

#[test]
fn vector_jacobian_product_uses_nonuniform_seed() {
    let x = Tensor::new(array![2.0, 3.0].into_dyn(), true);
    x.mul(&x).backward_with_grad(array![0.5, -2.0].into_dyn());
    assert_eq!(x.grad().unwrap(), array![2.0, -12.0].into_dyn());
}

#[test]
#[should_panic(expected = "upstream gradient must match output shape")]
fn vector_jacobian_product_rejects_broadcastable_seed() {
    let x = Tensor::new(array![1.0, 2.0].into_dyn(), true);
    x.backward_with_grad(array![1.0].into_dyn());
}

#[test]
fn repeated_backward_accumulates_leaves_not_intermediates() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    let intermediate = x.mul(&x);
    let y = intermediate.add(&intermediate);
    y.backward();
    y.backward();
    assert_eq!(x.grad().unwrap()[[0]], 16.0);
    assert_eq!(intermediate.grad().unwrap()[[0]], 2.0);
    x.zero_grad();
    y.backward();
    assert_eq!(x.grad().unwrap()[[0]], 8.0);
}

#[test]
fn leaf_backward_accumulates_until_zero_grad() {
    let x = Tensor::new(array![1.0, 2.0].into_dyn(), true);
    x.backward();
    x.backward();
    assert_eq!(x.grad().unwrap(), array![2.0, 2.0].into_dyn());
    x.zero_grad();
    x.backward();
    assert_eq!(x.grad().unwrap(), array![1.0, 1.0].into_dyn());
}

#[test]
fn backward_on_constants_does_not_create_gradients() {
    let x = Tensor::new(array![1.0, 2.0].into_dyn(), false);
    let y = x.mul(&x);
    x.backward();
    y.backward();
    assert!(x.grad().is_none());
    assert!(y.grad().is_none());
}

#[test]
fn constant_chain() {
    let x = Tensor::new(array![-1.0, 2.0].into_dyn(), false);
    let y = x.add(&x).relu();
    assert_eq!(y.data(), array![0.0, 4.0].into_dyn());
    assert!(x.grad().is_none());
    assert!(y.grad().is_none());
}

#[test]
fn broadcast_add() {
    let x = Tensor::new(array![1.0, 2.0, 3.0].into_dyn(), true);
    let scalar = Tensor::new(ndarray::arr0(2.0).into_dyn(), true);
    x.add(&scalar).backward();
    let grad = scalar.grad().unwrap();
    assert_eq!(grad.ndim(), 0);
    assert_eq!(grad[[]], 3.0);
}

#[test]
fn clone_alias() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    let alias = x.clone();
    x.add(&alias).backward();
    assert_eq!(x.grad().unwrap()[[0]], 2.0);
    assert_eq!(alias.grad().unwrap(), x.grad().unwrap());
}

#[test]
fn relu_boundary() {
    let x = Tensor::new(array![-2.0, 0.0, 3.0].into_dyn(), true);
    let y = x.relu();
    assert_eq!(y.data(), array![0.0, 0.0, 3.0].into_dyn());
    y.backward();
    assert_eq!(x.grad().unwrap(), array![0.0, 0.0, 1.0].into_dyn());
}

#[test]
fn constant_operand() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    let c = Tensor::new(array![3.0].into_dyn(), false);
    x.mul(&c).backward();
    assert_eq!(x.grad().unwrap()[[0]], 3.0);
    assert!(c.grad().is_none());
}

#[test]
fn shared_operand() {
    let x = Tensor::new(array![2.0, -3.0].into_dyn(), true);
    x.mul(&x).backward();
    assert_eq!(x.grad().unwrap(), array![4.0, -6.0].into_dyn());
}

#[test]
fn gradient_snapshot() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    x.mul(&x).backward();
    let mut copy = x.grad().unwrap();
    copy[[0]] = 99.0;
    assert_eq!(x.grad().unwrap()[[0]], 4.0);
}

#[test]
fn data_snapshot() {
    let x = Tensor::new(array![2.0].into_dyn(), true);
    let mut copy = x.data();
    copy[[0]] = 99.0;
    assert_eq!(x.data()[[0]], 2.0);
}
