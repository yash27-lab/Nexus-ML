//! Gradient-correctness tests: every differentiable op is checked against
//! central finite differences. Run with `--nocapture` to see the deviations.

use ndarray::Array;
use nexus_ml::gradcheck::assert_grad_check;
use nexus_ml::Tensor;

#[test]
fn flatten_noncontiguous_matrix() {
    let x = Tensor::new(
        ndarray::array![[1.0, 2.0], [3.0, 4.0]]
            .reversed_axes()
            .into_dyn(),
        true,
    );
    assert_eq!(
        x.flatten().data(),
        ndarray::array![1.0, 3.0, 2.0, 4.0].into_dyn()
    );
    assert_grad_check("strided_flatten", &[x], |x| x[0].flatten());
}

#[test]
fn gradcheck_flatten() {
    let x = t((2, 2), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(x.flatten().shape(), vec![4]);
    assert_grad_check("flatten", &[x], |x| x[0].flatten());
}

#[test]
fn rank_three_broadcast_gradient() {
    let x = t((1, 2), vec![1.0, 2.0]);
    let y = x.broadcast_to(&[2, 3, 2]);
    y.backward_with_grad(ndarray::ArrayD::from_elem(vec![2, 3, 2], 2.0));
    assert_eq!(x.grad().unwrap(), ndarray::array![[12.0, 12.0]].into_dyn());
}

#[test]
fn empty_index_selection() {
    let x = t((2, 2), vec![1.0, 2.0, 3.0, 4.0]);
    let y = x.index_select(0, &[]);
    assert_eq!(y.shape(), vec![0, 2]);
    y.backward();
    assert_eq!(
        x.grad().unwrap(),
        ndarray::array![[0.0, 0.0], [0.0, 0.0]].into_dyn()
    );
}

#[test]
fn scalar_singleton_roundtrip() {
    let x = Tensor::new(ndarray::arr0(2.0).into_dyn(), true);
    let y = x.unsqueeze(0).squeeze_axis(0);
    assert_eq!(y.shape(), Vec::<usize>::new());
    y.backward();
    assert_eq!(x.grad().unwrap()[[]], 1.0);
}

#[test]
fn clamp_weighted_gradient() {
    let x = t((1, 5), vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
    x.clamp(-1.0, 1.0)
        .backward_with_grad(ndarray::array![[2.0, 3.0, 4.0, 5.0, 6.0]].into_dyn());
    assert_eq!(
        x.grad().unwrap(),
        ndarray::array![[0.0, 0.0, 4.0, 0.0, 0.0]].into_dyn()
    );
}

#[test]
fn expm1_tiny_value() {
    let x = t((1, 1), vec![-1e-9]);
    assert!(x.expm1().data()[[0, 0]] < 0.0);
    x.expm1().backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 1.0);
}

#[test]
fn log1p_tiny_value() {
    let x = t((1, 1), vec![1e-9]);
    assert!(x.log1p().data()[[0, 0]] > 0.0);
    x.log1p().backward();
    assert_eq!(x.grad().unwrap()[[0, 0]], 1.0);
}

#[test]
fn zero_power_gradient() {
    let x = t((1, 2), vec![0.0, 2.0]);
    x.powf(0.0).backward();
    assert_eq!(x.grad().unwrap(), ndarray::array![[0.0, 0.0]].into_dyn());
}

#[test]
fn gradcheck_squeeze_axis() {
    let x = t((1, 2), vec![1.0, 2.0]);
    assert_eq!(x.squeeze_axis(0).shape(), vec![2]);
    assert_grad_check("squeeze", &[x], |x| x[0].squeeze_axis(0));
}

#[test]
fn gradcheck_unsqueeze() {
    let x = t((2, 2), vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(x.unsqueeze(1).shape(), vec![2, 1, 2]);
    assert_grad_check("unsqueeze", &[x], |x| x[0].unsqueeze(1));
}

#[test]
fn gradcheck_clamp() {
    let x = t((2, 2), vec![-2.0, -0.5, 0.5, 2.0]);
    assert_grad_check("clamp", &[x], |x| x[0].clamp(-1.0, 1.0));
}

#[test]
fn gradcheck_powf() {
    let x = t((2, 2), vec![0.25, 0.5, 1.5, 2.0]);
    assert_grad_check("powf", &[x], |x| x[0].powf(1.5));
}

#[test]
fn gradcheck_atan() {
    let x = t((2, 2), vec![-2.0, 0.2, 0.5, 2.0]);
    assert_grad_check("atan", &[x], |x| x[0].atan());
}

#[test]
fn gradcheck_cos() {
    let x = t((2, 2), vec![-1.0, 0.2, 0.5, 2.0]);
    assert_grad_check("cos", &[x], |x| x[0].cos());
}

#[test]
fn gradcheck_sin() {
    let x = t((2, 2), vec![-1.0, 0.2, 0.5, 2.0]);
    assert_grad_check("sin", &[x], |x| x[0].sin());
}

#[test]
fn gradcheck_expm1() {
    let x = t((2, 2), vec![-1.0, 0.0001, 0.5, 1.0]);
    assert_grad_check("expm1", &[x], |x| x[0].expm1());
}

#[test]
fn gradcheck_log1p() {
    let x = t((2, 2), vec![-0.5, 0.0001, 0.5, 2.0]);
    assert_grad_check("log1p", &[x], |x| x[0].log1p());
}

#[test]
fn gradcheck_reciprocal() {
    let x = t((2, 2), vec![-2.0, 0.5, 1.5, 3.0]);
    assert_grad_check("reciprocal", &[x], |x| x[0].reciprocal());
}

#[test]
fn gradcheck_index_select_with_repeated_indices() {
    let a = t((2, 2), vec![1.0, 2.0, 3.0, 4.0]);
    let selected = a.index_select(0, &[1, 0, 1]);
    assert_eq!(
        selected.data(),
        ndarray::array![[3.0, 4.0], [1.0, 2.0], [3.0, 4.0]].into_dyn()
    );
    selected.backward();
    assert_eq!(
        a.grad().unwrap(),
        ndarray::array![[1.0, 1.0], [2.0, 2.0]].into_dyn()
    );
    assert_grad_check("index_select", &[a], |x| x[0].index_select(1, &[1, 0, 1]));
}

#[test]
fn gradcheck_explicit_broadcast() {
    let a = t((1, 2), vec![1.0, 2.0]);
    assert_eq!(
        a.broadcast_to(&[3, 2]).data(),
        ndarray::array![[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]].into_dyn()
    );
    assert_grad_check("broadcast_to", &[a], |x| x[0].broadcast_to(&[3, 2]));
}

#[test]
fn gradcheck_gather_rows() {
    let a = t((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let selected = a.gather_rows(&[2, 0]);
    assert_eq!(selected.data(), ndarray::array![3.0, 4.0].into_dyn());
    assert_grad_check("gather_rows", &[a], |x| x[0].gather_rows(&[2, 0]));
}

#[test]
#[should_panic(expected = "column index out of range")]
fn gather_rows_rejects_invalid_column() {
    t((1, 2), vec![1.0, 2.0]).gather_rows(&[2]);
}

#[test]
fn gradcheck_leaky_relu() {
    let x = t((2, 2), vec![-2.0, -0.25, 0.5, 2.0]);
    assert_grad_check("leaky_relu", &[x], |x| x[0].leaky_relu(0.1));
}

#[test]
fn gradcheck_sqrt() {
    let x = t((2, 2), vec![0.25, 1.0, 2.0, 4.0]);
    assert_grad_check("sqrt", &[x], |x| x[0].sqrt());
}

#[test]
fn gradcheck_softplus() {
    let x = t((2, 2), vec![-2.0, -0.25, 0.5, 2.0]);
    assert_grad_check("softplus", &[x], |x| x[0].softplus());
}

#[test]
fn softplus_is_finite_at_large_logits() {
    let x = t((1, 2), vec![-1000.0, 1000.0]);
    let out = x.softplus();
    assert_eq!(out.data(), ndarray::array![[0.0, 1000.0]].into_dyn());
    out.backward();
    assert_eq!(x.grad().unwrap(), ndarray::array![[0.0, 1.0]].into_dyn());
}

#[test]
fn gradcheck_restores_input_after_objective_panics() {
    let a = t((1, 1), vec![1.0]);
    let alias = a.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        nexus_ml::gradcheck::grad_check(
            &[a],
            |x| {
                assert_eq!(x[0].data()[[0, 0]], 1.0, "reject perturbed input");
                x[0].square()
            },
            0.1,
            1e-3,
        );
    }));
    assert!(result.is_err());
    assert_eq!(alias.data()[[0, 0]], 1.0);
}

#[test]
fn gradcheck_fails_instead_of_masking_nan_differences() {
    let a = t((1, 1), vec![-1.0]);
    let result = nexus_ml::gradcheck::grad_check(&[a], |x| x[0].ln(), 1e-3, 1e-2);
    assert!(!result.passed);
    assert_eq!(result.max_abs_diff, f32::INFINITY);
}

#[test]
fn gradcheck_rejects_perturbations_below_float_resolution() {
    let a = t((1, 1), vec![1e10]);
    let result = nexus_ml::gradcheck::grad_check(&[a], |x| x[0].scale(0.0), 1e-3, 1e-2);
    assert!(!result.passed);
    assert_eq!(result.max_abs_diff, f32::INFINITY);
}

#[test]
#[should_panic(expected = "epsilon must be finite and positive")]
fn gradcheck_rejects_zero_epsilon() {
    let a = t((1, 1), vec![1.0]);
    nexus_ml::gradcheck::grad_check(&[a], |x| x[0].square(), 0.0, 1e-3);
}

#[test]
#[should_panic(expected = "tolerance must be finite and nonnegative")]
fn gradcheck_rejects_nan_tolerance() {
    let a = t((1, 1), vec![1.0]);
    nexus_ml::gradcheck::grad_check(&[a], |x| x[0].square(), 1e-3, f32::NAN);
}

#[test]
#[should_panic(expected = "all inputs must require gradients")]
fn gradcheck_rejects_detached_inputs() {
    let a = t((1, 1), vec![1.0]).detach();
    nexus_ml::gradcheck::grad_check(&[a], |x| x[0].square(), 1e-3, 1e-3);
}

#[test]
fn gradcheck_softmax_weighted_columns() {
    let logits = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let weights = Tensor::new(
        ndarray::array![[1.0, -0.5, 2.0], [0.5, 2.0, -1.0]].into_dyn(),
        false,
    );
    assert_grad_check("softmax", &[logits], |x| x[0].softmax(0).mul(&weights));
}

#[test]
fn softmax_normalizes_each_row_independently() {
    let logits = t(
        (2, 3),
        vec![1000.0, 1000.0, -1000.0, -1000.0, -1000.0, -1000.0],
    );
    let probabilities = logits.softmax(1);
    for sum in probabilities.data().sum_axis(ndarray::Axis(1)) {
        assert!((sum - 1.0).abs() < 1e-6);
    }
    probabilities.backward();
    assert!(logits.grad().unwrap().iter().all(|g| g.abs() < 1e-6));
}

#[test]
fn gradcheck_log_softmax_weighted_rows() {
    let logits = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let weights = Tensor::new(
        ndarray::array![[1.0, -0.5, 2.0], [0.5, 2.0, -1.0]].into_dyn(),
        false,
    );
    assert_grad_check("log_softmax", &[logits], |x| {
        x[0].log_softmax(1).mul(&weights)
    });
}

#[test]
fn log_softmax_handles_large_finite_logits() {
    let x = Tensor::new(ndarray::array![[1000.0, 999.0, -1000.0]].into_dyn(), true);
    let y = x.log_softmax(1);
    assert!(y.data().iter().all(|v| v.is_finite()));
    assert!((y.data().mapv(f32::exp).sum() - 1.0).abs() < 1e-6);
    y.backward();
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn gradcheck_mean_axis_with_weighted_columns() {
    let a = t((2, 3), vec![1.0, 2.0, 3.0, 5.0, 6.0, 7.0]);
    let weights = Tensor::new(ndarray::array![0.5, 2.0, -1.0].into_dyn(), false);
    assert_eq!(
        a.mean_axis(0).data(),
        ndarray::array![3.0, 4.0, 5.0].into_dyn()
    );
    assert_grad_check("mean_axis", &[a], |x| x[0].mean_axis(0).mul(&weights));
}

#[test]
#[should_panic(expected = "mean_axis requires a nonempty axis")]
fn mean_axis_rejects_empty_reduction() {
    Tensor::new(ndarray::ArrayD::zeros(vec![2, 0]), true).mean_axis(1);
}

#[test]
fn gradcheck_sum_axis_with_nonuniform_upstream_gradient() {
    let a = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let weights = Tensor::new(ndarray::array![2.0, -1.0].into_dyn(), false);
    assert_eq!(a.sum_axis(1).shape(), vec![2]);
    assert_grad_check("sum_axis", &[a], |x| x[0].sum_axis(1).mul(&weights));
}

#[test]
fn gradcheck_transpose_rectangular_matrix() {
    let a = t((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = Tensor::new(
        ndarray::array![[0.5, 1.0], [2.0, -1.0], [0.25, 0.75]].into_dyn(),
        false,
    );
    assert_eq!(a.transpose().shape(), vec![3, 2]);
    assert_grad_check("transpose", &[a], |x| x[0].transpose().mul(&b));
}

#[test]
fn gradcheck_reshape_noncontiguous_input() {
    let data = ndarray::array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
    let a = Tensor::new(data.reversed_axes().into_dyn(), true);
    let weights = Tensor::new(
        ndarray::array![[1.0, -2.0], [3.0, 4.0], [0.5, -1.0]].into_dyn(),
        false,
    );
    assert_eq!(
        a.reshape(&[6]).data(),
        ndarray::array![1.0, 4.0, 2.0, 5.0, 3.0, 6.0].into_dyn()
    );
    assert_grad_check("reshape", &[a], |x| {
        x[0].reshape(&[6]).mul(&weights.reshape(&[6]))
    });
}

#[test]
fn gradcheck_div_broadcasts_both_operands() {
    let a = t((2, 1), vec![0.5, -1.1]);
    let b = t((1, 3), vec![0.7, -1.5, 2.0]);
    assert_grad_check("div", &[a, b], |x| x[0].div(&x[1]));
}

#[test]
fn gradcheck_abs() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, -0.2]);
    assert_grad_check("abs", &[a], |x| x[0].abs());
}

#[test]
fn abs_uses_zero_subgradient_at_zero() {
    let x = Tensor::new(ndarray::array![-2.0, 0.0, 2.0].into_dyn(), true);
    x.abs().backward();
    assert_eq!(
        x.grad().unwrap(),
        ndarray::array![-1.0, 0.0, 1.0].into_dyn()
    );
}

#[test]
fn gradcheck_square() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, 0.2]);
    assert_grad_check("square", &[a], |x| x[0].square());
}

#[test]
fn gradcheck_ln() {
    let a = t((2, 2), vec![0.5, 0.3, 1.1, 2.0]);
    assert_grad_check("ln", &[a], |x| x[0].ln());
}

#[test]
fn gradcheck_exp() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, 0.2]);
    assert_grad_check("exp", &[a], |x| x[0].exp());
}

#[test]
fn gradcheck_scale() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, 0.2]);
    assert_grad_check("scale", &[a], |x| x[0].scale(-2.5));
}

fn t(shape: (usize, usize), vals: Vec<f32>) -> Tensor {
    Tensor::new(Array::from_shape_vec(shape, vals).unwrap().into_dyn(), true)
}

#[test]
fn gradcheck_add_broadcast() {
    // [2,3] + [1,3] exercises the broadcast-gradient reduction (the bias bug).
    let a = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let b = t((1, 3), vec![0.4, -0.6, 0.7]);
    assert_grad_check("add_broadcast", &[a, b], |x| x[0].add(&x[1]));
}

#[test]
fn gradcheck_sub() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, 0.2]);
    let b = t((2, 2), vec![0.1, 0.9, -0.4, 0.7]);
    assert_grad_check("sub", &[a, b], |x| x[0].sub(&x[1]));
}

#[test]
fn gradcheck_mul() {
    let a = t((2, 2), vec![0.5, -0.3, 1.1, 0.2]);
    let b = t((2, 2), vec![0.1, 0.9, -0.4, 0.7]);
    assert_grad_check("mul", &[a, b], |x| x[0].mul(&x[1]));
}

#[test]
fn gradcheck_matmul() {
    let a = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let b = t((3, 2), vec![0.4, -0.6, 0.7, 0.1, -0.2, 0.3]);
    assert_grad_check("matmul", &[a, b], |x| x[0].matmul(&x[1]));
}

#[test]
fn gradcheck_relu() {
    // Values kept away from 0 (relu is non-differentiable at the kink).
    let a = t((2, 3), vec![0.5, -0.7, 1.2, -2.0, 0.3, -1.1]);
    assert_grad_check("relu", &[a], |x| x[0].relu());
}

#[test]
fn gradcheck_sigmoid() {
    let a = t((2, 3), vec![0.5, -0.7, 1.2, -2.0, 0.3, -1.1]);
    assert_grad_check("sigmoid", &[a], |x| x[0].sigmoid());
}

#[test]
fn gradcheck_tanh() {
    let a = t((2, 3), vec![0.5, -0.7, 1.2, -2.0, 0.3, -1.1]);
    assert_grad_check("tanh", &[a], |x| x[0].tanh());
}

#[test]
fn gradcheck_sum() {
    let a = t((2, 3), vec![0.5, -0.7, 1.2, -2.0, 0.3, -1.1]);
    assert_grad_check("sum", &[a], |x| x[0].sum());
}

#[test]
fn gradcheck_mean() {
    let a = t((2, 3), vec![0.5, -0.7, 1.2, -2.0, 0.3, -1.1]);
    assert_grad_check("mean", &[a], |x| x[0].mean());
}

#[test]
fn gradcheck_chain_matmul_tanh_sigmoid() {
    // Composite graph through several ops. Uses smooth activations only so the
    // finite-difference check isn't confounded by ReLU's kink at 0.
    let a = t((2, 3), vec![0.5, -0.3, 1.1, 0.2, -0.8, 0.9]);
    let w = t((3, 2), vec![0.4, -0.6, 0.7, 0.1, -0.2, 0.3]);
    assert_grad_check("chain", &[a, w], |x| x[0].matmul(&x[1]).tanh().sigmoid());
}
