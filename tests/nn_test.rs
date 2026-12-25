use ndarray::Array;
use nexus_ml::nn::{Linear, Module as NnModule};
use nexus_ml::{Module, Tensor};

#[test]
fn explicit_linear_weights_produce_expected_values() {
    let model = Linear::from_parameters(
        ndarray::array![[2.0], [-1.0]].into_dyn(),
        Some(ndarray::array![[0.5]].into_dyn()),
    );
    let x = Tensor::new(ndarray::array![[3.0, 2.0]].into_dyn(), false);
    let output = model.forward(&x);
    assert_eq!(output.data()[[0, 0]], 4.5);
    output.backward();
    assert_eq!(
        model.weight.grad().unwrap(),
        ndarray::array![[3.0], [2.0]].into_dyn()
    );
}

#[test]
fn layer_norm_checks_input_and_affine_gradients() {
    let layer = nexus_ml::nn::LayerNorm::new(3, 1e-3);
    let x = Tensor::new(
        ndarray::array![[1.0, 3.0, 2.0], [-3.0, 0.0, 3.0]].into_dyn(),
        true,
    );
    let y = layer.forward(&x);
    let data = y.data();
    for row in data.outer_iter() {
        assert!(row.sum().abs() < 1e-5);
        assert!((row.mapv(|v| v * v).mean().unwrap() - 1.0).abs() < 0.002);
    }
    let coefficients = Tensor::new(
        ndarray::array![[0.5, -1.0, 2.0], [-0.5, 0.75, 1.0]].into_dyn(),
        false,
    );
    let inputs = [x, layer.weight.clone(), layer.bias.clone()];
    nexus_ml::gradcheck::assert_grad_check("layer_norm", &inputs, |x| {
        layer.forward(&x[0]).mul(&coefficients)
    });
}

#[test]
fn layer_norm_constant_row_produces_finite_output_and_gradients() {
    let layer = nexus_ml::nn::LayerNorm::new(3, 1e-5);
    let x = Tensor::new(ndarray::array![[4.0, 4.0, 4.0]].into_dyn(), true);
    let y = layer.forward(&x);
    assert_eq!(y.data(), ndarray::array![[0.0, 0.0, 0.0]].into_dyn());
    y.backward();
    assert!(x.grad().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn xavier_initialization_respects_fan_bound_and_bias_option() {
    use rand::{rngs::StdRng, SeedableRng};
    let layer = Linear::new_xavier_with_rng(8, 16, false, &mut StdRng::seed_from_u64(7));
    assert_eq!(layer.weight.shape(), vec![8, 16]);
    assert!(layer.bias.is_none());
    assert!(layer.weight.data().iter().all(|v| v.abs() <= 0.5));
    assert!(layer.weight.data().iter().any(|v| v.abs() > 0.1));
}

#[test]
fn seeded_linear_initialization_is_reproducible() {
    use rand::{rngs::StdRng, SeedableRng};
    let a = Linear::new_with_rng(4, 3, true, &mut StdRng::seed_from_u64(19));
    let b = Linear::new_with_rng(4, 3, true, &mut StdRng::seed_from_u64(19));
    let c = Linear::new_with_rng(4, 3, true, &mut StdRng::seed_from_u64(20));
    assert_eq!(a.weight.data(), b.weight.data());
    assert_ne!(a.weight.data(), c.weight.data());
    assert_eq!(a.bias.unwrap().data(), b.bias.unwrap().data());
}

#[derive(Module)]
struct GenericBlock<M> {
    inner: M,
}

#[test]
fn derive_module_registers_generic_nested_parameters() {
    let model = GenericBlock {
        inner: GenericBlock {
            inner: Linear::new(3, 2, true),
        },
    };
    let parameters = model.parameters();
    assert_eq!(parameters.len(), 2);
    assert_eq!(parameters[0].shape(), vec![3, 2]);
    assert_eq!(parameters[1].shape(), vec![1, 2]);
}

#[derive(Module)]
struct MyModel {
    fc1: Linear,
    fc2: Linear,
}

impl MyModel {
    fn new() -> Self {
        MyModel {
            fc1: Linear::new(2, 4, true),
            fc2: Linear::new(4, 1, true),
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let x1 = self.fc1.forward(x);
        let x2 = x1.relu();
        self.fc2.forward(&x2)
    }
}

#[test]
fn test_nn_macro_and_forward() {
    let model = MyModel::new();

    // Check parameters collection from macro
    let params = model.parameters();
    assert_eq!(params.len(), 4); // fc1.weight, fc1.bias, fc2.weight, fc2.bias

    // Run a forward pass
    let input_data = Array::from_shape_vec((1, 2), vec![0.5, -0.5])
        .unwrap()
        .into_dyn();
    let input = Tensor::new(input_data, false);

    let output = model.forward(&input);
    let out_shape = output.data().shape().to_vec();
    assert_eq!(out_shape, vec![1, 1]);

    // Run backward pass
    output.backward();

    // Check gradients exist
    for param in params {
        assert!(param.grad().is_some());
    }
}
