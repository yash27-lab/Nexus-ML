use ndarray::array;
use nexus_ml::loss::cross_entropy_loss;
use nexus_ml::metrics::classification_accuracy;
use nexus_ml::nn::{Linear, Module};
use nexus_ml::optim::{clip_grad_norm, Optimizer, SGD};
use nexus_ml::Tensor;
use rand::{rngs::StdRng, SeedableRng};

#[test]
fn multiclass_training_reduces_loss_and_classifies_held_out_points() {
    let model = Linear::new_xavier_with_rng(2, 3, true, &mut StdRng::seed_from_u64(23));
    let parameters = model.parameters();
    let mut opt = SGD::new(parameters.clone(), 0.1);
    let x = Tensor::new(
        array![
            [2.0, 0.0],
            [3.0, 1.0],
            [0.0, 2.0],
            [-1.0, 3.0],
            [-2.0, -2.0],
            [-3.0, -1.0]
        ]
        .into_dyn(),
        false,
    );
    let labels = [0, 0, 1, 1, 2, 2];
    let initial = cross_entropy_loss(&model.forward(&x), &labels).data()[[0]];
    for _ in 0..200 {
        opt.zero_grad();
        cross_entropy_loss(&model.forward(&x), &labels).backward();
        clip_grad_norm(&parameters, 5.0);
        opt.step();
    }
    let final_loss = cross_entropy_loss(&model.forward(&x), &labels).data()[[0]];
    assert!(
        final_loss < initial * 0.1,
        "loss did not decrease enough: {initial} -> {final_loss}"
    );
    let held_out = Tensor::new(
        array![[1.5, 0.5], [-0.5, 2.0], [-2.0, -1.0]].into_dyn(),
        false,
    );
    assert_eq!(
        classification_accuracy(&model.forward(&held_out), &[0, 1, 2]),
        1.0
    );
    assert_eq!(model.weight.shape(), vec![2, 3]);
    assert_eq!(model.bias.as_ref().unwrap().shape(), vec![1, 3]);
}
