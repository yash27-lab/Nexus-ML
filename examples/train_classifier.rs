//! Train a small linear classifier on three separable synthetic clusters.
use ndarray::array;
use nexus_ml::loss::cross_entropy_loss;
use nexus_ml::metrics::classification_accuracy;
use nexus_ml::nn::{Linear, Module};
use nexus_ml::optim::{clip_grad_norm, Optimizer, SGD};
use nexus_ml::Tensor;
use rand::{rngs::StdRng, SeedableRng};

fn main() {
    let mut rng = StdRng::seed_from_u64(23);
    let model = Linear::new_xavier_with_rng(2, 3, true, &mut rng);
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
    for epoch in 0..=200 {
        opt.zero_grad();
        let loss = cross_entropy_loss(&model.forward(&x), &labels);
        loss.backward();
        clip_grad_norm(&parameters, 5.0);
        opt.step();
        if epoch % 50 == 0 {
            println!("epoch {epoch:3}: loss = {:.5}", loss.data()[[0]]);
        }
    }
    let held_out = Tensor::new(
        array![[1.5, 0.5], [-0.5, 2.0], [-2.0, -1.0]].into_dyn(),
        false,
    );
    let accuracy = classification_accuracy(&model.forward(&held_out), &[0, 1, 2]);
    println!(
        "Held-out accuracy: {:.1}% (3 synthetic samples)",
        accuracy * 100.0
    );
}
