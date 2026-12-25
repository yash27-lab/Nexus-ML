use crate::Tensor;
use ndarray::Array;
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;

pub trait Module {
    fn parameters(&self) -> Vec<Tensor>;
}

pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
}

impl Linear {
    /// Construct from an [in, out] weight matrix and an optional [1, out] bias.
    /// Values are copied into new trainable leaf tensors.
    pub fn from_parameters(
        weight: ndarray::ArrayD<f32>,
        bias: Option<ndarray::ArrayD<f32>>,
    ) -> Self {
        assert!(
            weight.ndim() == 2 && weight.shape().iter().all(|&n| n > 0),
            "invalid linear weight shape"
        );
        if let Some(b) = &bias {
            assert_eq!(
                b.shape(),
                &[1, weight.shape()[1]],
                "invalid linear bias shape"
            );
        }
        Self {
            weight: Tensor::new(weight, true),
            bias: bias.map(|b| Tensor::new(b, true)),
        }
    }

    pub fn new(in_features: usize, out_features: usize, bias: bool) -> Self {
        Self::new_with_rng(in_features, out_features, bias, &mut rand::thread_rng())
    }

    /// Initialize with a caller-supplied random number generator.
    pub fn new_with_rng<R: rand::Rng + ?Sized>(
        in_features: usize,
        out_features: usize,
        bias: bool,
        rng: &mut R,
    ) -> Self {
        let weight_data =
            Array::random_using((in_features, out_features), Uniform::new(-0.1, 0.1), rng)
                .into_dyn();
        Self::from_weights(weight_data, bias)
    }

    /// Xavier uniform weights in +/-sqrt(6 / (fan_in + fan_out)).
    pub fn new_xavier_with_rng<R: rand::Rng + ?Sized>(
        in_features: usize,
        out_features: usize,
        bias: bool,
        rng: &mut R,
    ) -> Self {
        assert!(
            in_features > 0 && out_features > 0,
            "Xavier fan sizes must be positive"
        );
        let bound = (6.0 / (in_features as f64 + out_features as f64)).sqrt() as f32;
        let weights = Array::random_using(
            (in_features, out_features),
            Uniform::new(-bound, bound),
            rng,
        )
        .into_dyn();
        Self::from_weights(weights, bias)
    }

    fn from_weights(weight_data: ndarray::ArrayD<f32>, bias: bool) -> Self {
        let out_features = weight_data.shape()[1];
        let weight = Tensor::new(weight_data, true);

        let bias_tensor = if bias {
            let bias_data = Array::zeros((1, out_features)).into_dyn();
            Some(Tensor::new(bias_data, true))
        } else {
            None
        };

        Linear {
            weight,
            bias: bias_tensor,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mut out = x.matmul(&self.weight);
        if let Some(b) = &self.bias {
            out = out.add(b);
        }
        out
    }
}

impl Module for Linear {
    fn parameters(&self) -> Vec<Tensor> {
        let mut params = vec![self.weight.clone()];
        if let Some(b) = &self.bias {
            params.push(b.clone());
        }
        params
    }
}

/// Normalize each feature vector independently, then apply trainable scale and bias.
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    features: usize,
    eps: f32,
}

impl LayerNorm {
    pub fn new(features: usize, eps: f32) -> Self {
        assert!(features > 0, "LayerNorm requires positive features");
        assert!(
            eps.is_finite() && eps > 0.0,
            "LayerNorm epsilon must be positive"
        );
        Self {
            weight: Tensor::new(ndarray::Array1::ones(features).into_dyn(), true),
            bias: Tensor::new(ndarray::Array1::zeros(features).into_dyn(), true),
            features,
            eps,
        }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mut shape = x.shape();
        let axis = shape
            .len()
            .checked_sub(1)
            .expect("LayerNorm needs a feature axis");
        assert_eq!(shape[axis], self.features, "LayerNorm feature mismatch");
        shape[axis] = 1;
        let centered = x.sub(&x.mean_axis(axis).reshape(&shape));
        let variance = centered.square().mean_axis(axis).reshape(&shape);
        let eps = Tensor::new(ndarray::arr0(self.eps).into_dyn(), false);
        centered
            .div(&variance.add(&eps).sqrt())
            .mul(&self.weight)
            .add(&self.bias)
    }
}

impl Module for LayerNorm {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone(), self.bias.clone()]
    }
}
