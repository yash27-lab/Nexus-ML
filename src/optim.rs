use crate::Tensor;
use ndarray::Array;

fn unique_parameters(parameters: Vec<Tensor>) -> Vec<Tensor> {
    let mut seen = std::collections::HashSet::new();
    parameters
        .into_iter()
        .filter(|param| seen.insert(std::rc::Rc::as_ptr(&param.node)))
        .collect()
}

/// Combined L2 norm of unique parameter gradients; missing gradients contribute zero.
pub fn grad_norm(parameters: &[Tensor]) -> f64 {
    unique_parameters(parameters.to_vec())
        .iter()
        .map(|p| {
            p.node.borrow().grad.as_ref().map_or(0.0, |g| {
                g.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
            })
        })
        .sum::<f64>()
        .sqrt()
}

/// Rescale all unique parameter gradients if their combined L2 norm exceeds max_norm.
/// Returns the original norm. Panics before mutation for nonfinite gradients
/// or a negative/nonfinite limit.
pub fn clip_grad_norm(parameters: &[Tensor], max_norm: f32) -> f64 {
    assert!(
        max_norm.is_finite() && max_norm >= 0.0,
        "invalid gradient norm limit"
    );
    let parameters = unique_parameters(parameters.to_vec());
    let norm = grad_norm(&parameters);
    assert!(norm.is_finite(), "gradient norm is nonfinite");
    if norm > f64::from(max_norm) {
        let scale = f64::from(max_norm) / norm;
        for p in &parameters {
            if let Some(g) = &mut p.node.borrow_mut().grad {
                g.mapv_inplace(|v| (f64::from(v) * scale) as f32);
            }
        }
    }
    norm
}

/// Clamp each unique parameter gradient to [-limit, limit].
/// Reject invalid limits or nonfinite gradients before mutating anything.
pub fn clip_grad_value(parameters: &[Tensor], limit: f32) {
    assert!(
        limit.is_finite() && limit >= 0.0,
        "invalid gradient value limit"
    );
    assert!(
        grad_norm(parameters).is_finite(),
        "gradient norm is nonfinite"
    );
    for p in unique_parameters(parameters.to_vec()) {
        if let Some(g) = &mut p.node.borrow_mut().grad {
            g.mapv_inplace(|v| v.clamp(-limit, limit));
        }
    }
}

fn validate_learning_rate(lr: f32) {
    assert!(
        lr.is_finite() && lr >= 0.0,
        "learning rate must be finite and nonnegative"
    );
}

pub trait Optimizer {
    fn step(&mut self);
    fn zero_grad(&mut self);
}

pub struct SGD {
    parameters: Vec<Tensor>,
    lr: f32,
}

impl SGD {
    pub fn new(parameters: Vec<Tensor>, lr: f32) -> Self {
        validate_learning_rate(lr);
        SGD {
            parameters: unique_parameters(parameters),
            lr,
        }
    }

    pub fn learning_rate(&self) -> f32 {
        self.lr
    }

    /// Set a new learning rate without changing registered parameters.
    pub fn set_learning_rate(&mut self, lr: f32) {
        validate_learning_rate(lr);
        self.lr = lr;
    }
}

impl Optimizer for SGD {
    fn step(&mut self) {
        for param in &self.parameters {
            let mut node = param.node.borrow_mut();
            if let Some(ref grad) = node.grad {
                let grad_update = grad * self.lr;
                node.data = &node.data - &grad_update;
            }
        }
    }

    fn zero_grad(&mut self) {
        for param in &self.parameters {
            param.zero_grad();
        }
    }
}

pub struct AdamW {
    parameters: Vec<Tensor>,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    steps: Vec<i32>,
    m: Vec<ndarray::ArrayD<f32>>,
    v: Vec<ndarray::ArrayD<f32>>,
}

impl AdamW {
    pub fn new(parameters: Vec<Tensor>, lr: f32) -> Self {
        validate_learning_rate(lr);
        let parameters = unique_parameters(parameters);
        let mut m = Vec::new();
        let mut v = Vec::new();
        for p in &parameters {
            let shape = p.data().shape().to_vec();
            m.push(Array::zeros(shape.clone()).into_dyn());
            v.push(Array::zeros(shape).into_dyn());
        }

        let steps = vec![0; parameters.len()];
        AdamW {
            parameters,
            lr,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            steps,
            m,
            v,
        }
    }

    pub fn learning_rate(&self) -> f32 {
        self.lr
    }

    /// Set a new learning rate without resetting moment estimates or steps.
    pub fn set_learning_rate(&mut self, lr: f32) {
        validate_learning_rate(lr);
        self.lr = lr;
    }

    /// Get the decoupled weight-decay coefficient.
    pub fn weight_decay(&self) -> f32 {
        self.weight_decay
    }

    /// Set a finite nonnegative weight decay without resetting moments.
    pub fn set_weight_decay(&mut self, weight_decay: f32) {
        assert!(
            weight_decay.is_finite() && weight_decay >= 0.0,
            "invalid weight decay"
        );
        self.weight_decay = weight_decay;
    }
}

impl Optimizer for AdamW {
    fn step(&mut self) {
        for (i, param) in self.parameters.iter().enumerate() {
            let mut node = param.node.borrow_mut();
            if let Some(ref grad) = node.grad {
                // A parameter with no gradient has not updated its moments.
                self.steps[i] = self.steps[i].saturating_add(1);
                // Weight decay
                let mut p_data = node.data.clone();
                p_data = &p_data - &(&p_data * (self.lr * self.weight_decay));

                // Update biased first moment estimate
                self.m[i] = &self.m[i] * self.beta1 + grad * (1.0 - self.beta1);

                // Update biased second raw moment estimate
                let grad_squared = grad * grad;
                self.v[i] = &self.v[i] * self.beta2 + &grad_squared * (1.0 - self.beta2);

                // Compute bias-corrected first moment estimate
                let bias_correction1 = 1.0 - self.beta1.powi(self.steps[i]);
                let m_hat = &self.m[i] / bias_correction1;

                // Compute bias-corrected second raw moment estimate
                let bias_correction2 = 1.0 - self.beta2.powi(self.steps[i]);
                let v_hat = &self.v[i] / bias_correction2;

                // Update parameters
                let denom = v_hat.mapv(|x| x.sqrt() + self.eps);
                let update = m_hat / denom;

                node.data = p_data - (update * self.lr);
            }
        }
    }

    fn zero_grad(&mut self) {
        for param in &self.parameters {
            param.zero_grad();
        }
    }
}
