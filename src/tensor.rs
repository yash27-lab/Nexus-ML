use crate::autograd::Node;
use ndarray::ArrayD;
use std::cell::RefCell;
use std::rc::Rc;

/// The core Tensor type.
/// Wraps a dynamic computational graph node.
#[derive(Clone)]
pub struct Tensor {
    pub(crate) node: Rc<RefCell<Node>>,
}

impl Tensor {
    /// Create a new Tensor from an ndarray, requiring gradients.
    pub fn new(data: ArrayD<f32>, requires_grad: bool) -> Self {
        Tensor {
            node: Rc::new(RefCell::new(Node::new(data, requires_grad))),
        }
    }

    /// Retrieve a copy of the underlying data.
    pub fn data(&self) -> ArrayD<f32> {
        self.node.borrow().data.clone()
    }

    /// Dimensions of the tensor in axis order.
    pub fn shape(&self) -> Vec<usize> {
        self.node.borrow().data.shape().to_vec()
    }

    /// Number of elements (one for a rank-zero scalar).
    pub fn numel(&self) -> usize {
        self.node.borrow().data.len()
    }

    /// Whether operations on this tensor record derivatives.
    pub fn requires_grad(&self) -> bool {
        self.node.borrow().requires_grad
    }

    /// Copy the values into an independent tensor with no gradient history.
    pub fn detach(&self) -> Tensor {
        Tensor::new(self.data(), false)
    }

    /// Retrieve a copy of the accumulated gradients.
    pub fn grad(&self) -> Option<ArrayD<f32>> {
        self.node.borrow().grad.clone()
    }

    /// Zero out the gradients.
    pub fn zero_grad(&self) {
        self.node.borrow_mut().zero_grad();
    }

    /// Differentiate the sum of this tensor's elements.
    pub fn backward(&self) {
        let seed = ArrayD::ones(self.node.borrow().data.raw_dim());
        self.backward_with_grad(seed);
    }

    /// Compute a vector-Jacobian product with a supplied upstream gradient.
    ///
    /// Panics if the gradient shape does not exactly match the output.
    pub fn backward_with_grad(&self, gradient: ArrayD<f32>) {
        crate::autograd::backward(self.clone(), gradient);
    }

    /// Add two tensors together.
    pub fn add(&self, other: &Tensor) -> Tensor {
        let self_data = self.data();
        let other_data = other.data();
        let result_data = &self_data + &other_data;

        let requires_grad = self.node.borrow().requires_grad || other.node.borrow().requires_grad;

        let result_node = Node::new(result_data, requires_grad);
        let mut result_node = result_node;

        if requires_grad {
            let self_clone = self.clone();
            let other_clone = other.clone();
            // Capture operand shapes so broadcast gradients can be reduced back.
            let self_shape = self_data.shape().to_vec();
            let other_shape = other_data.shape().to_vec();
            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                if self_clone.node.borrow().requires_grad {
                    let g = crate::autograd::reduce_grad_to_shape(grad.clone(), &self_shape);
                    self_clone.node.borrow_mut().add_grad(g);
                }
                if other_clone.node.borrow().requires_grad {
                    let g = crate::autograd::reduce_grad_to_shape(grad.clone(), &other_shape);
                    other_clone.node.borrow_mut().add_grad(g);
                }
            }));
            result_node.parents = vec![self.clone(), other.clone()];
        }

        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Multiply two tensors (element-wise).
    pub fn mul(&self, other: &Tensor) -> Tensor {
        let self_data = self.data();
        let other_data = other.data();
        let result_data = &self_data * &other_data;

        let requires_grad = self.node.borrow().requires_grad || other.node.borrow().requires_grad;

        let result_node = Node::new(result_data, requires_grad);
        let mut result_node = result_node;

        if requires_grad {
            let self_clone = self.clone();
            let other_clone = other.clone();
            let self_data_clone = self_data.clone();
            let other_data_clone = other_data.clone();
            let self_shape = self_data.shape().to_vec();
            let other_shape = other_data.shape().to_vec();
            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                if self_clone.node.borrow().requires_grad {
                    let grad_self = grad * &other_data_clone;
                    let g = crate::autograd::reduce_grad_to_shape(grad_self, &self_shape);
                    self_clone.node.borrow_mut().add_grad(g);
                }
                if other_clone.node.borrow().requires_grad {
                    let grad_other = grad * &self_data_clone;
                    let g = crate::autograd::reduce_grad_to_shape(grad_other, &other_shape);
                    other_clone.node.borrow_mut().add_grad(g);
                }
            }));
            result_node.parents = vec![self.clone(), other.clone()];
        }

        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Construct an element-wise op from its value and local derivative.
    /// The derivative receives both the original input and the computed output.
    pub(crate) fn unary_with_grad(
        &self,
        forward: impl Fn(f32) -> f32,
        derivative: impl Fn(f32, f32) -> f32,
    ) -> Tensor {
        let data = self.node.borrow();
        let result = data.data.mapv(forward);
        let local = data.requires_grad.then(|| {
            ndarray::Zip::from(&data.data)
                .and(&result)
                .map_collect(|&x, &y| derivative(x, y))
        });
        let mut node = Node::new(result, data.requires_grad);
        if let Some(local) = local {
            let parent = self.clone();
            node.backward_fn = Some(Box::new(move |grad| {
                parent.node.borrow_mut().add_grad(grad * &local);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Multiply every element by a constant without creating a scalar graph node.
    pub fn scale(&self, factor: f32) -> Tensor {
        self.unary_with_grad(|x| x * factor, |_, _| factor)
    }

    /// Element-wise exponential.
    pub fn exp(&self) -> Tensor {
        self.unary_with_grad(f32::exp, |_, y| y)
    }

    /// Element-wise natural logarithm (defined for positive inputs).
    pub fn ln(&self) -> Tensor {
        self.unary_with_grad(f32::ln, |x, _| x.recip())
    }

    /// Element-wise reciprocal for nonzero values.
    pub fn reciprocal(&self) -> Tensor {
        self.unary_with_grad(f32::recip, |_, y| -y * y)
    }

    /// Compute ln(1 + x) accurately near zero.
    pub fn log1p(&self) -> Tensor {
        self.unary_with_grad(f32::ln_1p, |x, _| (1.0 + x).recip())
    }

    /// Compute exp(x) - 1 accurately near zero.
    pub fn expm1(&self) -> Tensor {
        self.unary_with_grad(f32::exp_m1, |x, _| x.exp())
    }

    /// Element-wise sine in radians.
    pub fn sin(&self) -> Tensor {
        self.unary_with_grad(f32::sin, |x, _| x.cos())
    }

    /// Element-wise cosine in radians.
    pub fn cos(&self) -> Tensor {
        self.unary_with_grad(f32::cos, |x, _| -x.sin())
    }

    /// Element-wise inverse tangent in radians.
    pub fn atan(&self) -> Tensor {
        self.unary_with_grad(f32::atan, |x, _| (1.0 + x * x).recip())
    }

    /// Raise each element to a constant power; use positive inputs for fractional powers.
    pub fn powf(&self, power: f32) -> Tensor {
        self.unary_with_grad(
            |x| x.powf(power),
            |x, _| {
                if power == 0.0 {
                    0.0
                } else {
                    power * x.powf(power - 1.0)
                }
            },
        )
    }

    /// Element-wise square root. The derivative is finite for positive inputs.
    pub fn sqrt(&self) -> Tensor {
        self.unary_with_grad(f32::sqrt, |_, y| 0.5 / y)
    }

    /// Element-wise square, with a single parent in the computation graph.
    pub fn square(&self) -> Tensor {
        self.unary_with_grad(|x| x * x, |x, _| 2.0 * x)
    }

    /// Element-wise absolute value, using a zero subgradient at zero.
    pub fn abs(&self) -> Tensor {
        self.unary_with_grad(f32::abs, |x, _| if x == 0.0 { 0.0 } else { x.signum() })
    }

    /// ReLU activation function.
    pub fn relu(&self) -> Tensor {
        self.unary_with_grad(
            |x| if x > 0.0 { x } else { 0.0 },
            |x, _| if x > 0.0 { 1.0 } else { 0.0 },
        )
    }

    /// Leaky ReLU with finite, nonnegative negative-side slope.
    /// At zero, the derivative uses the negative-side slope.
    pub fn leaky_relu(&self, slope: f32) -> Tensor {
        assert!(
            slope.is_finite() && slope >= 0.0,
            "invalid leaky ReLU slope"
        );
        self.unary_with_grad(
            |x| if x > 0.0 { x } else { slope * x },
            |x, _| if x > 0.0 { 1.0 } else { slope },
        )
    }

    /// Broadcast to the given compatible shape. Backward sums expanded axes.
    pub fn broadcast_to(&self, shape: &[usize]) -> Tensor {
        let data = self.data();
        let original_shape = data.shape().to_vec();
        let result = data
            .broadcast(ndarray::IxDyn(shape))
            .expect("incompatible broadcast shape")
            .to_owned();
        let mut node = Node::new(result, self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            node.backward_fn = Some(Box::new(move |grad| {
                let g = crate::autograd::reduce_grad_to_shape(grad.clone(), &original_shape);
                parent.node.borrow_mut().add_grad(g);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Limit values to a finite interval; use zero derivative at the boundaries.
    pub fn clamp(&self, min: f32, max: f32) -> Tensor {
        assert!(
            min.is_finite() && max.is_finite() && min <= max,
            "invalid clamp bounds"
        );
        self.unary_with_grad(
            |x| x.clamp(min, max),
            |x, _| if x > min && x < max { 1.0 } else { 0.0 },
        )
    }

    /// Insert a singleton dimension at the given axis.
    pub fn unsqueeze(&self, axis: usize) -> Tensor {
        let mut shape = self.shape();
        assert!(axis <= shape.len(), "unsqueeze axis out of bounds");
        shape.insert(axis, 1);
        self.reshape(&shape)
    }

    /// Remove a singleton axis without detaching gradients.
    pub fn squeeze_axis(&self, axis: usize) -> Tensor {
        let mut shape = self.shape();
        assert_eq!(
            shape.get(axis),
            Some(&1),
            "squeeze requires a singleton axis"
        );
        shape.remove(axis);
        self.reshape(&shape)
    }

    /// Flatten all dimensions in logical row-major order, preserving gradients.
    pub fn flatten(&self) -> Tensor {
        self.reshape(&[self.numel()])
    }

    /// Reshape values in logical row-major order without detaching gradients.
    ///
    /// Panics if the requested shape has a different element count.
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        let data = self.data();
        let old_shape = data.raw_dim();
        let result = ArrayD::from_shape_vec(ndarray::IxDyn(shape), data.iter().copied().collect())
            .expect("reshape requires the same element count");
        let mut node = Node::new(result, self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            node.backward_fn = Some(Box::new(move |grad| {
                let g = ArrayD::from_shape_vec(old_shape.clone(), grad.iter().copied().collect())
                    .expect("reshape gradient preserves element count");
                parent.node.borrow_mut().add_grad(g);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Swap the two axes of a matrix; gradients are transposed back.
    pub fn transpose(&self) -> Tensor {
        let data = self.data();
        assert_eq!(data.ndim(), 2, "transpose requires a matrix");
        let mut node = Node::new(data.reversed_axes(), self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            node.backward_fn = Some(Box::new(move |grad| {
                parent
                    .node
                    .borrow_mut()
                    .add_grad(grad.clone().reversed_axes());
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Select indices along an axis, preserving their order and duplicates.
    /// Backward adds contributions from repeated indices.
    pub fn index_select(&self, axis: usize, indices: &[usize]) -> Tensor {
        let data = self.data();
        assert!(axis < data.ndim(), "index_select axis out of bounds");
        assert!(
            indices.iter().all(|&i| i < data.shape()[axis]),
            "index out of range"
        );
        let axis = ndarray::Axis(axis);
        let shape = data.raw_dim();
        let result = data.select(axis, indices);
        let mut node = Node::new(result, self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            let indices = indices.to_vec();
            node.backward_fn = Some(Box::new(move |grad| {
                let mut scattered = ArrayD::zeros(shape.clone());
                for (out_index, &in_index) in indices.iter().enumerate() {
                    let mut destination = scattered.index_axis_mut(axis, in_index);
                    destination += &grad.index_axis(axis, out_index);
                }
                parent.node.borrow_mut().add_grad(scattered);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Select one column per row of a matrix, returning a vector.
    /// Backward scatters gradients into the selected columns.
    pub fn gather_rows(&self, columns: &[usize]) -> Tensor {
        let data = self
            .data()
            .into_dimensionality::<ndarray::Ix2>()
            .expect("gather_rows requires a matrix");
        assert_eq!(
            columns.len(),
            data.nrows(),
            "one column index required per row"
        );
        assert!(
            columns.iter().all(|&col| col < data.ncols()),
            "column index out of range"
        );
        let result = ndarray::Array1::from_iter(
            columns
                .iter()
                .enumerate()
                .map(|(row, &col)| data[[row, col]]),
        )
        .into_dyn();
        let mut node = Node::new(result, self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            let shape = data.dim();
            let columns = columns.to_vec();
            node.backward_fn = Some(Box::new(move |grad| {
                let mut scattered = ndarray::Array2::zeros(shape);
                for (row, &col) in columns.iter().enumerate() {
                    scattered[[row, col]] = grad[[row]];
                }
                parent.node.borrow_mut().add_grad(scattered.into_dyn());
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Matrix multiplication (assumes 2D tensors).
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let self_data = self.data();
        let other_data = other.data();

        let self_2d = self_data
            .into_dimensionality::<ndarray::Ix2>()
            .expect("matmul requires 2D tensors");
        let other_2d = other_data
            .into_dimensionality::<ndarray::Ix2>()
            .expect("matmul requires 2D tensors");

        let result_data = self_2d.dot(&other_2d).into_dyn();
        let requires_grad = self.node.borrow().requires_grad || other.node.borrow().requires_grad;

        let mut result_node = Node::new(result_data, requires_grad);

        if requires_grad {
            let self_clone = self.clone();
            let other_clone = other.clone();
            let self_2d_clone = self_2d.clone();
            let other_2d_clone = other_2d.clone();

            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                let grad_2d = grad.clone().into_dimensionality::<ndarray::Ix2>().unwrap();

                if self_clone.node.borrow().requires_grad {
                    let grad_self = grad_2d.dot(&other_2d_clone.t()).into_dyn();
                    self_clone.node.borrow_mut().add_grad(grad_self);
                }
                if other_clone.node.borrow().requires_grad {
                    let grad_other = self_2d_clone.t().dot(&grad_2d).into_dyn();
                    other_clone.node.borrow_mut().add_grad(grad_other);
                }
            }));
            result_node.parents = vec![self.clone(), other.clone()];
        }

        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Element-wise division `self / other`, with broadcasting.
    pub fn div(&self, other: &Tensor) -> Tensor {
        let numerator = self.data();
        let denominator = other.data();
        let quotient = &numerator / &denominator;
        let mut node = Node::new(
            quotient.clone(),
            self.requires_grad() || other.requires_grad(),
        );
        if node.requires_grad {
            let left = self.clone();
            let right = other.clone();
            let left_shape = numerator.shape().to_vec();
            let right_shape = denominator.shape().to_vec();
            node.backward_fn = Some(Box::new(move |grad| {
                if left.requires_grad() {
                    let g = crate::autograd::reduce_grad_to_shape(grad / &denominator, &left_shape);
                    left.node.borrow_mut().add_grad(g);
                }
                if right.requires_grad() {
                    let g = -(grad * &quotient) / &denominator;
                    let g = crate::autograd::reduce_grad_to_shape(g, &right_shape);
                    right.node.borrow_mut().add_grad(g);
                }
            }));
            node.parents = vec![self.clone(), other.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Element-wise subtraction `self - other` (with broadcasting).
    pub fn sub(&self, other: &Tensor) -> Tensor {
        let self_data = self.data();
        let other_data = other.data();
        let result_data = &self_data - &other_data;
        let requires_grad = self.node.borrow().requires_grad || other.node.borrow().requires_grad;
        let mut result_node = Node::new(result_data, requires_grad);

        if requires_grad {
            let self_clone = self.clone();
            let other_clone = other.clone();
            let self_shape = self_data.shape().to_vec();
            let other_shape = other_data.shape().to_vec();
            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                if self_clone.node.borrow().requires_grad {
                    let g = crate::autograd::reduce_grad_to_shape(grad.clone(), &self_shape);
                    self_clone.node.borrow_mut().add_grad(g);
                }
                if other_clone.node.borrow().requires_grad {
                    let g = crate::autograd::reduce_grad_to_shape(-grad.clone(), &other_shape);
                    other_clone.node.borrow_mut().add_grad(g);
                }
            }));
            result_node.parents = vec![self.clone(), other.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Sum along one axis, removing that dimension from the output.
    pub fn sum_axis(&self, axis: usize) -> Tensor {
        let data = self.data();
        assert!(axis < data.ndim(), "sum_axis axis out of bounds");
        let axis = ndarray::Axis(axis);
        let shape = data.raw_dim();
        let mut node = Node::new(data.sum_axis(axis), self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            node.backward_fn = Some(Box::new(move |grad| {
                let expanded = grad.view().insert_axis(axis);
                let g = expanded
                    .broadcast(shape.clone())
                    .expect("sum gradient shape")
                    .to_owned();
                parent.node.borrow_mut().add_grad(g);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }

    /// Sum of all elements, returning a scalar (shape `[1]`) tensor.
    pub fn sum(&self) -> Tensor {
        let self_data = self.data();
        let total = self_data.sum();
        let result_data = ndarray::Array::from_elem((1,), total).into_dyn();
        let requires_grad = self.node.borrow().requires_grad;
        let mut result_node = Node::new(result_data, requires_grad);

        if requires_grad {
            let self_clone = self.clone();
            let self_shape = self_data.shape().to_vec();
            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                if self_clone.node.borrow().requires_grad {
                    // d(sum)/d(x_i) = 1, so each element gets the upstream scalar.
                    let g = ArrayD::from_elem(self_shape.clone(), grad[[0]]);
                    self_clone.node.borrow_mut().add_grad(g);
                }
            }));
            result_node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Mean along one axis, removing that dimension from the output.
    ///
    /// Panics if the axis is invalid or contains no elements.
    pub fn mean_axis(&self, axis: usize) -> Tensor {
        let shape = self.shape();
        let length = *shape.get(axis).expect("mean_axis axis out of bounds");
        assert!(length > 0, "mean_axis requires a nonempty axis");
        self.sum_axis(axis).scale(1.0 / length as f32)
    }

    /// Mean of all elements, returning a scalar (shape `[1]`) tensor.
    ///
    /// Panics if the input contains no elements.
    pub fn mean(&self) -> Tensor {
        let self_data = self.data();
        assert!(!self_data.is_empty(), "mean requires a nonempty tensor");
        let n = self_data.len() as f32;
        let result_data = ndarray::Array::from_elem((1,), self_data.sum() / n).into_dyn();
        let requires_grad = self.node.borrow().requires_grad;
        let mut result_node = Node::new(result_data, requires_grad);

        if requires_grad {
            let self_clone = self.clone();
            let self_shape = self_data.shape().to_vec();
            result_node.backward_fn = Some(Box::new(move |grad: &ArrayD<f32>| {
                if self_clone.node.borrow().requires_grad {
                    let g = ArrayD::from_elem(self_shape.clone(), grad[[0]] / n);
                    self_clone.node.borrow_mut().add_grad(g);
                }
            }));
            result_node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(result_node)),
        }
    }

    /// Numerically stable softplus, log(1 + exp(x)).
    pub fn softplus(&self) -> Tensor {
        self.unary_with_grad(
            |x| x.max(0.0) + (-x.abs()).exp().ln_1p(),
            |x, _| {
                let e = (-x.abs()).exp();
                if x >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                }
            },
        )
    }

    /// Sigmoid activation `1 / (1 + e^-x)`.
    pub fn sigmoid(&self) -> Tensor {
        self.unary_with_grad(
            |x| {
                let e = (-x.abs()).exp();
                if x >= 0.0 {
                    1.0 / (1.0 + e)
                } else {
                    e / (1.0 + e)
                }
            },
            |x, _| {
                let e = (-x.abs()).exp();
                e / (1.0 + e).powi(2)
            },
        )
    }

    /// Hyperbolic tangent activation.
    pub fn tanh(&self) -> Tensor {
        self.unary_with_grad(f32::tanh, |_, y| 1.0 - y * y)
    }

    /// Normalize finite logits into probabilities along a nonempty axis.
    pub fn softmax(&self, axis: usize) -> Tensor {
        self.log_softmax(axis).exp()
    }

    /// Log-normalize logits along an axis using a max-shifted log-sum-exp.
    ///
    /// The axis must be in bounds and nonempty. Logits should be finite.
    pub fn log_softmax(&self, axis: usize) -> Tensor {
        let mut data = self.data();
        assert!(axis < data.ndim(), "log_softmax axis out of bounds");
        assert!(
            data.shape()[axis] > 0,
            "log_softmax requires a nonempty axis"
        );
        let axis = ndarray::Axis(axis);
        for mut lane in data.lanes_mut(axis) {
            let max = lane.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            lane.mapv_inplace(|x| x - max);
            let log_sum = lane.iter().map(|x| x.exp()).sum::<f32>().ln();
            lane.mapv_inplace(|x| x - log_sum);
        }
        let mut node = Node::new(data, self.requires_grad());
        if node.requires_grad {
            let parent = self.clone();
            let probabilities = node.data.mapv(f32::exp);
            node.backward_fn = Some(Box::new(move |grad| {
                let total = grad.sum_axis(axis).insert_axis(axis);
                let g = grad - &(&probabilities * &total);
                parent.node.borrow_mut().add_grad(g);
            }));
            node.parents = vec![self.clone()];
        }
        Tensor {
            node: Rc::new(RefCell::new(node)),
        }
    }
}
