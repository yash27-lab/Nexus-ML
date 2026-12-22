use ndarray::{ArrayD, Axis};
use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

use crate::tensor::Tensor;

pub(crate) type BackwardFn = Box<dyn Fn(&ArrayD<f32>)>;

pub(crate) struct Node {
    pub(crate) data: ArrayD<f32>,
    pub(crate) grad: Option<ArrayD<f32>>,
    pub(crate) requires_grad: bool,
    pub(crate) backward_fn: Option<BackwardFn>,
    pub(crate) parents: Vec<Tensor>,
}

impl Node {
    pub(crate) fn new(data: ArrayD<f32>, requires_grad: bool) -> Self {
        Node {
            data,
            grad: None,
            requires_grad,
            backward_fn: None,
            parents: vec![],
        }
    }

    pub(crate) fn zero_grad(&mut self) {
        self.grad = None;
    }

    pub(crate) fn add_grad(&mut self, grad: ArrayD<f32>) {
        assert_eq!(self.data.shape(), grad.shape(), "gradient shape mismatch");
        if let Some(ref mut current_grad) = self.grad {
            *current_grad += &grad;
        } else {
            self.grad = Some(grad);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Node;
    use ndarray::array;

    #[test]
    #[should_panic(expected = "gradient shape mismatch")]
    fn rejects_broadcastable_gradient() {
        let mut node = Node::new(array![1.0, 2.0].into_dyn(), true);
        node.add_grad(array![1.0].into_dyn());
    }
}

/// Reduces a (possibly broadcast) gradient back to `target_shape` by summing over
/// the axes that were broadcast during the forward op.
///
/// When the forward op broadcasts an operand (e.g. adding a `[1, out]` bias to a
/// `[batch, out]` activation), the upstream gradient has the *broadcast* shape.
/// The gradient w.r.t. the original operand is the sum over the expanded axes —
/// skipping this both produces wrong gradients and corrupts parameter shapes.
pub(crate) fn reduce_grad_to_shape(grad: ArrayD<f32>, target_shape: &[usize]) -> ArrayD<f32> {
    let mut g = grad;
    // Sum out any extra leading dimensions the broadcast added.
    while g.ndim() > target_shape.len() {
        g = g.sum_axis(Axis(0));
    }
    // Sum (keeping the dimension) over axes that were size 1 in the target but
    // were expanded by broadcasting.
    for (axis, &dim) in target_shape.iter().enumerate() {
        if dim == 1 && g.shape()[axis] != 1 {
            g = g.sum_axis(Axis(axis)).insert_axis(Axis(axis));
        }
    }
    g
}

pub(crate) fn backward(root: Tensor, seed: ArrayD<f32>) {
    assert_eq!(
        seed.shape(),
        root.node.borrow().data.shape(),
        "upstream gradient must match output shape"
    );
    if !root.node.borrow().requires_grad {
        return;
    }

    let mut topo = vec![];
    let mut visited = HashSet::new();

    // Explicit enter/exit frames preserve postorder even with shared parents.
    let mut stack = vec![(root.clone(), false)];
    while let Some((tensor, expanded)) = stack.pop() {
        if expanded {
            topo.push(tensor);
        } else if visited.insert(Rc::as_ptr(&tensor.node)) {
            stack.push((tensor.clone(), true));
            for parent in tensor.node.borrow().parents.iter().rev() {
                stack.push((parent.clone(), false));
            }
        }
    }
    topo.reverse();

    // Intermediate gradients belong to this traversal, not earlier passes.
    // Leaf gradients, in contrast, accumulate until explicitly cleared.
    for tensor in &topo {
        let mut node = tensor.node.borrow_mut();
        if node.backward_fn.is_some() {
            node.zero_grad();
        }
    }

    // Seed the root gradient, accumulating when the root itself is a leaf.
    root.node.borrow_mut().add_grad(seed);

    for tensor in topo {
        let node = tensor.node.borrow();
        if let Some(ref backward_fn) = node.backward_fn {
            if let Some(ref grad) = node.grad {
                backward_fn(grad);
            }
        }
    }
}
