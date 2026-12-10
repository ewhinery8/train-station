use crate::ReduceOptions;
use crate::error::{ErrorKind, TensorError};
use crate::operation::shape::fits_target;
use crate::tensor::Tensor;

impl Tensor {
    /// Sum broadcast axes to `size`, preserving differentiation history.
    /// The target must broadcast to exactly this tensor's shape. Equal non-scalar
    /// shapes return a handle to the same value. A scalar target uses `sum`;
    /// other reductions use `sum_dims`, including their integer promotion rules.
    ///
    /// # Errors
    /// `Shape` for a target that cannot broadcast to the source; otherwise the
    /// ordinary reduction or view errors for this dtype, device and runtime.
    pub fn sum_to_size(&self, size: &[usize]) -> Result<Self, TensorError> {
        if !fits_target(size, self.shape()) {
            return Err(TensorError::new(
                ErrorKind::Shape,
                "sum_to_size target must broadcast to the source shape",
            ));
        }
        if size.is_empty() {
            return self.sum();
        }
        if size == self.shape() {
            return self.clone().finish_immediate();
        }

        let leading = self.rank() - size.len();
        let axes: Vec<isize> = self
            .shape()
            .iter()
            .enumerate()
            .filter_map(|(axis, &extent)| {
                (axis < leading || (size[axis - leading] == 1 && extent != 1))
                    .then_some(axis as isize)
            })
            .collect();

        self.sum_dims(&ReduceOptions::new(axes, true))?
            .reshape(size)
    }
}

#[cfg(test)]
mod tests;
