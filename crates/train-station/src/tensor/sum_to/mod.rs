use crate::ReduceOptions;
use crate::error::{ErrorKind, TensorError};
use crate::operation::shape::fits_target;
use crate::tensor::Tensor;

impl Tensor {
    /// Sums the broadcast axes down to shape `size` (`torch.Tensor.sum_to_size`), recording
    /// gradient history.
    ///
    /// `size` must broadcast to exactly this tensor's shape. An equal shape returns a handle
    /// to the same value; an empty `size` is [`Self::sum`]; any other target reduces with
    /// [`Self::sum_dims`], including its integer promotion rules.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] if `size` cannot broadcast to this tensor's shape; otherwise the
    /// errors of the underlying reduction and reshape.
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
