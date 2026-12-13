//! Applying operations to a tensor and the in-place dtype checks and snapshot commit.

use crate::error::{ErrorKind, TensorError};
use crate::operation::{FromTensors, Operation, Promotion};
use crate::runtime::DeviceLabel;
use crate::tensor::{Tensor, rebind};

impl Tensor {
    /// Applies `operation` to this tensor.
    ///
    /// Pure operations follow the runtime's deferral policy; effects realize before
    /// returning.
    ///
    /// # Errors
    ///
    /// Fails if the operands belong to different runtimes, the operation is not registered, output
    /// inference fails, or the output arity does not match. Effects and calls under
    /// [`DeferralPolicy::immediate`](crate::runtime::DeferralPolicy::immediate) also propagate
    /// realization failures.
    pub fn apply<O: Operation>(&self, operation: O) -> Result<O::Output, TensorError>
    where
        O::Output: FromTensors,
    {
        self.apply_inputs(operation, &[])
    }

    /// Applies `operation` to this tensor followed by `others`.
    ///
    /// Deferral and realization follow [`Self::apply`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::apply`].
    pub fn apply_inputs<O: Operation>(
        &self,
        operation: O,
        others: &[&Tensor],
    ) -> Result<O::Output, TensorError>
    where
        O::Output: FromTensors,
    {
        let tensors: crate::consist::Consist<_> = std::iter::once(self)
            .chain(others.iter().copied())
            .collect();
        crate::operation::apply_operation(operation, tensors.as_ref())
    }

    /// Public view/replay boundaries observe failures under the immediate policy.
    #[inline]
    pub(crate) fn finish_immediate(self) -> Result<Self, TensorError> {
        if crate::runtime::DeferralPolicy::for_runtime(self.value().runtime()).is_immediate() {
            self.eval()?;
        }

        Ok(self)
    }

    /// An in-place binary update may not change this tensor's dtype: `f64.add_(f32)` promotes
    /// to this dtype, `f32.add_(f64)` would widen it and fails before anything is built. A
    /// rank-zero `other` does not outrank this tensor inside a category, so `f32.add_(f64
    /// scalar)` keeps `F32`.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] when the promoted dtype differs from this tensor's.
    #[inline]
    pub(crate) fn check_inplace_dtype(
        &self,
        operation: &str,
        other: &Tensor,
    ) -> Result<(), TensorError> {
        if self.value().dtype() == other.value().dtype() {
            return Ok(());
        }

        let catalog = self.value().runtime().catalog();
        let own = self.dtype().identity();
        let result = catalog.result_dtype(
            Promotion::Pairwise,
            [
                (own, self.rank() == 0),
                (other.dtype().identity(), other.rank() == 0),
            ],
        );

        match result {
            Some(promoted) if promoted != own => Err(TensorError::new(
                crate::ErrorKind::Dtype,
                format!(
                    "{operation}(): target shape {:?}, dtype {}; source shape {:?}, dtype {}; computed dtype {}; in-place update cannot change dtype",
                    self.shape(),
                    self.dtype().name(),
                    other.shape(),
                    other.dtype().name(),
                    promoted.name
                ),
            )),
            _ => Ok(()),
        }
    }

    /// The in-place check of `add_`, `sub_` and `mul_`, which follow ATen's `canCast`: the
    /// operation computes in the promoted dtype and [`Self::cast_inplace_result`] converts the
    /// result to this tensor's dtype. A real float target therefore accepts a wider real float
    /// (`f32.add_(f64)`) and a complex target a wider complex (`c64.add_(c128)`, or a dimensioned
    /// `f64` source, which promotes to `c128`) and an integer target a wider integer
    /// (`i32.add_(i64)`, which wraps into the target), while a complex source into a real
    /// target, a float into an integer, any integer into Bool and any other change of category
    /// stay refused. The other in-place operations keep
    /// [`Self::check_inplace_dtype`].
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Dtype`] when the promoted dtype differs from this tensor's and is not a real
    /// float beside a real float target, a complex beside a complex target or an integer beside an
    /// integer target; [`ErrorKind::Shape`] first when the shapes do not broadcast or the broadcast
    /// would expand this tensor, as ATen reports it before the cast.
    #[inline]
    pub(crate) fn check_inplace_cast_dtype(
        &self,
        operation: &str,
        other: &Tensor,
    ) -> Result<(), TensorError> {
        if self.value().dtype() == other.value().dtype() {
            return Ok(());
        }

        let catalog = self.value().runtime().catalog();
        let promoted = catalog.result_dtype(
            Promotion::Pairwise,
            [
                (self.dtype().identity(), self.rank() == 0),
                (other.dtype().identity(), other.rank() == 0),
            ],
        );

        if promoted.is_none_or(|dtype| dtype == self.dtype().identity()) {
            return Ok(());
        }

        let is_same_category = promoted
            .and_then(|identity| catalog.lookup_dtype(identity))
            .and_then(|id| catalog.dtype(id))
            .is_some_and(|dtype| {
                let (promoted, target) = (dtype.caps(), self.dtype().caps());
                (promoted.real_float && target.real_float)
                    || (promoted.complex && target.complex)
                    || (promoted.integer && target.integer)
            });

        if is_same_category {
            return Ok(());
        }

        self.refuse_inplace_float_quotient(operation, other)
    }

    /// The error of an out-of-place binary call whose operand dtype is outside the operation's
    /// domain (two Bools have no truncating quotient): ATen builds the broadcast before it looks
    /// for a kernel, so operands that do not broadcast report the shape instead. Any other
    /// error, and a dtype error for operands that do broadcast, is returned unchanged. Runs only
    /// after a failure.
    #[cold]
    pub(crate) fn shape_before_dtype(
        &self,
        operation: &str,
        (other, error): (&Tensor, TensorError),
    ) -> TensorError {
        if error.kind() != crate::ErrorKind::Dtype {
            return error;
        }
        match crate::ops::shared::broadcast::infer_broadcast(self.shape(), other.shape(), 1) {
            Err(shape_error) => self.inplace_input_error(operation, (other, shape_error)),
            Ok(_) => error,
        }
    }

    /// The shape check ATen makes before it evaluates an in-place binary operation: `other` must
    /// broadcast with this tensor and the broadcast may not expand this tensor.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the shapes do not broadcast or the broadcast is not this tensor's
    /// shape.
    #[inline]
    pub(crate) fn check_inplace_extent(
        &self,
        operation: &str,
        other: &Tensor,
    ) -> Result<(), TensorError> {
        let broadcast =
            crate::ops::shared::broadcast::infer_broadcast(self.shape(), other.shape(), 1)
                .map_err(|error| self.inplace_input_error(operation, (other, error)))?;

        if broadcast.shape() != self.shape() {
            return Err(TensorError::new(
                crate::ErrorKind::Shape,
                format!(
                    "{operation}(): target shape {:?}, dtype {}; source shape {:?}, dtype {}; broadcast shape {:?}; in-place update cannot expand the target",
                    self.shape(),
                    self.dtype().name(),
                    other.shape(),
                    other.dtype().name(),
                    broadcast.shape()
                ),
            ));
        }

        Ok(())
    }

    /// The refusal of an in-place update that writes nothing: `div_` on an integer or Bool target
    /// (true division always yields a float, which ATen's `canCast` refuses to write into an
    /// integer or Bool tensor), a Bool target of `div_trunc_` (no kernel for the Bool quotient)
    /// and the cast [`Self::check_inplace_cast_dtype`] refuses. Every source is refused here,
    /// before any quotient is evaluated. ATen infers the broadcast first: a source that does not
    /// broadcast to this shape, or would expand it, reports the shape.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`] when the shapes do not broadcast or the broadcast is not this tensor's
    /// shape, otherwise [`ErrorKind::Dtype`].
    #[inline]
    pub(crate) fn refuse_inplace_float_quotient(
        &self,
        operation: &str,
        other: &Tensor,
    ) -> Result<(), TensorError> {
        self.check_inplace_extent(operation, other)?;
        Err(TensorError::new(
            crate::ErrorKind::Dtype,
            format!(
                "{operation}(): target shape {:?}, dtype {}; source shape {:?}, dtype {}; in-place update cannot change dtype",
                self.shape(),
                self.dtype().name(),
                other.shape(),
                other.dtype().name()
            ),
        ))
    }

    /// Converts an in-place `result` to this tensor's dtype once [`Self::check_inplace_cast_dtype`]
    /// admitted it: a result computed in a wider float or complex rounds once into the target and
    /// a wider integer wraps (two's complement) into it.
    ///
    /// # Errors
    ///
    /// The cast's errors; none for a real float or a complex pair.
    #[inline]
    pub(crate) fn cast_inplace_result(&self, result: Tensor) -> Result<Tensor, TensorError> {
        if result.dtype().identity() == self.dtype().identity() {
            return Ok(result);
        }

        // A wider integer keeps its low bits (ATen's cast of a computed result); a float or
        // complex pair rounds and never rejects, so the mode only decides the integer pair.
        let mode = if self.dtype().caps().integer {
            crate::CastMode::Truncate
        } else {
            crate::CastMode::Exact
        };

        result.cast_with(self.dtype(), crate::CastOptions { mode })
    }

    /// The in-place update of the bitwise and shift operations, which follow ATen's `canCast`: an
    /// integer target accepts a wider integer operand (the result computed in the promoted dtype
    /// wraps into the target), a Bool target and any change of category are refused, and a pair
    /// `op` itself refuses (an unsigned 16-, 32- or 64-bit integer beside another dtype) reports
    /// that error before anything is written.
    ///
    /// # Errors
    ///
    /// As [`Self::check_inplace_cast_dtype`] and `op`.
    pub(crate) fn update_integer_inplace<F>(
        &mut self,
        (operation, op): (&str, F),
        other: &Tensor,
    ) -> Result<(), TensorError>
    where
        F: FnOnce(&Tensor, &Tensor) -> Result<Tensor, TensorError>,
    {
        self.check_inplace_cast_dtype(operation, other)?;
        crate::gradtrack::pilot(self)?;
        let result = op(self, other)?;
        let result = self.cast_inplace_result(result)?;

        self.commit_snapshot(operation, result)
    }

    #[cold]
    fn inplace_input_error(
        &self,
        operation: &str,
        (source, error): (&Tensor, TensorError),
    ) -> TensorError {
        let devices = [self.device().identity(), source.device().identity()];
        // Devices are named only when they can explain the failure.
        let device = |identity| {
            if error.kind() == ErrorKind::Device || devices[0] != devices[1] {
                format!(", device {}", DeviceLabel::new(identity, &devices))
            } else {
                String::new()
            }
        };

        TensorError::new(
            error.kind(),
            format!(
                "{operation}(): target shape {:?}, dtype {}{}; source/result shape {:?}, dtype {}{}; {}",
                self.shape(),
                self.dtype().name(),
                device(devices[0]),
                source.shape(),
                source.dtype().name(),
                device(devices[1]),
                error.message()
            ),
        )
    }

    /// Evaluate `result` to completion, then rebind this handle.
    ///
    /// The inferred result must match this tensor's shape, dtype, and device.
    /// Evaluation failure leaves the previous handle unchanged. The caller has
    /// already run the leaf-mutation `pilot`; nothing between it and the rebind
    /// can change the state it checked.
    pub(crate) fn commit_snapshot(
        &mut self,
        operation: &str,
        result: Tensor,
    ) -> Result<(), TensorError> {
        if result.shape() != self.shape() {
            return Err(self.inplace_input_error(
                operation,
                (
                    &result,
                    TensorError::new(ErrorKind::Shape, "in-place update cannot expand the target"),
                ),
            ));
        }

        if result.dtype().identity() != self.dtype().identity() {
            return Err(self.inplace_input_error(
                operation,
                (
                    &result,
                    TensorError::new(ErrorKind::Dtype, "in-place update cannot change dtype"),
                ),
            ));
        }

        if result.device().identity() != self.device().identity() {
            return Err(self.inplace_input_error(
                operation,
                (
                    &result,
                    TensorError::new(ErrorKind::Device, "in-place update cannot change device"),
                ),
            ));
        }

        result.eval()?;
        rebind(self, result);
        Ok(())
    }
}
