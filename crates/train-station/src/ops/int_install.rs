//! Registers the integer kernels of the operations that run on integers.

use crate::error::TensorError;
use crate::runtime::RuntimeBuilder;

/// Registers the integer kernels of the operations that run on integers: add, sub, mul, div,
/// fmod, remainder and the six comparisons, then the operations that exist only for integers
/// (`div_trunc`, the bitwise family and the shifts) with their kernels. The first group is
/// installed already; each kernel is in the integral band, so a floating call never walks it.
pub(crate) fn install_integer_family(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    super::install::install_add_int(builder)?;
    super::install::install_sub_int(builder)?;
    super::install::install_mul_int(builder)?;
    super::install::install_eq_int(builder)?;
    super::install::install_ne_int(builder)?;
    super::install::install_lt_int(builder)?;
    super::install::install_le_int(builder)?;
    super::install::install_gt_int(builder)?;
    super::install::install_ge_int(builder)?;
    super::install::install_div_int(builder)?;
    super::install::install_fmod_int(builder)?;
    super::install::install_remainder_int(builder)?;
    super::div_floor::install_div_floor_int(builder)?;
    super::install::install_div_trunc(builder)?;
    super::install::install_bitwise_and(builder)?;
    super::install::install_bitwise_or(builder)?;
    super::install::install_bitwise_xor(builder)?;
    super::install::install_bitwise_not(builder)?;
    super::install::install_shift_left(builder)?;
    super::install::install_shift_right(builder)?;
    super::shared::int::reduce::install(builder)
}
