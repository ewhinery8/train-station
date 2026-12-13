//! Operand dimensions, output shape and kernel job extents for linear.

use crate::error::{ErrorKind, TensorError};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::INLINE_RANK;
use crate::runtime::CPU_DEVICE;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) struct LinearDims {
    pub weight_vector: bool,
    pub n: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum BiasKind {
    Scalar,
    NonScalar,
}

type LinearOperands<'a> = (
    TensorSpec<&'a Layout>,
    TensorSpec<&'a Layout>,
    Option<TensorSpec<&'a Layout>>,
);

pub(super) fn linear_inputs<'a>(
    inputs: &'a [TensorSpec<&'a Layout>],
) -> Result<LinearOperands<'a>, TensorError> {
    match inputs {
        [input, weight] => Ok((*input, *weight, None)),
        [input, weight, bias] => Ok((*input, *weight, Some(*bias))),
        _ => Err(TensorError::new(
            ErrorKind::Shape,
            "linear requires input, weight, and an optional bias",
        )),
    }
}

pub(super) fn require_cpu(spec: TensorSpec<&Layout>) -> Result<(), TensorError> {
    if spec.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, "linear requires cpu"));
    }
    Ok(())
}

pub(super) fn linear_dims(input: &[usize], weight: &[usize]) -> Result<LinearDims, TensorError> {
    if input.is_empty() {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "linear input must have a feature axis",
        ));
    }

    let k = input[input.len() - 1];
    match weight {
        [features] => {
            if *features != k {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "linear weight features differ from the input",
                ));
            }
            Ok(LinearDims {
                weight_vector: true,
                n: 1,
            })
        }
        [n, features] => {
            if *features != k {
                return Err(TensorError::new(
                    ErrorKind::Shape,
                    "linear weight features differ from the input",
                ));
            }
            Ok(LinearDims {
                weight_vector: false,
                n: *n,
            })
        }
        _ => Err(TensorError::new(
            ErrorKind::Shape,
            "linear weight must be rank 1 or 2",
        )),
    }
}

pub(super) fn bias_kind(
    bias: Option<TensorSpec<&Layout>>,
    input: &Layout,
    output: &Layout,
) -> Result<Option<BiasKind>, TensorError> {
    let Some(bias) = bias else {
        return Ok(None);
    };
    if output.rank() < input.rank() && bias_is_fused(input, bias.layout) {
        return Err(TensorError::new(
            ErrorKind::Shape,
            "linear with a fused bias requires a matrix weight",
        ));
    }
    if bias.rank() == 0 {
        return Ok(Some(BiasKind::Scalar));
    }
    if output.rank() == input.rank() && bias.shape() == &output.shape()[output.rank() - 1..] {
        return Ok(Some(BiasKind::NonScalar));
    }
    bias_layout(input, bias.layout, output)?;
    Ok(Some(BiasKind::NonScalar))
}

/// ATen's addmm path validates bias against the flattened matrix, before unflattening.
pub(super) fn bias_is_fused(input: &Layout, bias: &Layout) -> bool {
    input.rank() == 2
        || (input.is_contiguous()
            && bias.is_contiguous()
            && (bias.rank() == 1 || bias.shape().iter().filter(|&&size| size != 1).count() == 1))
}

pub(super) fn bias_layout(
    input: &Layout,
    bias: &Layout,
    output: &Layout,
) -> Result<Layout, TensorError> {
    if bias_is_fused(input, bias) {
        let prefix = &input.shape()[..input.rank() - 1];
        let rows = if prefix.contains(&0) {
            0
        } else {
            prefix.iter().try_fold(1usize, |total, &size| {
                total.checked_mul(size).ok_or_else(|| {
                    TensorError::new(ErrorKind::Shape, "linear row count overflowed")
                })
            })?
        };
        bias.expand(&[rows, output.shape().last().copied().unwrap_or(1)])
    } else {
        bias.expand(output.shape())
    }
}

/// The packed incumbent accepts only a scalar or one output-feature vector.
pub(super) fn simple_bias(inputs: &[TensorSpec<&Layout>]) -> bool {
    inputs.get(2).is_none_or(|bias| {
        bias.rank() == 0 || (inputs[1].rank() == 2 && bias.shape() == &inputs[1].shape()[..1])
    })
}

pub(super) fn infer_layout(
    input: &[usize],
    dims: LinearDims,
    element_stride: usize,
) -> Result<Layout, TensorError> {
    let rank = output_rank(input.len(), dims.weight_vector);
    if rank <= INLINE_RANK {
        let mut shape = [0usize; INLINE_RANK];
        write_output(input, dims, &mut shape[..rank]);
        Layout::from_shape(&shape[..rank], element_stride)
    } else {
        let mut shape = vec![0usize; rank];
        write_output(input, dims, &mut shape);
        Layout::from_shape(&shape, element_stride)
    }
}

fn output_rank(input_rank: usize, weight_vector: bool) -> usize {
    if weight_vector {
        input_rank - 1
    } else {
        input_rank
    }
}

fn write_output(input: &[usize], dims: LinearDims, dest: &mut [usize]) {
    if dims.weight_vector {
        dest.copy_from_slice(&input[..input.len() - 1]);
        return;
    }
    dest[..input.len() - 1].copy_from_slice(&input[..input.len() - 1]);
    dest[input.len() - 1] = dims.n;
}

pub(super) fn linear_output_equals(inputs: &[TensorSpec<&Layout>], out: &[usize]) -> bool {
    let Ok((input, weight, bias)) = linear_inputs(inputs) else {
        return false;
    };
    let Ok(dims) = linear_dims(input.shape(), weight.shape()) else {
        return false;
    };

    let rank = output_rank(input.rank(), dims.weight_vector);

    if out.len() != rank {
        return false;
    }

    let matches = if dims.weight_vector {
        out == &input.shape()[..input.rank() - 1]
    } else {
        out[..rank - 1] == input.shape()[..input.rank() - 1] && out[rank - 1] == dims.n
    };

    if !matches {
        return false;
    }

    if simple_bias(inputs) {
        return bias.is_none() || !dims.weight_vector || input.rank() != 2;
    }

    infer_layout(input.shape(), dims, input.layout.element_stride())
        .is_ok_and(|output| bias_kind(bias, input.layout, &output).is_ok())
}

pub(super) fn linear_jobs(input: &Layout, out: &Layout) -> usize {
    if out.numel() == 0 {
        return 0;
    }

    let rows = if input.rank() <= 1 {
        1
    } else {
        input.shape()[input.rank() - 2]
    };

    let batch = if input.rank() <= 2 {
        1
    } else {
        input.shape()[..input.rank() - 2].iter().product()
    };

    batch.saturating_mul(rows.max(1))
}

/// `(batch, rows, columns, k)` of the products the drivers run: one product over every
/// leading index of the input when its leading axes fold.
pub(super) fn linear_shape(
    input: &Layout,
    weight: &Layout,
    out: &Layout,
) -> (usize, usize, usize, usize) {
    let k = input.shape().last().copied().unwrap_or(0);
    let weight_vector = weight.rank() == 1;
    let columns = if weight_vector {
        1
    } else {
        weight.shape().first().copied().unwrap_or(0)
    };

    if out.numel() != 0
        && let Some((rows, _)) = crate::ops::matmul::folded_rows(input, out)
    {
        return (1, rows, columns, k);
    }

    let rows = if input.rank() <= 1 {
        1
    } else {
        input.shape()[input.rank() - 2]
    };

    let batch = if out.numel() == 0 {
        0
    } else if input.rank() <= 2 {
        1
    } else {
        input.shape()[..input.rank() - 2].iter().product()
    };

    (batch, rows, columns, k)
}
