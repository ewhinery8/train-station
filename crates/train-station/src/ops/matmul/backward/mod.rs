//! Matmul VJP: rank-1 restore, batch unbroadcast, then source ranks.
//!
//! Legacy and requested paths share one product formula. Only requested sides
//! construct a product. A right operand that carries none of the cotangent's batch takes
//! one contraction over every batch element (the batch folds into the contracted rows),
//! not a product per element and a reduction. A left operand keeps the product per element
//! and the reduction: folding it would copy the right operand into `(batch, column)` order.

use crate::dtype::F32_DTYPE;
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to,
};
use crate::layout::Layout;
use crate::ops::shared::half_reduce::is_half;
use crate::tensor::Tensor;

use super::Matmul;

impl Differentiation for Matmul {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(2), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(2);
    const REQUESTED: Option<RequestedDifferentiation<Matmul>> = Some(RequestedDifferentiation {
        save: matmul_save,
        vjp: matmul_requested,
    });

    const HIGHER_ORDER: bool = true;
    fn vjp_graph(
        _: &Self::Attributes,
        request: crate::gradtrack::HigherOrderVjp<'_>,
    ) -> Result<Vec<InputGradient>, TensorError> {
        let gy = &request.cotangents()[0];
        let left = request
            .saved(SavedOrigin::input(0))
            .expect("matmul input layout");
        let right = request
            .saved(SavedOrigin::input(1))
            .expect("matmul input layout");
        let contract = contract_of(gy, left.layout(), right.layout())?;

        request.map(|ordinal| {
            if ordinal == 0 {
                left_input_gradient::<true>(
                    &contract,
                    &request.tensor(SavedOrigin::input(1))?,
                    left.layout(),
                )
            } else {
                right_input_gradient::<true>(
                    &contract,
                    &request.tensor(SavedOrigin::input(0))?,
                    right.layout(),
                )
            }
        })
    }

    fn vjp(
        _attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangents
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "matmul cotangent is missing"))?;
        let left = saved[0].tensor()?;
        let right = saved[1].tensor()?;
        let contract = contract_of(gy, left.layout(), right.layout())?;

        Ok(vec![
            left_input_gradient::<false>(&contract, &right, left.layout())?,
            right_input_gradient::<false>(&contract, &left, right.layout())?,
        ])
    }
}

fn matmul_save(_attributes: &Matmul, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    let ordinal = origin.ordinal();
    let other = if ordinal == 0 { 1 } else { 0 };

    if demand.contains(other) {
        SaveKind::Tensor
    } else if demand.contains(0) || demand.contains(1) {
        SaveKind::Layout
    } else {
        SaveKind::None
    }
}

fn matmul_requested(
    _attributes: &Matmul,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = request
        .cotangents()
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "matmul cotangent is missing"))?;
    let left = request
        .saved(SavedOrigin::input(0))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "matmul left layout is missing"))?;
    let right = request
        .saved(SavedOrigin::input(1))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "matmul right layout is missing"))?;
    let contract = contract_of(gy, left.layout(), right.layout())?;

    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = if ordinal == 0 {
            left_input_gradient::<false>(&contract, &right.tensor()?, left.layout())?
        } else {
            right_input_gradient::<false>(&contract, &left.tensor()?, right.layout())?
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

struct Contract {
    gy_matrix: Tensor,
    left_vector: bool,
    right_vector: bool,
}

fn contract_of(gy: &Tensor, left: &Layout, right: &Layout) -> Result<Contract, TensorError> {
    let left_vector = left.rank() == 1;
    let right_vector = right.rank() == 1;
    let gy_matrix = match (left_vector, right_vector) {
        (true, true) => gy.unsqueeze(0)?.unsqueeze(-1)?,
        (true, false) => gy.unsqueeze(-2)?,
        (false, true) => gy.unsqueeze(-1)?,
        (false, false) => gy.clone(),
    };

    Ok(Contract {
        gy_matrix,
        left_vector,
        right_vector,
    })
}

fn left_input_gradient<const HISTORY: bool>(
    contract: &Contract,
    right: &Tensor,
    left_layout: &Layout,
) -> Result<Tensor, TensorError> {
    let right_matrix = if contract.right_vector {
        right.unsqueeze(-1)?
    } else {
        right.clone()
    };
    let right_transposed = transpose_last(&right_matrix)?;
    let mut buffer = [0usize; 2];
    let target = matrix_target(
        left_layout.shape(),
        contract.left_vector,
        (&mut buffer, true),
    );

    if is_half(right.dtype().identity()) && reduces_batch(contract, target) {
        return restore_vector(
            half_batch_gradient::<HISTORY>(&contract.gy_matrix, &right_transposed, target)?,
            contract.left_vector,
            true,
        );
    }

    // A vector-right VJP is an outer product, with no contraction addition.
    // Preserve the primitive product's zero signs instead of adding an artificial +0.
    let product = if HISTORY {
        let factor = crate::gradtrack::higher::conjugate(&right_transposed)?;
        if contract.right_vector && right.dtype().caps().complex {
            contract.gy_matrix.mul(&factor)?
        } else {
            contract.gy_matrix.matmul(&factor)?
        }
    } else if contract.right_vector && right.dtype().caps().complex {
        crate::ops::shared::complex::map::apply(&contract.gy_matrix, &[&right_transposed], 5)?
    } else {
        contract.gy_matrix.apply_inputs(
            Matmul::new(false, false).with_conjugation(false, true),
            &[&right_transposed],
        )?
    };

    restore_vector(
        if HISTORY {
            crate::gradtrack::higher::sum_to(&product, target)?
        } else {
            sum_to(&product, target)?
        },
        contract.left_vector,
        true,
    )
}

fn right_input_gradient<const HISTORY: bool>(
    contract: &Contract,
    left: &Tensor,
    right_layout: &Layout,
) -> Result<Tensor, TensorError> {
    let left_matrix = if contract.left_vector {
        left.unsqueeze(0)?
    } else {
        left.clone()
    };
    let left_transposed = transpose_last(&left_matrix)?;
    let mut buffer = [0usize; 2];
    let target = matrix_target(
        right_layout.shape(),
        contract.right_vector,
        (&mut buffer, false),
    );

    if folds(contract, target) {
        return restore_vector(
            folded_right::<HISTORY>(contract, &left_matrix, target)?,
            contract.right_vector,
            false,
        );
    }

    if is_half(left.dtype().identity()) && reduces_batch(contract, target) {
        return restore_vector(
            half_batch_gradient::<HISTORY>(&left_transposed, &contract.gy_matrix, target)?,
            contract.right_vector,
            false,
        );
    }

    let product = if HISTORY {
        let factor = crate::gradtrack::higher::conjugate(&left_transposed)?;
        if contract.left_vector && contract.right_vector && left.dtype().caps().complex {
            contract.gy_matrix.mul(&factor)?
        } else {
            factor.matmul(&contract.gy_matrix)?
        }
    } else if contract.left_vector && contract.right_vector && left.dtype().caps().complex {
        crate::ops::shared::complex::map::apply(&contract.gy_matrix, &[&left_transposed], 5)?
    } else {
        left_transposed.apply_inputs(
            Matmul::new(false, false).with_conjugation(true, false),
            &[&contract.gy_matrix],
        )?
    };

    restore_vector(
        if HISTORY {
            crate::gradtrack::higher::sum_to(&product, target)?
        } else {
            sum_to(&product, target)?
        },
        contract.right_vector,
        false,
    )
}

/// The right operand carries none of the cotangent's batch, so its gradient is one
/// contraction over every batch element. An empty cotangent keeps the empty-gradient path:
/// its folded extents need not fit a `usize`.
fn folds(contract: &Contract, target: &[usize]) -> bool {
    let shape = contract.gy_matrix.shape();
    if contract.gy_matrix.numel() == 0 {
        return false;
    }
    let batch: usize = shape[..shape.len() - 2].iter().product();
    let kept: usize = target[..target.len() - 2].iter().product();

    batch > 1 && kept == 1
}

/// `[.., M, K]` as the matrix `[batch * M, K]`.
fn rows_packed(tensor: &Tensor) -> Result<Tensor, TensorError> {
    let rank = tensor.rank();
    let width = tensor.shape()[rank - 1];
    let rows: usize = tensor.shape()[..rank - 1].iter().product();

    tensor.contiguous()?.reshape(&[rows, width])
}

/// `Aᴴ G` as one product of two matrices. Half accumulates in F32 and rounds once.
fn conjugated_product<const HISTORY: bool>(
    left: &Tensor,
    right: &Tensor,
) -> Result<Tensor, TensorError> {
    if is_half(left.dtype().identity()) {
        let product = if HISTORY {
            left.cast(&F32_DTYPE)?.matmul(&right.cast(&F32_DTYPE)?)?
        } else {
            super::half_product(left, right)?
        };
        return product.cast(left.dtype());
    }

    if HISTORY {
        crate::gradtrack::higher::conjugate(left)?.matmul(right)
    } else {
        left.apply_inputs(
            Matmul::new(false, false).with_conjugation(true, false),
            &[right],
        )
    }
}

/// `dB = Aᴴ G` over every batch element at once: `[batch * M, K]ᴴ [batch * M, N]`.
fn folded_right<const HISTORY: bool>(
    contract: &Contract,
    left: &Tensor,
    target: &[usize],
) -> Result<Tensor, TensorError> {
    let rows = rows_packed(left)?.transpose(0, 1)?;
    let columns = rows_packed(&contract.gy_matrix)?;

    conjugated_product::<HISTORY>(&rows, &columns)?.reshape(target)
}

fn reduces_batch(contract: &Contract, target: &[usize]) -> bool {
    let batch = &contract.gy_matrix.shape()[..contract.gy_matrix.rank() - 2];
    batch != &target[..target.len() - 2]
}

fn half_batch_gradient<const HISTORY: bool>(
    left: &Tensor,
    right: &Tensor,
    target: &[usize],
) -> Result<Tensor, TensorError> {
    // Round only after batch cancellation, as in the half linear weight VJP.
    let reduced = if HISTORY {
        // Ordinary casts keep the widening and its derivative in the graph.
        let product = left.cast(&F32_DTYPE)?.matmul(&right.cast(&F32_DTYPE)?)?;
        crate::gradtrack::higher::sum_to(&product, target)?
    } else {
        let product = super::half_product(left, right)?;
        sum_to(&product, target)?
    };

    reduced.cast(left.dtype())
}

fn matrix_target<'a>(
    shape: &'a [usize],
    vector: bool,
    slot: (&'a mut [usize; 2], bool),
) -> &'a [usize] {
    if !vector {
        return shape;
    }

    let (buffer, leading) = slot;
    let axis = shape.first().copied().unwrap_or(0);
    if leading {
        *buffer = [1, axis];
    } else {
        *buffer = [axis, 1];
    }

    buffer
}

fn transpose_last(tensor: &Tensor) -> Result<Tensor, TensorError> {
    if tensor.rank() < 2 {
        Ok(tensor.clone())
    } else {
        tensor.transpose(-1, -2)
    }
}

fn restore_vector(tensor: Tensor, vector: bool, leading: bool) -> Result<Tensor, TensorError> {
    if !vector {
        return Ok(tensor);
    }

    tensor.squeeze(Some(if leading { 0 } else { -1 }))
}

#[cfg(test)]
mod tests;
