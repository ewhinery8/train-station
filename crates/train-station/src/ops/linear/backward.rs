//! `linear` VJP. `dX = V W`, `dW = Vᵀ X` over every row, `db = Σbatch V`.
//!
//! Legacy and requested paths share that product. Only a requested side is built.
//! The weight gradient of more than one row is one contraction: the leading extents fold
//! into the row axis and `Vᵀ X` is a matmul, the ascending-row chain of the contraction
//! contract. No `[rows, K, N]` temporary is formed.

use crate::dtype::{F32_DTYPE, F64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedOriginKind, SavedValue, sum_to,
};
use crate::layout::Layout;
use crate::ops::shared::adjoint::pointwise::binary_vjp;
use crate::ops::shared::adjoint::ternary::ternary_vjp_dtyped;
use crate::ops::shared::bodies::{BinaryBody, TernaryBody};
use crate::ops::shared::half_reduce::is_half;
use crate::ops::shared::lanes::Lanes;
use crate::tensor::Tensor;

use super::Linear;

impl Differentiation for Linear {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<Linear>> = Some(RequestedDifferentiation {
        save: linear_save,
        vjp: linear_requested,
    });

    fn vjp(
        attributes: &Self::Attributes,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let gy = cotangent(cotangents)?;
        let input = saved[0].tensor()?;
        let weight = saved[1].tensor()?;
        let mut gradients = vec![
            input_gradient(gy, &weight)?,
            weight_gradient(&input, gy, weight.layout())?,
        ];
        if attributes.bias() {
            gradients.push(bias_gradient(gy, input.layout(), saved[2].layout())?);
        }

        Ok(gradients)
    }
}

fn linear_save(_attributes: &Linear, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    if origin.kind() != SavedOriginKind::Input {
        return SaveKind::None;
    }
    match origin.ordinal() {
        0 if demand.contains(1) => SaveKind::Tensor,
        0 if demand.contains(0) || demand.contains(2) => SaveKind::Layout,
        1 if demand.contains(0) => SaveKind::Tensor,
        1 if demand.contains(1) => SaveKind::Layout,
        2 if demand.contains(2) => SaveKind::Layout,
        _ => SaveKind::None,
    }
}

fn linear_requested(
    _attributes: &Linear,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let gy = cotangent(request.cotangents())?;
    let mut gradients = Vec::with_capacity(request.demand().len());

    for ordinal in request.demand().ordinals() {
        let gradient = match ordinal {
            0 => {
                let weight = saved_tensor(&request, 1, "linear weight value is missing")?;
                input_gradient(gy, &weight)?
            }
            1 => {
                let input = saved_tensor(&request, 0, "linear input value is missing")?;
                let weight = request.saved(SavedOrigin::input(1)).ok_or_else(|| {
                    TensorError::new(ErrorKind::Gradient, "linear weight layout is missing")
                })?;
                weight_gradient(&input, gy, weight.layout())?
            }
            _ => {
                let bias = request.saved(SavedOrigin::input(2)).ok_or_else(|| {
                    TensorError::new(ErrorKind::Gradient, "linear bias layout is missing")
                })?;
                let input = request.saved(SavedOrigin::input(0)).ok_or_else(|| {
                    TensorError::new(ErrorKind::Gradient, "linear input layout is missing")
                })?;
                bias_gradient(gy, input.layout(), bias.layout())?
            }
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

fn cotangent(cotangents: &[Tensor]) -> Result<&Tensor, TensorError> {
    cotangents
        .first()
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, "linear cotangent is missing"))
}

fn saved_tensor(
    request: &RequestedVjp<'_>,
    ordinal: usize,
    missing: &'static str,
) -> Result<Tensor, TensorError> {
    request
        .saved(SavedOrigin::input(ordinal))
        .ok_or_else(|| TensorError::new(ErrorKind::Gradient, missing))?
        .tensor()
}

/// `dX = V W`. A vector weight is an outer product with the cotangent.
fn input_gradient(cotangent: &Tensor, weight: &Tensor) -> Result<Tensor, TensorError> {
    let weight = if weight.dtype().caps().complex {
        crate::gradtrack::higher::conjugate(weight)?
    } else {
        weight.clone()
    };
    if weight.rank() == 1 {
        cotangent.unsqueeze(-1)?.mul(&weight)
    } else {
        cotangent.matmul(&weight)
    }
}

/// `dW = Vᵀ X` over `rows` rows of `[.., K]` and `[.., N]`: one contraction, ascending
/// in the row. Half operands accumulate in F32 and round once.
fn contracted(input: &Tensor, cotangent: &Tensor, weight: &Layout) -> Result<Tensor, TensorError> {
    let width = input.shape()[input.rank() - 1];
    let rows: usize = input.shape()[..input.rank() - 1].iter().product();
    let outputs = if weight.rank() == 1 {
        1
    } else {
        weight.shape()[0]
    };
    let dtype = input.dtype();
    let input = if dtype.caps().complex {
        crate::gradtrack::higher::conjugate(input)?
    } else {
        input.clone()
    };
    let left = cotangent
        .contiguous()?
        .reshape(&[rows, outputs])?
        .transpose(0, 1)?;
    let right = input.contiguous()?.reshape(&[rows, width])?;
    let product = if is_half(dtype.identity()) {
        crate::ops::matmul::half_product(&left, &right)?.cast(dtype)?
    } else {
        left.matmul(&right)?
    };

    product.reshape(weight.shape())
}

/// `dW = Vᵀ X`. More than one row is [`contracted`]. Singleton real F32/F64 zero signs
/// follow the primitive product; F64 retains the canonical contraction/reduction bits for
/// every nonzero and NaN lane.
fn weight_gradient(
    input: &Tensor,
    cotangent: &Tensor,
    weight: &Layout,
) -> Result<Tensor, TensorError> {
    let prefix = &input.shape()[..input.rank() - 1];
    // An empty input has an empty gradient; its row count need not fit a `usize`.
    if input.numel() > 0 && prefix.iter().product::<usize>() > 1 {
        return contracted(input, cotangent, weight);
    }

    if input.dtype() == &F32_DTYPE && prefix.iter().all(|&extent| extent == 1) {
        let mut input = input.clone();
        let mut cotangent = cotangent.clone();

        for _ in prefix {
            input = input.squeeze(Some(0))?;
            cotangent = cotangent.squeeze(Some(0))?;
        }

        let input = input.expand(weight.shape())?;
        let cotangent = if weight.rank() == 1 {
            cotangent.expand(weight.shape())?
        } else {
            cotangent.unsqueeze(-1)?.expand(weight.shape())?
        };

        // A K=1 Matmul and even a singleton sum start at +0 and erase -0.
        // Publish the outer product directly, retaining Matmul's NaN bits.
        return binary_vjp(SingletonWeightProduct, &input, &cotangent);
    }

    let input = if input.dtype().caps().complex {
        crate::gradtrack::higher::conjugate(input)?
    } else {
        input.clone()
    };
    let input_panel = input.unsqueeze(-2)?;
    let cotangent_panel = if weight.rank() == 1 {
        cotangent.unsqueeze(-1)?.unsqueeze(-2)?
    } else {
        cotangent.unsqueeze(-2)?
    };
    let input_transposed = input_panel.transpose(-1, -2)?;

    if is_half(input.dtype().identity()) {
        // Keep the broadcast temporary and canonical prefix sum in F32. Rounding
        // the outer product to half first loses contributions before cancellation.
        let product = crate::ops::matmul::half_product(&input_transposed, &cotangent_panel)?;
        return sum_to(&product.transpose(-1, -2)?, weight.shape())?.cast(input.dtype());
    }

    let product = input_transposed.matmul(&cotangent_panel)?;
    let gradient = sum_to(&product.transpose(-1, -2)?, weight.shape())?;

    if input.dtype() != &F64_DTYPE || !prefix.iter().all(|&extent| extent == 1) {
        return Ok(gradient);
    }

    // The singleton native VJP keeps product-zero signs. Repair only zero lanes
    // after the incumbent computation so its F64 NaN payload policy is untouched.
    let mut input = input;
    let mut cotangent = cotangent.clone();

    for _ in prefix {
        input = input.squeeze(Some(0))?;
        cotangent = cotangent.squeeze(Some(0))?;
    }

    let input = input.expand(weight.shape())?;
    let cotangent = if weight.rank() == 1 {
        cotangent.expand(weight.shape())?
    } else {
        cotangent.unsqueeze(-1)?.expand(weight.shape())?
    };

    ternary_vjp_dtyped(SingletonZeroSign, &gradient, &input, &cotangent)
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SingletonWeightProduct;

impl BinaryBody for SingletonWeightProduct {
    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        let product = left.mul(right);
        L::select(
            product.cmpne(product),
            L::splat(f32::from_bits(0xffc0_0000)),
            product,
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct SingletonZeroSign;

impl TernaryBody for SingletonZeroSign {
    const F64: bool = true;

    #[inline(always)]
    fn apply<L: Lanes>(self, canonical: L, input: L, cotangent: L) -> L {
        L::select(
            canonical.cmpeq(L::splat(0.0)),
            input.mul(cotangent),
            canonical,
        )
    }

    #[inline(always)]
    fn apply_f64<L: crate::ops::shared::lane_ops::LaneOps<Elem = f64>>(
        self,
        canonical: L,
        input: L,
        cotangent: L,
    ) -> L {
        L::select(
            canonical.cmpeq(L::splat(0.0)),
            input.mul(cotangent),
            canonical,
        )
    }
}

/// `db = Σbatch V` through the canonical reduction. Batch is every prefix axis.
fn bias_gradient(cotangent: &Tensor, input: &Layout, bias: &Layout) -> Result<Tensor, TensorError> {
    if bias.rank() > 1 && super::shape::bias_is_fused(input, bias) {
        let expanded = super::shape::bias_layout(input, bias, cotangent.layout())?;
        return sum_to(
            &cotangent.contiguous()?.reshape(expanded.shape())?,
            bias.shape(),
        );
    }
    sum_to(cotangent, bias.shape())
}
