//! Complex CPU matrix, evaluated from independent real coordinate polynomials.
#![allow(clippy::min_ident_chars, clippy::too_many_arguments)]
use super::{CheckKind, LedgerRow, ObligationKind, ReferenceNote};
use crate::correctness::cases::SeedCase;
use crate::worker::EncodedTensor;
use crate::{
    Fixture, FixtureTensor, OperationContract, StorageBase, TensorIdentity, TensorLayout,
    ValidationError, ValidationOperation, ViewRecipe,
};
pub(super) const FAMILIES: &[&str] = &[
    "add", "sub", "mul", "div", "square", "sum", "sum_dims", "matmul", "product", "mean", "cumsum",
    "cumprod",
];
/// The complex `contiguous` materializer's family, judged beside the arithmetic families.
pub(super) const COPY_FAMILY: &str = "copy_host";
const FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
];
const INVARIANT_FORWARD: &[CheckKind] = &[
    CheckKind::ForwardStructure,
    CheckKind::ForwardValues,
    CheckKind::AccuracyOracle,
    CheckKind::CanonicalInvariance,
];
const INVARIANT_GRADIENT: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
    CheckKind::CanonicalInvariance,
];
const INDEPENDENT: &[CheckKind] = &[CheckKind::AccuracyOracle];
const INVARIANT_INDEPENDENT: &[CheckKind] =
    &[CheckKind::AccuracyOracle, CheckKind::CanonicalInvariance];
const GRADIENT_INDEPENDENT: &[CheckKind] = &[CheckKind::GradientState, CheckKind::GradientOracle];
const GRADIENT: &[CheckKind] = &[
    CheckKind::Vjp,
    CheckKind::GradientState,
    CheckKind::GradientOracle,
];
type Pair = (f64, f64);
mod builders;
mod copy;
mod edges;
mod math;
mod power;
mod reductions;
mod scans;
#[cfg(test)]
mod tests;
mod zero;
use self::builders::{add, matrix, simple};
#[cfg(test)]
pub(super) use math::FAMILIES as MATH_FAMILIES;
#[cfg(test)]
pub(super) use math::has_gradient;
pub(super) use math::{judge as judge_math, rule as math_rule};
pub(super) struct Scenario {
    pub name: String,
    pub fixture: Fixture,
    pub output: EncodedTensor,
    pub gradients: Vec<EncodedTensor>,
    pub seed: EncodedTensor,
    pub attributes: Vec<u8>,
    pub narrow: bool,
}

/// The derivative orders a family has rows for: forward and first order, except where LibTorch
/// refuses the gradient (complex `silu`, see `math::has_gradient`).
fn orders(family: &str) -> impl Iterator<Item = u32> {
    let count = if math::has_gradient(family) { 2 } else { 1 };
    0..count
}

/// The kernel path a family's complex rows execute.
fn path(family: &str) -> String {
    if family == COPY_FAMILY {
        "copy_host_cpu".to_string()
    } else {
        format!("{family}_complex_cpu")
    }
}

fn contract(family: &str) -> OperationContract {
    use crate::contract::{
        AbsValidation, AcosValidation, AcoshValidation, AddValidation, AsinValidation,
        AsinhValidation, AtanValidation, AtanhValidation, CosValidation, CoshValidation,
        CumProdValidation, CumSumValidation, DivValidation, Exp2Validation, ExpValidation,
        Expm1Validation, Log1pValidation, Log2Validation, Log10Validation, LogValidation,
        MatmulValidation, MeanValidation, MulValidation, NegValidation, PowScalarValidation,
        PowValidation, ProductValidation, ReciprocalValidation, RsqrtValidation, SigmoidValidation,
        SiluValidation, SinValidation, SinhValidation, SqrtValidation, SquareValidation,
        SubValidation, SumDimsValidation, SumValidation, TanValidation, TanhValidation,
    };

    match family {
        COPY_FAMILY => crate::contract::CopyHostValidation::contract(),
        "abs" => AbsValidation::contract(),
        "neg" => NegValidation::contract(),
        "exp" => ExpValidation::contract(),
        "exp2" => Exp2Validation::contract(),
        "expm1" => Expm1Validation::contract(),
        "log" => LogValidation::contract(),
        "log2" => Log2Validation::contract(),
        "log10" => Log10Validation::contract(),
        "log1p" => Log1pValidation::contract(),
        "sqrt" => SqrtValidation::contract(),
        "rsqrt" => RsqrtValidation::contract(),
        "reciprocal" => ReciprocalValidation::contract(),
        "sin" => SinValidation::contract(),
        "cos" => CosValidation::contract(),
        "tan" => TanValidation::contract(),
        "asin" => AsinValidation::contract(),
        "acos" => AcosValidation::contract(),
        "atan" => AtanValidation::contract(),
        "sinh" => SinhValidation::contract(),
        "cosh" => CoshValidation::contract(),
        "tanh" => TanhValidation::contract(),
        "asinh" => AsinhValidation::contract(),
        "acosh" => AcoshValidation::contract(),
        "atanh" => AtanhValidation::contract(),
        "sigmoid" => SigmoidValidation::contract(),
        "silu" => SiluValidation::contract(),
        "add" => AddValidation::contract(),
        "sub" => SubValidation::contract(),
        "mul" => MulValidation::contract(),
        "div" => DivValidation::contract(),
        "pow" => PowValidation::contract(),
        "pow_scalar" => PowScalarValidation::contract(),
        "square" => SquareValidation::contract(),
        "sum" => SumValidation::contract(),
        "sum_dims" => SumDimsValidation::contract(),
        "product" => ProductValidation::contract(),
        "mean" => MeanValidation::contract(),
        "cumsum" => CumSumValidation::contract(),
        "cumprod" => CumProdValidation::contract(),
        _ => MatmulValidation::contract(),
    }
    .dtypes(&["c64", "c128"])
}

fn encode(values: &[Pair], shape: &[usize], narrow: bool) -> EncodedTensor {
    let bytes = if narrow {
        values
            .iter()
            .flat_map(|&(re, im)| {
                [re as f32, im as f32]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
            })
            .collect()
    } else {
        values
            .iter()
            .flat_map(|&(re, im)| [re, im].into_iter().flat_map(f64::to_le_bytes))
            .collect()
    };

    EncodedTensor::new(shape.iter().map(|&x| x as u64).collect(), bytes)
}

fn input(
    name: &str,
    values: &[Pair],
    shape: &[usize],
    narrow: bool,
    offset: bool,
) -> (StorageBase, FixtureTensor) {
    let width = if narrow { 8 } else { 16 };
    let mut bytes = if offset { vec![0; width] } else { vec![] };
    bytes.extend(encode(values, shape, narrow).bytes());

    let mut strides = vec![0; shape.len()];
    let mut stride = width as isize;
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis] as isize;
    }

    (
        StorageBase::typed(
            name,
            if narrow { "c64" } else { "c128" },
            (
                if offset {
                    vec![values.len() + 1]
                } else {
                    shape.to_vec()
                },
                bytes,
            ),
        ),
        FixtureTensor::new(
            name,
            TensorLayout {
                shape: shape.to_vec(),
                byte_strides: strides,
                byte_offset: usize::from(offset) * width,
            },
            TensorIdentity {
                base_id: name.into(),
                leaf_id: Some(format!("leaf-{name}")),
                view_recipe: if offset {
                    ViewRecipe::Slice {
                        dim: 0,
                        start: 1,
                        end: values.len() + 1,
                    }
                } else {
                    ViewRecipe::Identity
                },
            },
        ),
    )
}

/// Whether the family is a complex unary math function judged by the libm oracle's tolerance.
pub(super) fn is_math(family: &str) -> bool {
    math::FAMILIES.contains(&family) || matches!(family, "pow" | "pow_scalar")
}

pub(super) fn scenarios(family: &str) -> Vec<Scenario> {
    if matches!(family, "pow" | "pow_scalar") {
        return power::scenarios(family);
    }
    if matches!(family, "product" | "mean") {
        return reductions::scenarios(family);
    }
    if matches!(family, "cumsum" | "cumprod") {
        return scans::scenarios(family);
    }
    if family == COPY_FAMILY {
        return copy::scenarios();
    }
    if is_math(family) {
        return math::scenarios(family);
    }
    if !FAMILIES.contains(&family) {
        return vec![];
    }

    let mut rows = vec![];
    for narrow in [true, false] {
        if family == "matmul" {
            for variant in 0..18 {
                rows.push(matrix(narrow, variant));
            }
            continue;
        }

        for count in [
            0, 1, 3, 4, 5, 7, 8, 9, 31, 32, 33, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025,
        ] {
            rows.push(simple(family, narrow, count, false, false));
        }

        rows.push(simple(family, narrow, 9, false, true));
        rows.extend(edges::scenarios(family, narrow));
        if matches!(family, "add" | "sub" | "mul" | "div") {
            rows.push(simple(family, narrow, 9, true, false));
        }
        if family == "div" {
            for sign in 0..4 {
                for layout in 0..3 {
                    rows.push(zero::zero_division(narrow, sign, layout));
                }
            }
        }
    }

    rows
}

/// Only the two product overflow fixtures have a DEFAULT/AVX2 forward class conflict.
pub(super) fn has_product_overflow_reference_conflict(family: &str, scenario: &str) -> bool {
    family == "product"
        && matches!(
            scenario,
            "complex_c64_reduce_overflow" | "complex_c128_reduce_overflow"
        )
}

/// Scope independent checks to the proven native path conflicts. Product overflow has a
/// forward-only exception, so its VJP still requires native parity.
fn obligation(
    family: &str,
    s: &Scenario,
    order: u32,
) -> (ObligationKind, ReferenceNote, &'static [CheckKind]) {
    if order == 0 && has_product_overflow_reference_conflict(family, &s.name) {
        return (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
            INVARIANT_INDEPENDENT,
        );
    }
    if edges::diverges_from_libtorch(family, &s.name, order) {
        return (
            ObligationKind::WorkspaceDivergence,
            ReferenceNote::Unavailable,
            if order == 0 {
                INDEPENDENT
            } else {
                GRADIENT_INDEPENDENT
            },
        );
    }

    (
        ObligationKind::SupportedDomain,
        ReferenceNote::Available,
        match (family, order) {
            ("matmul" | "product" | "mean", 0) => INVARIANT_FORWARD,
            ("matmul" | "product" | "mean", _) => INVARIANT_GRADIENT,
            (_, 0) => FORWARD,
            _ => GRADIENT,
        },
    )
}

fn ledger(family: &str, s: &Scenario, order: u32) -> LedgerRow {
    let (kind, reference, checks) = obligation(family, s, order);

    LedgerRow::new_typed(
        (
            family,
            order,
            &path(family),
            &s.name,
            if s.narrow { "c64" } else { "c128" },
        ),
        kind,
        (reference, checks),
    )
}

pub(super) fn ledger_rows() -> Vec<LedgerRow> {
    FAMILIES
        .iter()
        .chain(math::FAMILIES)
        .chain(power::FAMILIES)
        .chain(&[COPY_FAMILY])
        .flat_map(|family| {
            scenarios(family)
                .into_iter()
                .flat_map(move |s| orders(family).map(move |order| ledger(family, &s, order)))
        })
        .collect()
}

pub(super) fn cases(family: &str) -> Result<Vec<SeedCase>, ValidationError> {
    Ok(scenarios(family)
        .into_iter()
        .flat_map(|s| {
            orders(family).map(move |order| SeedCase {
                case_id: format!("{family}-{}-{order}", s.name),
                family: family.into(),
                path: path(family),
                contract: contract(family),
                fixture: s.fixture.clone(),
                attributes: s.attributes.clone(),
                scenario: s.name.clone(),
                obligation_ids: vec![ledger(family, &s, order).id().into()],
                derivative_order: order,
                expected_error: false,
                expected_error_kind: None,
                seed: (order != 0 && s.narrow).then(|| {
                    s.seed
                        .bytes()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|bytes| f32::from_le_bytes(*bytes))
                        .collect()
                }),
                seed_wide: (order != 0 && !s.narrow).then(|| {
                    s.seed
                        .bytes()
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|bytes| f64::from_le_bytes(*bytes))
                        .collect()
                }),
                force_path: None,
                checks: obligation(family, &s, order).2.to_vec(),
                equivalence: "direct",
                gap: false,
            })
        })
        .collect())
}

/// Witness the packed equal-shape boundary of the pointwise vector kernels.
pub(super) fn packed_pointwise(case: &SeedCase) -> bool {
    let Ok(inputs) = case.fixture.import() else {
        return false;
    };

    inputs.first().is_some_and(|first| {
        inputs
            .iter()
            .all(|input| input.layout().is_contiguous() && input.shape() == first.shape())
    })
}
