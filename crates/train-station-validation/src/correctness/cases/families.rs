//! The seed-case table: which family builds the cases of each shipped operation.

use crate::contract::{
    AbsValidation, AcosValidation, AcoshValidation, AddValidation, AllValidation, AnyValidation,
    ArgMaxValidation, ArgMinValidation, AsinValidation, AsinhValidation, Atan2Validation,
    AtanValidation, AtanhValidation, ClampValidation, CopyValidation, CosValidation,
    CoshValidation, CumProdValidation, CumSumValidation, EqValidation, ErfValidation,
    ErfcValidation, Exp2Validation, ExpValidation, Expm1Validation, FillValidation, GeValidation,
    GtValidation, IsFiniteValidation, IsInfValidation, IsNanValidation, LeValidation,
    LeakyReluValidation, Log1pValidation, Log2Validation, Log10Validation, LogAddExpValidation,
    LogSoftmaxValidation, LogSumExpValidation, LogValidation, LogicalAndValidation,
    LogicalNotValidation, LogicalOrValidation, LtValidation, MaxAllValidation, MaxDimValidation,
    MaxValidation, MaximumValidation, MeanValidation, MinAllValidation, MinDimValidation,
    MinValidation, MinimumValidation, MulValidation, NeValidation, NegValidation, NormValidation,
    ProductValidation, ReciprocalValidation, ReluValidation, RsqrtValidation, SigmoidValidation,
    SignValidation, SiluValidation, SinValidation, SinhValidation, SoftmaxValidation,
    SqrtValidation, SquareValidation, StdValidation, SubValidation, SumDimsValidation,
    SumValidation, TanValidation, TanhValidation, VarValidation,
};
use crate::correctness::cases::SeedCase;
use crate::correctness::cases::forced::with_forced_paths;
use crate::correctness::{
    arange_typed, cast_gradient_typed, construction, conv, dtype_complex, dtype_f64, dtype_half,
    dtype_int, fused_training, linspace_typed, normal_typed, randint_typed, randperm_typed,
    seed_families, seed_graphs, seed_predicates, seed_shapes, uniform_typed,
};
use crate::{OperationContract, ValidationError, ValidationOperation};

/// A family builder taking the contract, the family name and the kernel path name.
type FamilyBuilder = fn(OperationContract, &str, &str) -> Result<Vec<SeedCase>, ValidationError>;

/// Seed cases for one shipped operation, optionally forcing each registered path.
pub fn seed_cases_for(
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    let scoped = operation == seed_shapes::MATMUL_BENCHMARK;
    let mut cases = if scoped {
        Vec::new()
    } else {
        let mut cases = selected_cases(operation, all_dispatch_paths)?;
        cases.extend(crate::correctness::parity_rows::cases(operation));
        cases
    };
    if scoped || operation == "matmul" {
        // These large forward cases sweep concrete configurations through their invariance check.
        cases.extend(seed_shapes::matmul_benchmark_cases()?);
    }

    Ok(cases)
}

fn selected_cases(
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    if operation == "iter_axis" {
        return Ok(super::tracked_views::cases(operation));
    }
    if crate::correctness::scalar_rhs::FAMILIES.contains(&operation) {
        return Ok(crate::correctness::scalar_rhs::cases(operation));
    }
    if crate::correctness::ALLOCATION_FAMILIES.contains(&operation) {
        return Ok(super::allocation::scenarios()
            .into_iter()
            .filter(|scenario| scenario.family == operation)
            .map(|scenario| scenario.case())
            .collect());
    }
    if let Some(base) = crate::correctness::cases_catalog::scan_base(operation) {
        let cases = dtype_half::scan::cases(base)
            .into_iter()
            .filter(|case| case.family == operation)
            .collect();
        return with_forced_paths(cases, operation, all_dispatch_paths);
    }
    if let Some((base, dtype)) = crate::correctness::oracle::extrema::family(operation) {
        let dtype = match dtype {
            "f32" => "f32",
            "f64" => "f64",
            "f16" => "f16",
            _ => "bf16",
        };
        let contract = match base {
            "min" => MinValidation::contract(),
            "max" => MaxValidation::contract(),
            "argmin" => ArgMinValidation::contract(),
            "argmax" => ArgMaxValidation::contract(),
            "min_dim" => MinDimValidation::contract(),
            "max_dim" => MaxDimValidation::contract(),
            "min_all" => MinAllValidation::contract(),
            _ => MaxAllValidation::contract(),
        };
        return with_forced_paths(
            seed_families::extrema_typed_cases(contract, (base, operation, dtype)),
            operation,
            all_dispatch_paths,
        );
    }
    if operation == "where_cond" {
        let mut cases = with_forced_paths(family_cases(operation)?, operation, all_dispatch_paths)?;
        cases.extend(super::where_typed::cases());
        return Ok(cases);
    }
    if super::dtype_arg::families().contains(&operation) {
        return Ok(super::dtype_arg::cases(operation));
    }
    if operation == "pow_complex" {
        let mut cases = with_forced_paths(dtype_complex::cases("pow")?, "pow", all_dispatch_paths)?;
        cases.extend(with_forced_paths(
            dtype_complex::cases("pow_scalar")?,
            "pow_scalar",
            all_dispatch_paths,
        )?);
        return Ok(cases);
    }
    if matches!(operation, "scatter" | "scatter_add") {
        let mut cases = with_forced_paths(family_cases(operation)?, operation, all_dispatch_paths)?;
        cases.extend(super::scatter_typed::typed_cases(operation));
        return Ok(cases);
    }
    if matches!(operation, "gather" | "index_select") {
        let mut cases = with_forced_paths(family_cases(operation)?, operation, all_dispatch_paths)?;
        cases.extend(super::selection_typed::cases(operation));
        return Ok(cases);
    }
    if operation == super::copy_public::FAMILY {
        return Ok(super::copy_public::cases());
    }
    if matches!(operation, "ones" | "full" | "fill") {
        let mut cases = if operation == "fill" {
            with_forced_paths(family_cases(operation)?, operation, all_dispatch_paths)?
        } else {
            Vec::new()
        };
        cases.extend(constant_cases(operation));
        return Ok(cases);
    }
    if operation == "higher_order" {
        return seed_graphs::higher_cases();
    }
    if fused_training::FAMILIES.contains(&operation) {
        let mut cases = fused_training::cases(operation)?;
        cases.extend(dtype_half::cases(operation)?);
        if operation == "rms_norm" {
            cases.extend(crate::correctness::conv_edges::complex_rms_cases()?);
        }
        return with_forced_paths(cases, operation, all_dispatch_paths);
    }
    if operation == "div_trunc" {
        // The F32, F64 and integer `div_trunc` cells belong to `div_trunc_int`; this family
        // holds the half-output and mixed-pair fixtures.
        return with_forced_paths(dtype_half::cases(operation)?, operation, all_dispatch_paths);
    }
    if construction::FAMILIES.contains(&operation) {
        return construction_cases(operation, all_dispatch_paths);
    }
    if operation == "div_floor" {
        let mut cases = dtype_half::div_floor_cases::cases();
        cases.extend(dtype_half::half_div_floor_cases());

        return with_forced_paths(cases, operation, all_dispatch_paths);
    }
    if operation == "remainder" {
        // The floor remainder is judged by its independent fixtures: F32/F64 and the half rows.
        let mut cases = dtype_half::remainder_cases();
        cases.extend(dtype_half::half_remainder_cases());

        return with_forced_paths(cases, operation, all_dispatch_paths);
    }

    let mut cases = family_cases(operation)?;
    cases.extend(seed_families::edge_cases(operation)?);
    if matches!(
        operation,
        "masked_select" | "masked_fill" | "masked_scatter"
    ) {
        let mut cases = f32_family_cases(cases, operation, all_dispatch_paths)?;
        cases.extend(super::masked_typed::masked_dtype_cases(operation));
        return Ok(cases);
    }
    if matches!(operation, "softmax" | "log_softmax" | "logsumexp") {
        cases.extend(seed_families::softmax_row_cases(
            cases[0].contract,
            operation,
        )?);
    }
    if dtype_f64::is_f64_family(operation) || dtype_int::is_int_family(operation) {
        return typed_family_cases(cases, operation, all_dispatch_paths);
    }

    f32_family_cases(cases, operation, all_dispatch_paths)
}

fn constant_cases(family: &str) -> Vec<SeedCase> {
    construction::constant_scenarios()
        .into_iter()
        .filter(|scenario| scenario.family == family)
        .map(|scenario| {
            let row = scenario.row();
            SeedCase {
                case_id: scenario.name(),
                family: family.into(),
                path: row.path().into(),
                contract: construction::constant_contract(scenario.family),
                fixture: scenario.fixture(),
                attributes: scenario.attributes(),
                scenario: scenario.name(),
                obligation_ids: vec![row.id().into()],
                derivative_order: u32::from(scenario.gradient),
                expected_error: false,
                expected_error_kind: None,
                seed: None,
                seed_wide: None,
                force_path: None,
                checks: row.checks().to_vec(),
                equivalence: crate::correctness::EquivalenceKind::Functional.as_str(),
                gap: false,
            }
        })
        .collect()
}

fn construction_cases(
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    let mut cases = with_forced_paths(
        construction::cases(operation)?,
        operation,
        all_dispatch_paths,
    )?;
    match operation {
        // The typed scenarios run the one arange kernel and are never forced.
        "arange" => cases.extend(arange_typed::cases()),
        // The typed scenarios run the one linspace kernel and are never forced.
        "linspace" => {
            cases.extend(linspace_typed::cases());
            cases.extend(linspace_typed::extended::cases());
        }
        // As for uniform: judged on the unforced default path; the five legacy rows keep the
        // forced one/two/four-team dispatch evidence.
        "normal" => cases.extend(normal_typed::cases()),
        // As for uniform: judged on the unforced default path; the five legacy rows keep the
        // forced one/two/four-team dispatch evidence.
        "randint" => cases.extend(randint_typed::cases()),
        // As for randint: judged on the unforced default path; the five legacy rows keep the
        // forced one/two/four-team dispatch evidence.
        "randperm" => cases.extend(randperm_typed::cases()),
        // The typed scenarios are judged on the unforced default path; the five legacy
        // rows keep the forced one/two/four-team dispatch evidence.
        "uniform" => cases.extend(uniform_typed::cases()),
        _ => {}
    }

    for family in ["uniform", "normal", "linspace"] {
        if operation == family {
            cases.extend(uniform_typed::real::cases(family));
        }
    }

    for family in ["uniform", "normal"] {
        if operation == family {
            cases.extend(with_forced_paths(
                crate::correctness::complex_sampler::cases(family),
                operation,
                all_dispatch_paths,
            )?);
        }
    }
    Ok(cases)
}

/// The base matrix of one operation: the first family group that names it, then the F64 and
/// integer families.
fn family_cases(operation: &str) -> Result<Vec<SeedCase>, ValidationError> {
    if let Some(cases) = pointwise_cases(operation)? {
        return Ok(cases);
    }
    if let Some(cases) = reduction_cases(operation)? {
        return Ok(cases);
    }
    if let Some(cases) = predicate_cases(operation)? {
        return Ok(cases);
    }
    if let Some(cases) = indexing_cases(operation)? {
        return Ok(cases);
    }
    if dtype_f64::is_f64_family(operation) {
        return dtype_f64::family_cases(operation);
    }
    if dtype_int::is_int_family(operation) {
        return dtype_int::family_cases(operation);
    }

    Err(ValidationError::setup(format!(
        "unknown seed operation {operation}"
    )))
}

/// Elementwise arithmetic, math, activation and `where` families.
fn pointwise_cases(operation: &str) -> Result<Option<Vec<SeedCase>>, ValidationError> {
    let cases = match operation {
        "add" => binary(AddValidation::contract(), "add")?,
        "addcmul" => seed_families::addcmul_family()?,
        "addcdiv" => seed_families::addcdiv_family()?,
        "lerp" => seed_families::lerp_family()?,
        "mul" => binary(MulValidation::contract(), "mul")?,
        "sub" => binary(SubValidation::contract(), "sub")?,
        "div" => seed_families::div_family()?,
        "pow" => seed_families::pow_family()?,
        "pow_scalar" => seed_families::pow_scalar_family()?,
        "fmod" => seed_families::fmod_family()?,
        "exp" => unary(ExpValidation::contract(), "exp")?,
        "exp2" => unary(Exp2Validation::contract(), "exp2")?,
        "expm1" => unary(Expm1Validation::contract(), "expm1")?,
        "log" => unary(LogValidation::contract(), "log")?,
        "log2" => unary(Log2Validation::contract(), "log2")?,
        "log10" => unary(Log10Validation::contract(), "log10")?,
        "log1p" => unary(Log1pValidation::contract(), "log1p")?,
        "sqrt" => unary(SqrtValidation::contract(), "sqrt")?,
        "rsqrt" => unary(RsqrtValidation::contract(), "rsqrt")?,
        "reciprocal" => unary(ReciprocalValidation::contract(), "reciprocal")?,
        "abs" => unary(AbsValidation::contract(), "abs")?,
        "neg" => unary(NegValidation::contract(), "neg")?,
        "sign" => unary(SignValidation::contract(), "sign")?,
        "sin" => unary(SinValidation::contract(), "sin")?,
        "cos" => unary(CosValidation::contract(), "cos")?,
        "tan" => unary(TanValidation::contract(), "tan")?,
        "asin" => unary(AsinValidation::contract(), "asin")?,
        "acos" => unary(AcosValidation::contract(), "acos")?,
        "atan" => unary(AtanValidation::contract(), "atan")?,
        "atan2" => binary(Atan2Validation::contract(), "atan2")?,
        "logaddexp" => binary(LogAddExpValidation::contract(), "logaddexp")?,
        "maximum" => binary(MaximumValidation::contract(), "maximum")?,
        "minimum" => binary(MinimumValidation::contract(), "minimum")?,
        "sinh" => unary(SinhValidation::contract(), "sinh")?,
        "cosh" => unary(CoshValidation::contract(), "cosh")?,
        "tanh" => unary(TanhValidation::contract(), "tanh")?,
        "asinh" => unary(AsinhValidation::contract(), "asinh")?,
        "acosh" => unary(AcoshValidation::contract(), "acosh")?,
        "atanh" => unary(AtanhValidation::contract(), "atanh")?,
        "erf" => unary(ErfValidation::contract(), "erf")?,
        "erfc" => unary(ErfcValidation::contract(), "erfc")?,
        "relu" => unary(ReluValidation::contract(), "relu")?,
        "sigmoid" => unary(SigmoidValidation::contract(), "sigmoid")?,
        "silu" => unary(SiluValidation::contract(), "silu")?,
        "leaky_relu" => with_attributes(
            unary(LeakyReluValidation::contract(), "leaky_relu")?,
            0.01f32.to_le_bytes().to_vec(),
        ),
        "gelu" => seed_families::gelu_family()?,
        "clamp" => with_attributes(
            unary(ClampValidation::contract(), "clamp")?,
            clamp_attributes(-3.0, 3.0),
        ),
        "softmax" => with_attributes(
            unary(SoftmaxValidation::contract(), "softmax")?,
            (-1i64).to_le_bytes().to_vec(),
        ),
        "where_cond" => seed_families::where_family()?,
        "square" => unary(SquareValidation::contract(), "square")?,
        _ => return Ok(None),
    };

    Ok(Some(cases))
}

/// Reductions, statistics, scans and the matrix-product families.
fn reduction_cases(operation: &str) -> Result<Option<Vec<SeedCase>>, ValidationError> {
    let reduction = seed_families::reduction_family;
    let stats = seed_families::stats_family;
    let cases = match operation {
        "sum" => unary(SumValidation::contract(), "sum")?,
        "sum_dims" => cpu_scalar(reduction, SumDimsValidation::contract(), "sum_dims")?,
        "product" => cpu_scalar(reduction, ProductValidation::contract(), "product")?,
        "mean" => cpu_scalar(reduction, MeanValidation::contract(), "mean")?,
        "min" => cpu_scalar(reduction, MinValidation::contract(), "min")?,
        "max" => cpu_scalar(reduction, MaxValidation::contract(), "max")?,
        "argmin" => cpu_scalar(
            seed_families::index_family,
            ArgMinValidation::contract(),
            "argmin",
        )?,
        "argmax" => cpu_scalar(
            seed_families::index_family,
            ArgMaxValidation::contract(),
            "argmax",
        )?,
        "any" => mask_cases(AnyValidation::contract(), "any")?,
        "all" => mask_cases(AllValidation::contract(), "all")?,
        "norm" => cpu_scalar(stats, NormValidation::contract(), "norm")?,
        "var" => cpu_scalar(stats, VarValidation::contract(), "var")?,
        "std" => cpu_scalar(stats, StdValidation::contract(), "std")?,
        "logsumexp" => cpu_scalar(stats, LogSumExpValidation::contract(), "logsumexp")?,
        "log_softmax" => cpu_scalar(stats, LogSoftmaxValidation::contract(), "log_softmax")?,
        "cumsum" => cpu_scalar(stats, CumSumValidation::contract(), "cumsum")?,
        "cumprod" => cpu_scalar(stats, CumProdValidation::contract(), "cumprod")?,
        "matmul" => seed_families::matmul_family()?,
        "bmm" => seed_families::bmm_family()?,
        "linear" => seed_families::linear_family()?,
        "conv1d" | "conv2d" => conv::cases(operation)?,
        _ => return Ok(None),
    };

    Ok(Some(cases))
}

/// Mutation, comparison, logical and classification families.
fn predicate_cases(operation: &str) -> Result<Option<Vec<SeedCase>>, ValidationError> {
    let compare = seed_predicates::compare_family;
    let classify = seed_predicates::classify_family;
    let logical = seed_predicates::logical_binary_family;
    let cases = match operation {
        "copy" => seed_families::mutation_family(
            CopyValidation::contract(),
            ("copy", "copy_f32_cpu"),
            None,
        )?,
        "fill" => seed_families::mutation_family(
            FillValidation::contract(),
            ("fill", "fill_cpu_scalar"),
            Some(7.5f32.to_le_bytes().to_vec()),
        )?,
        "eq" => cpu_scalar(compare, EqValidation::contract(), "eq")?,
        "ne" => cpu_scalar(compare, NeValidation::contract(), "ne")?,
        "lt" => cpu_scalar(compare, LtValidation::contract(), "lt")?,
        "le" => cpu_scalar(compare, LeValidation::contract(), "le")?,
        "gt" => cpu_scalar(compare, GtValidation::contract(), "gt")?,
        "ge" => cpu_scalar(compare, GeValidation::contract(), "ge")?,
        "logical_and" => cpu_scalar(logical, LogicalAndValidation::contract(), "logical_and")?,
        "logical_or" => cpu_scalar(logical, LogicalOrValidation::contract(), "logical_or")?,
        "logical_not" => seed_predicates::logical_not_family(
            LogicalNotValidation::contract(),
            "logical_not_cpu_scalar",
        )?,
        "isfinite" => cpu_scalar(classify, IsFiniteValidation::contract(), "isfinite")?,
        "isnan" => cpu_scalar(classify, IsNanValidation::contract(), "isnan")?,
        "isinf" => cpu_scalar(classify, IsInfValidation::contract(), "isinf")?,
        _ => return Ok(None),
    };

    Ok(Some(cases))
}

/// Indexing, gather and scatter families.
fn indexing_cases(operation: &str) -> Result<Option<Vec<SeedCase>>, ValidationError> {
    let cases = match operation {
        "stack" => seed_families::stack_cases()?,
        "concatenate" => seed_families::concatenate_cases()?,
        "select" => seed_families::select_cases()?,
        "unfold" => seed_families::unfold_cases()?,
        "compact" => seed_families::compact_cases()?,
        "index" => seed_families::index_cases()?,
        "set_index" => seed_families::set_index_cases()?,
        "gather" => seed_families::gather_cases()?,
        "index_select" => seed_families::index_select_cases()?,
        "masked_select" => seed_families::masked_select_cases()?,
        "masked_fill" => seed_families::masked_fill_cases()?,
        "scatter" => seed_families::scatter_cases()?,
        "scatter_add" => seed_families::scatter_add_cases()?,
        "masked_scatter" => seed_families::masked_scatter_cases()?,
        _ => return Ok(None),
    };

    Ok(Some(cases))
}

/// The F64 and integer matrices are complete as generated; the F32 boundary shapes do not apply.
fn typed_family_cases(
    mut cases: Vec<SeedCase>,
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    if operation == "copy_host" {
        // The half materializer rows (forward and seeded VJP) join the integer rows, and each
        // executes the one registered kernel path like the integer rows.
        cases.extend(dtype_half::copy_host_cases());
        // So do the complex rows.
        cases.extend(dtype_complex::cases(operation)?);
    }

    let mut cases = with_forced_paths(cases, operation, all_dispatch_paths)?;
    if operation == "cast_int" {
        // The typed F32-source gradient scenarios run the one cast kernel and are never forced.
        cases.extend(cast_gradient_typed::cases());
    }

    Ok(cases)
}

/// The F32 matrix plus the boundary shapes, the half and the complex rows.
fn f32_family_cases(
    mut cases: Vec<SeedCase>,
    operation: &str,
    all_dispatch_paths: bool,
) -> Result<Vec<SeedCase>, ValidationError> {
    if crate::correctness::ternary_typed::FAMILIES.contains(&operation) {
        let mut selected = with_forced_paths(cases, operation, all_dispatch_paths)?;
        selected.extend(crate::correctness::ternary_typed::cases(operation));
        return Ok(selected);
    }

    let additional = seed_shapes::additional_cases(operation, &cases[0])?;
    let tanh: Vec<_> = if operation == "gelu" {
        additional
            .iter()
            .cloned()
            .map(seed_families::tanh_variant)
            .collect()
    } else {
        Vec::new()
    };

    cases.extend(additional);
    cases.extend(tanh);
    cases.extend(dtype_half::cases(operation)?);
    cases.extend(dtype_complex::cases(operation)?);
    with_forced_paths(cases, operation, all_dispatch_paths)
}

/// `name`'s family through `build`, over the one kernel path `"{name}_cpu_scalar"`.
fn cpu_scalar(
    build: FamilyBuilder,
    contract: OperationContract,
    name: &str,
) -> Result<Vec<SeedCase>, ValidationError> {
    build(contract, name, &format!("{name}_cpu_scalar"))
}

fn unary(contract: OperationContract, name: &str) -> Result<Vec<SeedCase>, ValidationError> {
    cpu_scalar(seed_families::unary_family, contract, name)
}

fn binary(contract: OperationContract, name: &str) -> Result<Vec<SeedCase>, ValidationError> {
    cpu_scalar(seed_families::binary_family, contract, name)
}

/// The mask matrix of `any` or `all`, then its boolean-input rows.
fn mask_cases(contract: OperationContract, name: &str) -> Result<Vec<SeedCase>, ValidationError> {
    let path = format!("{name}_cpu_scalar");
    let mut cases = seed_families::mask_family(contract, name, &path)?;
    cases.extend(seed_families::mask_bool_cases(contract, name, &path)?);

    Ok(cases)
}

fn with_attributes(mut cases: Vec<SeedCase>, attributes: Vec<u8>) -> Vec<SeedCase> {
    for case in &mut cases {
        case.attributes.clone_from(&attributes);
    }

    cases
}

fn clamp_attributes(min: f32, max: f32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(8);
    bytes.extend(min.to_le_bytes());
    bytes.extend(max.to_le_bytes());
    bytes
}
