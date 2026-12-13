//! Query registered kernel configurations in their original dispatch order.
use train_station::dtype::DtypeIdentity;
use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;
use train_station::{BOOL_DTYPE, F32_DTYPE};

use crate::correctness::oracle::{keeps_concrete_schedules, listed_schedules};

/// Whether the path is a mask reduction: it reads F32 or Bool and always publishes Bool.
pub(super) fn is_mask_reduction(path: &str) -> bool {
    path.starts_with("any_cpu_") || path.starts_with("all_cpu_")
}

/// The configurations of `path` for F32 operands.
pub(super) fn listed(
    path: &str,
    inputs: &[Layout],
    output: &Layout,
    limit: u32,
) -> Vec<(String, u32)> {
    listed_for(path, (inputs, F32_DTYPE.identity()), output, limit)
}

/// The configurations of `path` for operands of `input_dtype`. A predicate's output is Bool
/// and its schedule depends on the bytes the operands issue. Power and projection schedules
/// likewise carry the real operand dtype and output width.
pub(super) fn listed_for(
    path: &str,
    operands: (&[Layout], DtypeIdentity),
    output: &Layout,
    limit: u32,
) -> Vec<(String, u32)> {
    let (inputs, input_dtype) = operands;
    let mask = is_mask_reduction(path);

    let typed = path.starts_with("pow_cpu_")
        || path.starts_with("div_cpu_")
        || path.starts_with("lerp_cpu_")
        || path.starts_with("addcmul_cpu_")
        || path.starts_with("addcdiv_cpu_")
        || path.starts_with("maximum_cpu_")
        || path.starts_with("minimum_cpu_")
        || path.starts_with("pow_scalar_float_cpu_")
        || path.starts_with("bmm_cpu_")
        || path.starts_with("linear_cpu_")
        || path.starts_with("cumsum_")
        || path.starts_with("cumprod_");

    let input_specs: Vec<TensorSpec<&Layout>> = inputs
        .iter()
        .map(|layout| {
            spec(
                layout,
                if path.starts_with("logical_") {
                    BOOL_DTYPE.identity()
                } else if mask || typed {
                    input_dtype
                } else {
                    F32_DTYPE.identity()
                },
            )
        })
        .collect();

    let output_specs = [spec(
        output,
        if super::bool_result(path) {
            BOOL_DTYPE.identity()
        } else if typed {
            input_dtype
        } else {
            F32_DTYPE.identity()
        },
    )];

    let signature = KernelSignature {
        inputs: &input_specs,
        outputs: &output_specs,
        numerics: Numerics::STRICT,
    };
    let query = ConfigurationQuery::new(signature, None, limit);
    dispatch_names(path, query)
}

fn spec(layout: &Layout, dtype: DtypeIdentity) -> TensorSpec<&Layout> {
    TensorSpec {
        dtype,
        layout,
        device: CPU_DEVICE,
    }
}

/// Return from the enclosing function with the configurations of the first operation whose `<prefix>_cpu_`
/// prefix `path` carries.
macro_rules! isa_kernels {
    ($path:expr, $query:expr; $($prefix:literal => $scalar:ty, $sse:ty, $avx2:ty, $avx512:ty;)*) => {
        $(
            if $path.starts_with(concat!($prefix, "_cpu_")) {
                return Some(isa_names(
                    $path,
                    &(),
                    &<$scalar>::default(),
                    &<$sse>::default(),
                    &<$avx2>::default(),
                    &<$avx512>::default(),
                    $query,
                ));
            }
        )*
    };
}

fn dispatch_names(path: &str, query: ConfigurationQuery<'_>) -> Vec<(String, u32)> {
    if path.starts_with("lerp_cpu_") {
        return isa_names(
            path,
            &train_station::ops::LerpWeight::Scalar(train_station::ops::LerpScalar::Float(0.5)),
            &train_station::kernels::LerpCpuScalarKernel,
            &train_station::kernels::LerpCpuSseKernel,
            &train_station::kernels::LerpCpuAvx2Kernel,
            &train_station::kernels::LerpCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("addcdiv_cpu_") {
        return isa_names(
            path,
            &train_station::ops::AddcdivScalar::Int(1),
            &train_station::kernels::AddcdivCpuScalarKernel,
            &train_station::kernels::AddcdivCpuSseKernel,
            &train_station::kernels::AddcdivCpuAvx2Kernel,
            &train_station::kernels::AddcdivCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("addcmul_cpu_") {
        return isa_names(
            path,
            &train_station::ops::AddcmulScalar::Int(1),
            &train_station::kernels::AddcmulCpuScalarKernel,
            &train_station::kernels::AddcmulCpuSseKernel,
            &train_station::kernels::AddcmulCpuAvx2Kernel,
            &train_station::kernels::AddcmulCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("cumsum_f64_cpu_") {
        return isa_names(
            path,
            &-1i64,
            &train_station::kernels::CumSumF64CpuScalarKernel,
            &train_station::kernels::CumSumF64CpuSseKernel,
            &train_station::kernels::CumSumF64CpuAvx2Kernel,
            &train_station::kernels::CumSumF64CpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("cumprod_f64_cpu_") {
        return isa_names(
            path,
            &-1i64,
            &train_station::kernels::CumProdF64CpuScalarKernel,
            &train_station::kernels::CumProdF64CpuSseKernel,
            &train_station::kernels::CumProdF64CpuAvx2Kernel,
            &train_station::kernels::CumProdF64CpuAvx512Kernel,
            query,
        );
    }
    // Scan schedules depend on the unary layouts and issued bytes, not the scan axis.
    if path.starts_with("cumsum_cpu_") {
        return isa_names(
            path,
            &-1i64,
            &train_station::kernels::CumSumCpuScalarKernel,
            &train_station::kernels::CumSumCpuSseKernel,
            &train_station::kernels::CumSumCpuAvx2Kernel,
            &train_station::kernels::CumSumCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("cumprod_cpu_") {
        return isa_names(
            path,
            &-1i64,
            &train_station::kernels::CumProdCpuScalarKernel,
            &train_station::kernels::CumProdCpuSseKernel,
            &train_station::kernels::CumProdCpuAvx2Kernel,
            &train_station::kernels::CumProdCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("pow_scalar_float_cpu_") {
        return isa_names(
            path,
            &2.0f64.into(),
            &train_station::kernels::PowScalarFloatCpuScalarKernel,
            &train_station::kernels::PowScalarFloatCpuSseKernel,
            &train_station::kernels::PowScalarFloatCpuAvx2Kernel,
            &train_station::kernels::PowScalarFloatCpuAvx512Kernel,
            query,
        );
    }
    if let Some(names) = arithmetic_names(path, query)
        .or_else(|| smooth_names(path, query))
        .or_else(|| predicate_names(path, query))
    {
        return names;
    }
    if path.starts_with("pow_scalar_cpu_") || path.starts_with("fill_") {
        let exponent = 2.0f32;
        return scalar_attr(path, &exponent, query);
    }
    if path.starts_with("matmul_cpu_") {
        let attributes = train_station::ops::Matmul::default();
        return isa_names(
            path,
            &attributes,
            &train_station::kernels::MatmulCpuScalarKernel,
            &train_station::kernels::MatmulCpuSseKernel,
            &train_station::kernels::MatmulCpuAvx2Kernel,
            &train_station::kernels::MatmulCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("bmm_cpu_") {
        let attributes = train_station::ops::Bmm;
        return isa_names(
            path,
            &attributes,
            &train_station::kernels::BmmCpuScalarKernel,
            &train_station::kernels::BmmCpuSseKernel,
            &train_station::kernels::BmmCpuAvx2Kernel,
            &train_station::kernels::BmmCpuAvx512Kernel,
            query,
        );
    }
    if path.starts_with("linear_cpu_") {
        let inputs = query.signature().inputs;
        let attributes = train_station::ops::Linear::new(
            inputs[1].rank() == 1,
            inputs.get(2).map(|bias| bias.rank() == 0),
        );
        return isa_names(
            path,
            &attributes,
            &train_station::kernels::LinearCpuScalarKernel,
            &train_station::kernels::LinearCpuSseKernel,
            &train_station::kernels::LinearCpuAvx2Kernel,
            &train_station::kernels::LinearCpuAvx512Kernel,
            query,
        );
    }
    if REDUCTION_PREFIXES
        .iter()
        .any(|prefix| path.starts_with(prefix))
    {
        let options = train_station::ReduceOptions::new([-1isize], false);
        return reduction_schedules(path, &options, query);
    }
    Vec::new()
}

/// The path prefixes of the reduction kernels, which `reduction_schedules` selects among.
const REDUCTION_PREFIXES: [&str; 9] = [
    "sum_dims_cpu_",
    "product_cpu_",
    "mean_cpu_",
    "min_cpu_",
    "max_cpu_",
    "argmin_cpu_",
    "argmax_cpu_",
    "any_cpu_",
    "all_cpu_",
];

/// Elementwise arithmetic, exponential, logarithm and sign operations.
fn arithmetic_names(path: &str, query: ConfigurationQuery<'_>) -> Option<Vec<(String, u32)>> {
    use train_station::kernels::{
        AbsCpuAvx2Kernel, AbsCpuAvx512Kernel, AbsCpuScalarKernel, AbsCpuSseKernel,
        AddCpuAvx2Kernel, AddCpuAvx512Kernel, AddCpuScalarKernel, AddCpuSseKernel,
        DivCpuAvx2Kernel, DivCpuAvx512Kernel, DivCpuScalarKernel, DivCpuSseKernel,
        Exp2CpuAvx2Kernel, Exp2CpuAvx512Kernel, Exp2CpuScalarKernel, Exp2CpuSseKernel,
        ExpCpuAvx2Kernel, ExpCpuAvx512Kernel, ExpCpuScalarKernel, ExpCpuSseKernel,
        Expm1CpuAvx2Kernel, Expm1CpuAvx512Kernel, Expm1CpuScalarKernel, Expm1CpuSseKernel,
        FmodCpuAvx2Kernel, FmodCpuAvx512Kernel, FmodCpuScalarKernel, FmodCpuSseKernel,
        Log1pCpuAvx2Kernel, Log1pCpuAvx512Kernel, Log1pCpuScalarKernel, Log1pCpuSseKernel,
        Log2CpuAvx2Kernel, Log2CpuAvx512Kernel, Log2CpuScalarKernel, Log2CpuSseKernel,
        Log10CpuAvx2Kernel, Log10CpuAvx512Kernel, Log10CpuScalarKernel, Log10CpuSseKernel,
        LogAddExpCpuAvx2Kernel, LogAddExpCpuAvx512Kernel, LogAddExpCpuScalarKernel,
        LogAddExpCpuSseKernel, LogCpuAvx2Kernel, LogCpuAvx512Kernel, LogCpuScalarKernel,
        LogCpuSseKernel, MaximumCpuAvx2Kernel, MaximumCpuAvx512Kernel, MaximumCpuScalarKernel,
        MaximumCpuSseKernel, MinimumCpuAvx2Kernel, MinimumCpuAvx512Kernel, MinimumCpuScalarKernel,
        MinimumCpuSseKernel, MulCpuAvx2Kernel, MulCpuAvx512Kernel, MulCpuScalarKernel,
        MulCpuSseKernel, NegCpuAvx2Kernel, NegCpuAvx512Kernel, NegCpuScalarKernel, NegCpuSseKernel,
        PowCpuAvx2Kernel, PowCpuAvx512Kernel, PowCpuScalarKernel, PowCpuSseKernel,
        ReciprocalCpuAvx2Kernel, ReciprocalCpuAvx512Kernel, ReciprocalCpuScalarKernel,
        ReciprocalCpuSseKernel, RsqrtCpuAvx2Kernel, RsqrtCpuAvx512Kernel, RsqrtCpuScalarKernel,
        RsqrtCpuSseKernel, SignCpuAvx2Kernel, SignCpuAvx512Kernel, SignCpuScalarKernel,
        SignCpuSseKernel, SqrtCpuAvx2Kernel, SqrtCpuAvx512Kernel, SqrtCpuScalarKernel,
        SqrtCpuSseKernel, SubCpuAvx2Kernel, SubCpuAvx512Kernel, SubCpuScalarKernel,
        SubCpuSseKernel,
    };

    isa_kernels! {
        path, query;
        "add" => AddCpuScalarKernel, AddCpuSseKernel, AddCpuAvx2Kernel, AddCpuAvx512Kernel;
        "mul" => MulCpuScalarKernel, MulCpuSseKernel, MulCpuAvx2Kernel, MulCpuAvx512Kernel;
        "sub" => SubCpuScalarKernel, SubCpuSseKernel, SubCpuAvx2Kernel, SubCpuAvx512Kernel;
        "div" => DivCpuScalarKernel, DivCpuSseKernel, DivCpuAvx2Kernel, DivCpuAvx512Kernel;
        "pow" => PowCpuScalarKernel, PowCpuSseKernel, PowCpuAvx2Kernel, PowCpuAvx512Kernel;
        "fmod" => FmodCpuScalarKernel, FmodCpuSseKernel, FmodCpuAvx2Kernel, FmodCpuAvx512Kernel;
        "exp" => ExpCpuScalarKernel, ExpCpuSseKernel, ExpCpuAvx2Kernel, ExpCpuAvx512Kernel;
        "exp2" => Exp2CpuScalarKernel, Exp2CpuSseKernel, Exp2CpuAvx2Kernel, Exp2CpuAvx512Kernel;
        "expm1" => Expm1CpuScalarKernel, Expm1CpuSseKernel, Expm1CpuAvx2Kernel, Expm1CpuAvx512Kernel;
        "log" => LogCpuScalarKernel, LogCpuSseKernel, LogCpuAvx2Kernel, LogCpuAvx512Kernel;
        "logaddexp" => LogAddExpCpuScalarKernel, LogAddExpCpuSseKernel, LogAddExpCpuAvx2Kernel, LogAddExpCpuAvx512Kernel;
        "maximum" => MaximumCpuScalarKernel, MaximumCpuSseKernel, MaximumCpuAvx2Kernel, MaximumCpuAvx512Kernel;
        "minimum" => MinimumCpuScalarKernel, MinimumCpuSseKernel, MinimumCpuAvx2Kernel, MinimumCpuAvx512Kernel;
        "log2" => Log2CpuScalarKernel, Log2CpuSseKernel, Log2CpuAvx2Kernel, Log2CpuAvx512Kernel;
        "log10" => Log10CpuScalarKernel, Log10CpuSseKernel, Log10CpuAvx2Kernel, Log10CpuAvx512Kernel;
        "log1p" => Log1pCpuScalarKernel, Log1pCpuSseKernel, Log1pCpuAvx2Kernel, Log1pCpuAvx512Kernel;
        "sqrt" => SqrtCpuScalarKernel, SqrtCpuSseKernel, SqrtCpuAvx2Kernel, SqrtCpuAvx512Kernel;
        "rsqrt" => RsqrtCpuScalarKernel, RsqrtCpuSseKernel, RsqrtCpuAvx2Kernel, RsqrtCpuAvx512Kernel;
        "reciprocal" => ReciprocalCpuScalarKernel, ReciprocalCpuSseKernel, ReciprocalCpuAvx2Kernel, ReciprocalCpuAvx512Kernel;
        "abs" => AbsCpuScalarKernel, AbsCpuSseKernel, AbsCpuAvx2Kernel, AbsCpuAvx512Kernel;
        "neg" => NegCpuScalarKernel, NegCpuSseKernel, NegCpuAvx2Kernel, NegCpuAvx512Kernel;
        "sign" => SignCpuScalarKernel, SignCpuSseKernel, SignCpuAvx2Kernel, SignCpuAvx512Kernel;
    }

    None
}

/// Trigonometric, hyperbolic, error and activation operations, then `where_cond`, `square` and `sum`.
fn smooth_names(path: &str, query: ConfigurationQuery<'_>) -> Option<Vec<(String, u32)>> {
    use train_station::kernels::{
        AcosCpuAvx2Kernel, AcosCpuAvx512Kernel, AcosCpuScalarKernel, AcosCpuSseKernel,
        AcoshCpuAvx2Kernel, AcoshCpuAvx512Kernel, AcoshCpuScalarKernel, AcoshCpuSseKernel,
        AsinCpuAvx2Kernel, AsinCpuAvx512Kernel, AsinCpuScalarKernel, AsinCpuSseKernel,
        AsinhCpuAvx2Kernel, AsinhCpuAvx512Kernel, AsinhCpuScalarKernel, AsinhCpuSseKernel,
        Atan2CpuAvx2Kernel, Atan2CpuAvx512Kernel, Atan2CpuScalarKernel, Atan2CpuSseKernel,
        AtanCpuAvx2Kernel, AtanCpuAvx512Kernel, AtanCpuScalarKernel, AtanCpuSseKernel,
        AtanhCpuAvx2Kernel, AtanhCpuAvx512Kernel, AtanhCpuScalarKernel, AtanhCpuSseKernel,
        CosCpuAvx2Kernel, CosCpuAvx512Kernel, CosCpuScalarKernel, CosCpuSseKernel,
        CoshCpuAvx2Kernel, CoshCpuAvx512Kernel, CoshCpuScalarKernel, CoshCpuSseKernel,
        ErfCpuAvx2Kernel, ErfCpuAvx512Kernel, ErfCpuScalarKernel, ErfCpuSseKernel,
        ErfcCpuAvx2Kernel, ErfcCpuAvx512Kernel, ErfcCpuScalarKernel, ErfcCpuSseKernel,
        ReluCpuAvx2Kernel, ReluCpuAvx512Kernel, ReluCpuScalarKernel, ReluCpuSseKernel,
        SigmoidCpuAvx2Kernel, SigmoidCpuAvx512Kernel, SigmoidCpuScalarKernel, SigmoidCpuSseKernel,
        SiluCpuAvx2Kernel, SiluCpuAvx512Kernel, SiluCpuScalarKernel, SiluCpuSseKernel,
        SinCpuAvx2Kernel, SinCpuAvx512Kernel, SinCpuScalarKernel, SinCpuSseKernel,
        SinhCpuAvx2Kernel, SinhCpuAvx512Kernel, SinhCpuScalarKernel, SinhCpuSseKernel,
        SquareCpuAvx2Kernel, SquareCpuAvx512Kernel, SquareCpuScalarKernel, SquareCpuSseKernel,
        SumCpuAvx2Kernel, SumCpuAvx512Kernel, SumCpuScalarKernel, SumCpuSseKernel,
        TanCpuAvx2Kernel, TanCpuAvx512Kernel, TanCpuScalarKernel, TanCpuSseKernel,
        TanhCpuAvx2Kernel, TanhCpuAvx512Kernel, TanhCpuScalarKernel, TanhCpuSseKernel,
        WhereCondCpuAvx2Kernel, WhereCondCpuAvx512Kernel, WhereCondCpuScalarKernel,
        WhereCondCpuSseKernel,
    };

    isa_kernels! {
        path, query;
        "sin" => SinCpuScalarKernel, SinCpuSseKernel, SinCpuAvx2Kernel, SinCpuAvx512Kernel;
        "cos" => CosCpuScalarKernel, CosCpuSseKernel, CosCpuAvx2Kernel, CosCpuAvx512Kernel;
        "tan" => TanCpuScalarKernel, TanCpuSseKernel, TanCpuAvx2Kernel, TanCpuAvx512Kernel;
        "asin" => AsinCpuScalarKernel, AsinCpuSseKernel, AsinCpuAvx2Kernel, AsinCpuAvx512Kernel;
        "acos" => AcosCpuScalarKernel, AcosCpuSseKernel, AcosCpuAvx2Kernel, AcosCpuAvx512Kernel;
        "atan" => AtanCpuScalarKernel, AtanCpuSseKernel, AtanCpuAvx2Kernel, AtanCpuAvx512Kernel;
        "atan2" => Atan2CpuScalarKernel, Atan2CpuSseKernel, Atan2CpuAvx2Kernel, Atan2CpuAvx512Kernel;
        "sinh" => SinhCpuScalarKernel, SinhCpuSseKernel, SinhCpuAvx2Kernel, SinhCpuAvx512Kernel;
        "cosh" => CoshCpuScalarKernel, CoshCpuSseKernel, CoshCpuAvx2Kernel, CoshCpuAvx512Kernel;
        "tanh" => TanhCpuScalarKernel, TanhCpuSseKernel, TanhCpuAvx2Kernel, TanhCpuAvx512Kernel;
        "asinh" => AsinhCpuScalarKernel, AsinhCpuSseKernel, AsinhCpuAvx2Kernel, AsinhCpuAvx512Kernel;
        "acosh" => AcoshCpuScalarKernel, AcoshCpuSseKernel, AcoshCpuAvx2Kernel, AcoshCpuAvx512Kernel;
        "atanh" => AtanhCpuScalarKernel, AtanhCpuSseKernel, AtanhCpuAvx2Kernel, AtanhCpuAvx512Kernel;
        "erf" => ErfCpuScalarKernel, ErfCpuSseKernel, ErfCpuAvx2Kernel, ErfCpuAvx512Kernel;
        "erfc" => ErfcCpuScalarKernel, ErfcCpuSseKernel, ErfcCpuAvx2Kernel, ErfcCpuAvx512Kernel;
        "relu" => ReluCpuScalarKernel, ReluCpuSseKernel, ReluCpuAvx2Kernel, ReluCpuAvx512Kernel;
        "sigmoid" => SigmoidCpuScalarKernel, SigmoidCpuSseKernel, SigmoidCpuAvx2Kernel, SigmoidCpuAvx512Kernel;
        "silu" => SiluCpuScalarKernel, SiluCpuSseKernel, SiluCpuAvx2Kernel, SiluCpuAvx512Kernel;
        "where_cond" => WhereCondCpuScalarKernel, WhereCondCpuSseKernel, WhereCondCpuAvx2Kernel, WhereCondCpuAvx512Kernel;
        "square" => SquareCpuScalarKernel, SquareCpuSseKernel, SquareCpuAvx2Kernel, SquareCpuAvx512Kernel;
        "sum" => SumCpuScalarKernel, SumCpuSseKernel, SumCpuAvx2Kernel, SumCpuAvx512Kernel;
    }

    None
}

/// Comparison, logical and classification operations.
fn predicate_names(path: &str, query: ConfigurationQuery<'_>) -> Option<Vec<(String, u32)>> {
    use train_station::kernels::{
        EqCpuAvx2Kernel, EqCpuAvx512Kernel, EqCpuScalarKernel, EqCpuSseKernel, GeCpuAvx2Kernel,
        GeCpuAvx512Kernel, GeCpuScalarKernel, GeCpuSseKernel, GtCpuAvx2Kernel, GtCpuAvx512Kernel,
        GtCpuScalarKernel, GtCpuSseKernel, IsFiniteCpuAvx2Kernel, IsFiniteCpuAvx512Kernel,
        IsFiniteCpuScalarKernel, IsFiniteCpuSseKernel, IsInfCpuAvx2Kernel, IsInfCpuAvx512Kernel,
        IsInfCpuScalarKernel, IsInfCpuSseKernel, IsNanCpuAvx2Kernel, IsNanCpuAvx512Kernel,
        IsNanCpuScalarKernel, IsNanCpuSseKernel, LeCpuAvx2Kernel, LeCpuAvx512Kernel,
        LeCpuScalarKernel, LeCpuSseKernel, LogicalAndCpuAvx2Kernel, LogicalAndCpuAvx512Kernel,
        LogicalAndCpuScalarKernel, LogicalAndCpuSseKernel, LogicalNotCpuAvx2Kernel,
        LogicalNotCpuAvx512Kernel, LogicalNotCpuScalarKernel, LogicalNotCpuSseKernel,
        LogicalOrCpuAvx2Kernel, LogicalOrCpuAvx512Kernel, LogicalOrCpuScalarKernel,
        LogicalOrCpuSseKernel, LtCpuAvx2Kernel, LtCpuAvx512Kernel, LtCpuScalarKernel,
        LtCpuSseKernel, NeCpuAvx2Kernel, NeCpuAvx512Kernel, NeCpuScalarKernel, NeCpuSseKernel,
    };

    isa_kernels! {
        path, query;
        "eq" => EqCpuScalarKernel, EqCpuSseKernel, EqCpuAvx2Kernel, EqCpuAvx512Kernel;
        "ne" => NeCpuScalarKernel, NeCpuSseKernel, NeCpuAvx2Kernel, NeCpuAvx512Kernel;
        "lt" => LtCpuScalarKernel, LtCpuSseKernel, LtCpuAvx2Kernel, LtCpuAvx512Kernel;
        "le" => LeCpuScalarKernel, LeCpuSseKernel, LeCpuAvx2Kernel, LeCpuAvx512Kernel;
        "gt" => GtCpuScalarKernel, GtCpuSseKernel, GtCpuAvx2Kernel, GtCpuAvx512Kernel;
        "ge" => GeCpuScalarKernel, GeCpuSseKernel, GeCpuAvx2Kernel, GeCpuAvx512Kernel;
        "logical_and" => LogicalAndCpuScalarKernel, LogicalAndCpuSseKernel, LogicalAndCpuAvx2Kernel, LogicalAndCpuAvx512Kernel;
        "logical_or" => LogicalOrCpuScalarKernel, LogicalOrCpuSseKernel, LogicalOrCpuAvx2Kernel, LogicalOrCpuAvx512Kernel;
        "logical_not" => LogicalNotCpuScalarKernel, LogicalNotCpuSseKernel, LogicalNotCpuAvx2Kernel, LogicalNotCpuAvx512Kernel;
        "isfinite" => IsFiniteCpuScalarKernel, IsFiniteCpuSseKernel, IsFiniteCpuAvx2Kernel, IsFiniteCpuAvx512Kernel;
        "isnan" => IsNanCpuScalarKernel, IsNanCpuSseKernel, IsNanCpuAvx2Kernel, IsNanCpuAvx512Kernel;
        "isinf" => IsInfCpuScalarKernel, IsInfCpuSseKernel, IsInfCpuAvx2Kernel, IsInfCpuAvx512Kernel;
    }

    None
}

/// How one reduction family selects its ISA kernel for `options`.
type ReductionSelector =
    fn(&str, &train_station::ReduceOptions, ConfigurationQuery<'_>) -> Vec<(String, u32)>;

/// The `(prefix, selector)` table of the reduction families; each selector lists one family's four ISA
/// kernels for the reduction `options`.
macro_rules! reduction_families {
    ($($prefix:literal => $scalar:ident, $sse:ident, $avx2:ident, $avx512:ident;)*) => {
        [$((
            $prefix,
            (|path, options, query| {
                isa_names(path, options, &$scalar, &$sse, &$avx2, &$avx512, query)
            }) as ReductionSelector,
        )),*]
    };
}

pub(in crate::correctness::oracle::invariance) fn reduction_schedules(
    path: &str,
    options: &train_station::ReduceOptions,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)> {
    use train_station::kernels::{
        AllCpuAvx2Kernel, AllCpuAvx512Kernel, AllCpuScalarKernel, AllCpuSseKernel,
        AnyCpuAvx2Kernel, AnyCpuAvx512Kernel, AnyCpuScalarKernel, AnyCpuSseKernel,
        ArgMaxCpuAvx2Kernel, ArgMaxCpuAvx512Kernel, ArgMaxCpuScalarKernel, ArgMaxCpuSseKernel,
        ArgMinCpuAvx2Kernel, ArgMinCpuAvx512Kernel, ArgMinCpuScalarKernel, ArgMinCpuSseKernel,
        MaxCpuAvx2Kernel, MaxCpuAvx512Kernel, MaxCpuScalarKernel, MaxCpuSseKernel,
        MeanCpuAvx2Kernel, MeanCpuAvx512Kernel, MeanCpuScalarKernel, MeanCpuSseKernel,
        MinCpuAvx2Kernel, MinCpuAvx512Kernel, MinCpuScalarKernel, MinCpuSseKernel,
        ProductCpuAvx2Kernel, ProductCpuAvx512Kernel, ProductCpuScalarKernel, ProductCpuSseKernel,
        SumDimsCpuAvx2Kernel, SumDimsCpuAvx512Kernel, SumDimsCpuScalarKernel, SumDimsCpuSseKernel,
    };

    match path {
        "product_complex_cpu" => {
            return names_of_attr(
                &train_station::kernels::ProductComplexCpuKernel,
                options,
                query,
            );
        }
        "mean_complex_cpu" => {
            return names_of_attr(
                &train_station::kernels::MeanComplexCpuKernel,
                options,
                query,
            );
        }
        _ => {}
    }

    let families: [(&str, ReductionSelector); 8] = reduction_families! {
        "sum_dims_cpu_" => SumDimsCpuScalarKernel, SumDimsCpuSseKernel, SumDimsCpuAvx2Kernel, SumDimsCpuAvx512Kernel;
        "product_cpu_" => ProductCpuScalarKernel, ProductCpuSseKernel, ProductCpuAvx2Kernel, ProductCpuAvx512Kernel;
        "mean_cpu_" => MeanCpuScalarKernel, MeanCpuSseKernel, MeanCpuAvx2Kernel, MeanCpuAvx512Kernel;
        "min_cpu_" => MinCpuScalarKernel, MinCpuSseKernel, MinCpuAvx2Kernel, MinCpuAvx512Kernel;
        "argmin_cpu_" => ArgMinCpuScalarKernel, ArgMinCpuSseKernel, ArgMinCpuAvx2Kernel, ArgMinCpuAvx512Kernel;
        "argmax_cpu_" => ArgMaxCpuScalarKernel, ArgMaxCpuSseKernel, ArgMaxCpuAvx2Kernel, ArgMaxCpuAvx512Kernel;
        "any_cpu_" => AnyCpuScalarKernel, AnyCpuSseKernel, AnyCpuAvx2Kernel, AnyCpuAvx512Kernel;
        "all_cpu_" => AllCpuScalarKernel, AllCpuSseKernel, AllCpuAvx2Kernel, AllCpuAvx512Kernel;
    };

    if let Some((_, select)) = families.iter().find(|(prefix, _)| path.starts_with(prefix)) {
        return select(path, options, query);
    }

    isa_names(
        path,
        options,
        &MaxCpuScalarKernel,
        &MaxCpuSseKernel,
        &MaxCpuAvx2Kernel,
        &MaxCpuAvx512Kernel,
        query,
    )
}

/// The configurations of the kernel whose ISA `path` names: AVX-512 over AVX2 over SSE over scalar.
fn isa_names<A, Ks, Ksse, Kavx2, Kavx512>(
    path: &str,
    attributes: &A,
    scalar: &Ks,
    sse: &Ksse,
    avx2: &Kavx2,
    avx512: &Kavx512,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)>
where
    Ks: Kernel<Attributes = A>,
    Ksse: Kernel<Attributes = A>,
    Kavx2: Kernel<Attributes = A>,
    Kavx512: Kernel<Attributes = A>,
{
    if path.contains("avx512") {
        names_of_attr(avx512, attributes, query)
    } else if path.contains("avx2") {
        names_of_attr(avx2, attributes, query)
    } else if path.contains("sse") {
        names_of_attr(sse, attributes, query)
    } else {
        names_of_attr(scalar, attributes, query)
    }
}

fn scalar_attr(path: &str, value: &f32, query: ConfigurationQuery<'_>) -> Vec<(String, u32)> {
    use train_station::kernels::{
        FillCpuScalarKernel, PowScalarCpuAvx2Kernel, PowScalarCpuAvx512Kernel,
        PowScalarCpuScalarKernel, PowScalarCpuSseKernel,
    };

    if path.starts_with("fill_") {
        return names_of_attr(
            &FillCpuScalarKernel,
            &train_station::ops::FillScalar::from(*value),
            query,
        );
    }

    isa_names(
        path,
        &train_station::tensor::ScalarRhs::from(*value),
        &PowScalarCpuScalarKernel,
        &PowScalarCpuSseKernel,
        &PowScalarCpuAvx2Kernel,
        &PowScalarCpuAvx512Kernel,
        query,
    )
}

pub(in crate::correctness::oracle::invariance) fn names_of_attr<K>(
    kernel: &K,
    attributes: &K::Attributes,
    query: ConfigurationQuery<'_>,
) -> Vec<(String, u32)>
where
    K: Kernel,
{
    if !kernel.supports(attributes, query.signature()) {
        return Vec::new();
    }

    listed_schedules(kernel, attributes, query, keeps_concrete_schedules)
}
