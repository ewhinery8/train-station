//! The per-operation kernel sets of the F64 schedule query: one [`Isas`] table per family.

use train_station::kernels::{
    AbsF64CpuAvx2Kernel, AbsF64CpuAvx512Kernel, AbsF64CpuScalarKernel, AbsF64CpuSseKernel,
    AcosF64CpuAvx2Kernel, AcosF64CpuAvx512Kernel, AcosF64CpuScalarKernel, AcosF64CpuSseKernel,
    AcoshF64CpuAvx2Kernel, AcoshF64CpuAvx512Kernel, AcoshF64CpuScalarKernel, AcoshF64CpuSseKernel,
    AddCpuAvx2Kernel, AddCpuAvx512Kernel, AddCpuScalarKernel, AddCpuSseKernel, AddF64CpuAvx2Kernel,
    AddF64CpuAvx512Kernel, AddF64CpuScalarKernel, AddF64CpuSseKernel, AsinF64CpuAvx2Kernel,
    AsinF64CpuAvx512Kernel, AsinF64CpuScalarKernel, AsinF64CpuSseKernel, AsinhF64CpuAvx2Kernel,
    AsinhF64CpuAvx512Kernel, AsinhF64CpuScalarKernel, AsinhF64CpuSseKernel, Atan2F64CpuAvx2Kernel,
    Atan2F64CpuAvx512Kernel, Atan2F64CpuScalarKernel, Atan2F64CpuSseKernel, AtanF64CpuAvx2Kernel,
    AtanF64CpuAvx512Kernel, AtanF64CpuScalarKernel, AtanF64CpuSseKernel, AtanhF64CpuAvx2Kernel,
    AtanhF64CpuAvx512Kernel, AtanhF64CpuScalarKernel, AtanhF64CpuSseKernel, CastCpuKernel,
    ClampF64CpuAvx2Kernel, ClampF64CpuAvx512Kernel, ClampF64CpuScalarKernel, ClampF64CpuSseKernel,
    CosF64CpuAvx2Kernel, CosF64CpuAvx512Kernel, CosF64CpuScalarKernel, CosF64CpuSseKernel,
    CoshF64CpuAvx2Kernel, CoshF64CpuAvx512Kernel, CoshF64CpuScalarKernel, CoshF64CpuSseKernel,
    DivCpuAvx2Kernel, DivCpuAvx512Kernel, DivCpuScalarKernel, DivCpuSseKernel, DivF64CpuAvx2Kernel,
    DivF64CpuAvx512Kernel, DivF64CpuScalarKernel, DivF64CpuSseKernel, ErfF64CpuAvx2Kernel,
    ErfF64CpuAvx512Kernel, ErfF64CpuScalarKernel, ErfF64CpuSseKernel, ErfcF64CpuAvx2Kernel,
    ErfcF64CpuAvx512Kernel, ErfcF64CpuScalarKernel, ErfcF64CpuSseKernel, Exp2F64CpuAvx2Kernel,
    Exp2F64CpuAvx512Kernel, Exp2F64CpuScalarKernel, Exp2F64CpuSseKernel, ExpF64CpuAvx2Kernel,
    ExpF64CpuAvx512Kernel, ExpF64CpuScalarKernel, ExpF64CpuSseKernel, Expm1F64CpuAvx2Kernel,
    Expm1F64CpuAvx512Kernel, Expm1F64CpuScalarKernel, Expm1F64CpuSseKernel, GeluF64CpuAvx2Kernel,
    GeluF64CpuAvx512Kernel, GeluF64CpuScalarKernel, GeluF64CpuSseKernel, LeakyReluF64CpuAvx2Kernel,
    LeakyReluF64CpuAvx512Kernel, LeakyReluF64CpuScalarKernel, LeakyReluF64CpuSseKernel,
    Log1pF64CpuAvx2Kernel, Log1pF64CpuAvx512Kernel, Log1pF64CpuScalarKernel, Log1pF64CpuSseKernel,
    Log2F64CpuAvx2Kernel, Log2F64CpuAvx512Kernel, Log2F64CpuScalarKernel, Log2F64CpuSseKernel,
    Log10F64CpuAvx2Kernel, Log10F64CpuAvx512Kernel, Log10F64CpuScalarKernel, Log10F64CpuSseKernel,
    LogAddExpF64CpuAvx2Kernel, LogAddExpF64CpuAvx512Kernel, LogAddExpF64CpuScalarKernel,
    LogAddExpF64CpuSseKernel, LogF64CpuAvx2Kernel, LogF64CpuAvx512Kernel, LogF64CpuScalarKernel,
    LogF64CpuSseKernel, MatmulF64CpuKernel, MulCpuAvx2Kernel, MulCpuAvx512Kernel,
    MulCpuScalarKernel, MulCpuSseKernel, MulF64CpuAvx2Kernel, MulF64CpuAvx512Kernel,
    MulF64CpuScalarKernel, MulF64CpuSseKernel, NegF64CpuAvx2Kernel, NegF64CpuAvx512Kernel,
    NegF64CpuScalarKernel, NegF64CpuSseKernel, PowF64CpuAvx2Kernel, PowF64CpuAvx512Kernel,
    PowF64CpuScalarKernel, PowF64CpuSseKernel, PowScalarFloatCpuAvx2Kernel,
    PowScalarFloatCpuAvx512Kernel, PowScalarFloatCpuScalarKernel, PowScalarFloatCpuSseKernel,
    ReciprocalF64CpuAvx2Kernel, ReciprocalF64CpuAvx512Kernel, ReciprocalF64CpuScalarKernel,
    ReciprocalF64CpuSseKernel, ReluF64CpuAvx2Kernel, ReluF64CpuAvx512Kernel,
    ReluF64CpuScalarKernel, ReluF64CpuSseKernel, RsqrtF64CpuAvx2Kernel, RsqrtF64CpuAvx512Kernel,
    RsqrtF64CpuScalarKernel, RsqrtF64CpuSseKernel, SigmoidF64CpuAvx2Kernel,
    SigmoidF64CpuAvx512Kernel, SigmoidF64CpuScalarKernel, SigmoidF64CpuSseKernel,
    SignF64CpuAvx2Kernel, SignF64CpuAvx512Kernel, SignF64CpuScalarKernel, SignF64CpuSseKernel,
    SiluF64CpuAvx2Kernel, SiluF64CpuAvx512Kernel, SiluF64CpuScalarKernel, SiluF64CpuSseKernel,
    SinF64CpuAvx2Kernel, SinF64CpuAvx512Kernel, SinF64CpuScalarKernel, SinF64CpuSseKernel,
    SinhF64CpuAvx2Kernel, SinhF64CpuAvx512Kernel, SinhF64CpuScalarKernel, SinhF64CpuSseKernel,
    SqrtF64CpuAvx2Kernel, SqrtF64CpuAvx512Kernel, SqrtF64CpuScalarKernel, SqrtF64CpuSseKernel,
    SquareF64CpuAvx2Kernel, SquareF64CpuAvx512Kernel, SquareF64CpuScalarKernel,
    SquareF64CpuSseKernel, SubCpuAvx2Kernel, SubCpuAvx512Kernel, SubCpuScalarKernel,
    SubCpuSseKernel, SubF64CpuAvx2Kernel, SubF64CpuAvx512Kernel, SubF64CpuScalarKernel,
    SubF64CpuSseKernel, SumF64CpuAvx2Kernel, SumF64CpuAvx512Kernel, SumF64CpuScalarKernel,
    SumF64CpuSseKernel, TanF64CpuAvx2Kernel, TanF64CpuAvx512Kernel, TanF64CpuScalarKernel,
    TanF64CpuSseKernel, TanhF64CpuAvx2Kernel, TanhF64CpuAvx512Kernel, TanhF64CpuScalarKernel,
    TanhF64CpuSseKernel,
};

use super::{Isas, Signature};

#[allow(clippy::too_many_arguments)]
pub(super) fn schedules(
    family: &str,
    path: &str,
    (signature, attributes): (&Signature, &[u8]),
    limit: u32,
) -> Vec<(String, u32)> {
    match family {
        "maximum_f64" => Isas(
            train_station::kernels::MaximumF64CpuScalarKernel,
            train_station::kernels::MaximumF64CpuSseKernel,
            train_station::kernels::MaximumF64CpuAvx2Kernel,
            train_station::kernels::MaximumF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "minimum_f64" => Isas(
            train_station::kernels::MinimumF64CpuScalarKernel,
            train_station::kernels::MinimumF64CpuSseKernel,
            train_station::kernels::MinimumF64CpuAvx2Kernel,
            train_station::kernels::MinimumF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "atan2_f64" => Isas(
            Atan2F64CpuScalarKernel,
            Atan2F64CpuSseKernel,
            Atan2F64CpuAvx2Kernel,
            Atan2F64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "logaddexp_f64" => Isas(
            LogAddExpF64CpuScalarKernel,
            LogAddExpF64CpuSseKernel,
            LogAddExpF64CpuAvx2Kernel,
            LogAddExpF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "pow_f64" => Isas(
            PowF64CpuScalarKernel,
            PowF64CpuSseKernel,
            PowF64CpuAvx2Kernel,
            PowF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "pow_scalar_f64" => Isas(
            PowScalarFloatCpuScalarKernel,
            PowScalarFloatCpuSseKernel,
            PowScalarFloatCpuAvx2Kernel,
            PowScalarFloatCpuAvx512Kernel,
        )
        .names_decoded(path, attributes, signature, limit),
        "gelu_f64" => Isas(
            GeluF64CpuScalarKernel,
            GeluF64CpuSseKernel,
            GeluF64CpuAvx2Kernel,
            GeluF64CpuAvx512Kernel,
        )
        .names_decoded(path, attributes, signature, limit),
        "leaky_relu_f64" => Isas(
            LeakyReluF64CpuScalarKernel,
            LeakyReluF64CpuSseKernel,
            LeakyReluF64CpuAvx2Kernel,
            LeakyReluF64CpuAvx512Kernel,
        )
        .names_decoded(path, attributes, signature, limit),
        "clamp_f64" => Isas(
            ClampF64CpuScalarKernel,
            ClampF64CpuSseKernel,
            ClampF64CpuAvx2Kernel,
            ClampF64CpuAvx512Kernel,
        )
        .names_decoded(path, attributes, signature, limit),
        "add_f64" => Isas(
            AddF64CpuScalarKernel,
            AddF64CpuSseKernel,
            AddF64CpuAvx2Kernel,
            AddF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sub_f64" => Isas(
            SubF64CpuScalarKernel,
            SubF64CpuSseKernel,
            SubF64CpuAvx2Kernel,
            SubF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "mul_f64" => Isas(
            MulF64CpuScalarKernel,
            MulF64CpuSseKernel,
            MulF64CpuAvx2Kernel,
            MulF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "div_f64" => Isas(
            DivF64CpuScalarKernel,
            DivF64CpuSseKernel,
            DivF64CpuAvx2Kernel,
            DivF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "square_f64" => Isas(
            SquareF64CpuScalarKernel,
            SquareF64CpuSseKernel,
            SquareF64CpuAvx2Kernel,
            SquareF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "abs_f64" => Isas(
            AbsF64CpuScalarKernel,
            AbsF64CpuSseKernel,
            AbsF64CpuAvx2Kernel,
            AbsF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "neg_f64" => Isas(
            NegF64CpuScalarKernel,
            NegF64CpuSseKernel,
            NegF64CpuAvx2Kernel,
            NegF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sign_f64" => Isas(
            SignF64CpuScalarKernel,
            SignF64CpuSseKernel,
            SignF64CpuAvx2Kernel,
            SignF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "exp_f64" => Isas(
            ExpF64CpuScalarKernel,
            ExpF64CpuSseKernel,
            ExpF64CpuAvx2Kernel,
            ExpF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "exp2_f64" => Isas(
            Exp2F64CpuScalarKernel,
            Exp2F64CpuSseKernel,
            Exp2F64CpuAvx2Kernel,
            Exp2F64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "expm1_f64" => Isas(
            Expm1F64CpuScalarKernel,
            Expm1F64CpuSseKernel,
            Expm1F64CpuAvx2Kernel,
            Expm1F64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "log_f64" => Isas(
            LogF64CpuScalarKernel,
            LogF64CpuSseKernel,
            LogF64CpuAvx2Kernel,
            LogF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "log2_f64" => Isas(
            Log2F64CpuScalarKernel,
            Log2F64CpuSseKernel,
            Log2F64CpuAvx2Kernel,
            Log2F64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "log10_f64" => Isas(
            Log10F64CpuScalarKernel,
            Log10F64CpuSseKernel,
            Log10F64CpuAvx2Kernel,
            Log10F64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "log1p_f64" => Isas(
            Log1pF64CpuScalarKernel,
            Log1pF64CpuSseKernel,
            Log1pF64CpuAvx2Kernel,
            Log1pF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sqrt_f64" => Isas(
            SqrtF64CpuScalarKernel,
            SqrtF64CpuSseKernel,
            SqrtF64CpuAvx2Kernel,
            SqrtF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "rsqrt_f64" => Isas(
            RsqrtF64CpuScalarKernel,
            RsqrtF64CpuSseKernel,
            RsqrtF64CpuAvx2Kernel,
            RsqrtF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "reciprocal_f64" => Isas(
            ReciprocalF64CpuScalarKernel,
            ReciprocalF64CpuSseKernel,
            ReciprocalF64CpuAvx2Kernel,
            ReciprocalF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sin_f64" => Isas(
            SinF64CpuScalarKernel,
            SinF64CpuSseKernel,
            SinF64CpuAvx2Kernel,
            SinF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "cos_f64" => Isas(
            CosF64CpuScalarKernel,
            CosF64CpuSseKernel,
            CosF64CpuAvx2Kernel,
            CosF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "tan_f64" => Isas(
            TanF64CpuScalarKernel,
            TanF64CpuSseKernel,
            TanF64CpuAvx2Kernel,
            TanF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "asin_f64" => Isas(
            AsinF64CpuScalarKernel,
            AsinF64CpuSseKernel,
            AsinF64CpuAvx2Kernel,
            AsinF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "acos_f64" => Isas(
            AcosF64CpuScalarKernel,
            AcosF64CpuSseKernel,
            AcosF64CpuAvx2Kernel,
            AcosF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "atan_f64" => Isas(
            AtanF64CpuScalarKernel,
            AtanF64CpuSseKernel,
            AtanF64CpuAvx2Kernel,
            AtanF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sinh_f64" => Isas(
            SinhF64CpuScalarKernel,
            SinhF64CpuSseKernel,
            SinhF64CpuAvx2Kernel,
            SinhF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "cosh_f64" => Isas(
            CoshF64CpuScalarKernel,
            CoshF64CpuSseKernel,
            CoshF64CpuAvx2Kernel,
            CoshF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "tanh_f64" => Isas(
            TanhF64CpuScalarKernel,
            TanhF64CpuSseKernel,
            TanhF64CpuAvx2Kernel,
            TanhF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "asinh_f64" => Isas(
            AsinhF64CpuScalarKernel,
            AsinhF64CpuSseKernel,
            AsinhF64CpuAvx2Kernel,
            AsinhF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "acosh_f64" => Isas(
            AcoshF64CpuScalarKernel,
            AcoshF64CpuSseKernel,
            AcoshF64CpuAvx2Kernel,
            AcoshF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "atanh_f64" => Isas(
            AtanhF64CpuScalarKernel,
            AtanhF64CpuSseKernel,
            AtanhF64CpuAvx2Kernel,
            AtanhF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "erf_f64" => Isas(
            ErfF64CpuScalarKernel,
            ErfF64CpuSseKernel,
            ErfF64CpuAvx2Kernel,
            ErfF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "erfc_f64" => Isas(
            ErfcF64CpuScalarKernel,
            ErfcF64CpuSseKernel,
            ErfcF64CpuAvx2Kernel,
            ErfcF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sigmoid_f64" => Isas(
            SigmoidF64CpuScalarKernel,
            SigmoidF64CpuSseKernel,
            SigmoidF64CpuAvx2Kernel,
            SigmoidF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "silu_f64" => Isas(
            SiluF64CpuScalarKernel,
            SiluF64CpuSseKernel,
            SiluF64CpuAvx2Kernel,
            SiluF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "relu_f64" => Isas(
            ReluF64CpuScalarKernel,
            ReluF64CpuSseKernel,
            ReluF64CpuAvx2Kernel,
            ReluF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sum_f64" => Isas(
            SumF64CpuScalarKernel,
            SumF64CpuSseKernel,
            SumF64CpuAvx2Kernel,
            SumF64CpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "matmul_f64" => Isas(
            MatmulF64CpuKernel::<0>,
            MatmulF64CpuKernel::<1>,
            MatmulF64CpuKernel::<2>,
            MatmulF64CpuKernel::<3>,
        )
        .names(
            path,
            &train_station::ops::Matmul::default(),
            signature,
            limit,
        ),
        "bmm_f64" => Isas(
            train_station::kernels::BmmCpuScalarKernel,
            train_station::kernels::BmmCpuSseKernel,
            train_station::kernels::BmmCpuAvx2Kernel,
            train_station::kernels::BmmCpuAvx512Kernel,
        )
        .names(path, &train_station::ops::Bmm, signature, limit),
        "linear_f64" => Isas(
            train_station::kernels::LinearCpuScalarKernel,
            train_station::kernels::LinearCpuSseKernel,
            train_station::kernels::LinearCpuAvx2Kernel,
            train_station::kernels::LinearCpuAvx512Kernel,
        )
        .names(
            path,
            &train_station::ops::Linear::new(
                signature.inputs[1].0.rank() == 1,
                signature
                    .inputs
                    .get(2)
                    .map(|(layout, _)| layout.rank() == 0),
            ),
            signature,
            limit,
        ),
        "cast_f32_to_f64" => Isas(
            CastCpuKernel::<true, 0>,
            CastCpuKernel::<true, 1>,
            CastCpuKernel::<true, 2>,
            CastCpuKernel::<true, 3>,
        )
        .names(path, &(), signature, limit),
        "cast_f64_to_f32" => Isas(
            CastCpuKernel::<false, 0>,
            CastCpuKernel::<false, 1>,
            CastCpuKernel::<false, 2>,
            CastCpuKernel::<false, 3>,
        )
        .names(path, &(), signature, limit),
        _ => Vec::new(),
    }
}

/// The schedules of the F32 kernel of the base operation of `family`.
#[allow(clippy::too_many_arguments)]
pub(super) fn f32_schedules(
    family: &str,
    path: &str,
    signature: &Signature,
    limit: u32,
) -> Vec<(String, u32)> {
    match family {
        "add_f64" => Isas(
            AddCpuScalarKernel,
            AddCpuSseKernel,
            AddCpuAvx2Kernel,
            AddCpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "sub_f64" => Isas(
            SubCpuScalarKernel,
            SubCpuSseKernel,
            SubCpuAvx2Kernel,
            SubCpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "mul_f64" => Isas(
            MulCpuScalarKernel,
            MulCpuSseKernel,
            MulCpuAvx2Kernel,
            MulCpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        "div_f64" => Isas(
            DivCpuScalarKernel,
            DivCpuSseKernel,
            DivCpuAvx2Kernel,
            DivCpuAvx512Kernel,
        )
        .names(path, &(), signature, limit),
        _ => Vec::new(),
    }
}
