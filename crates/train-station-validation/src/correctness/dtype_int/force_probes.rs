//! Probes of the registered kernels of the integer arithmetic, comparison and classification
//! families: whether a kernel accepts the call a case makes, and the schedules it lists.

mod candidates;

use train_station::dtype::DtypeIdentity;
use train_station::kernel::{ConfigurationQuery, Kernel, KernelSignature};
use train_station::kernels::{
    AcosIntCpuAvx2Kernel, AcosIntCpuPortableKernel, AcoshIntCpuAvx2Kernel,
    AcoshIntCpuPortableKernel, AddIntCpuAvx2Kernel, AddIntCpuPortableKernel, AsinIntCpuAvx2Kernel,
    AsinIntCpuPortableKernel, AsinhIntCpuAvx2Kernel, AsinhIntCpuPortableKernel,
    Atan2IntCpuPortableKernel, AtanIntCpuAvx2Kernel, AtanIntCpuPortableKernel,
    AtanhIntCpuAvx2Kernel, AtanhIntCpuPortableKernel, BitwiseAndIntCpuAvx2Kernel,
    BitwiseAndIntCpuPortableKernel, BitwiseNotIntCpuAvx2Kernel, BitwiseNotIntCpuPortableKernel,
    BitwiseOrIntCpuAvx2Kernel, BitwiseOrIntCpuPortableKernel, BitwiseXorIntCpuAvx2Kernel,
    BitwiseXorIntCpuPortableKernel, CosIntCpuAvx2Kernel, CosIntCpuPortableKernel,
    CoshIntCpuAvx2Kernel, CoshIntCpuPortableKernel, DivFloorCpuAvx2Kernel, DivFloorCpuAvx512Kernel,
    DivFloorCpuScalarKernel, DivFloorCpuSseKernel, DivFloorF64CpuAvx2Kernel,
    DivFloorF64CpuAvx512Kernel, DivFloorF64CpuScalarKernel, DivFloorF64CpuSseKernel,
    DivFloorIntCpuPortableKernel, DivIntCpuAvx2Kernel, DivIntCpuPortableKernel,
    DivTruncCpuAvx2Kernel, DivTruncCpuAvx512Kernel, DivTruncCpuScalarKernel, DivTruncCpuSseKernel,
    DivTruncF64CpuAvx2Kernel, DivTruncF64CpuAvx512Kernel, DivTruncF64CpuScalarKernel,
    DivTruncF64CpuSseKernel, DivTruncIntCpuPortableKernel, EqCpuAvx2Kernel, EqCpuAvx512Kernel,
    EqCpuScalarKernel, EqCpuSseKernel, EqF64CpuAvx2Kernel, EqF64CpuAvx512Kernel,
    EqF64CpuScalarKernel, EqF64CpuSseKernel, EqIntCpuAvx2Kernel, EqIntCpuPortableKernel,
    ErfIntCpuAvx2Kernel, ErfIntCpuPortableKernel, ErfcIntCpuAvx2Kernel, ErfcIntCpuPortableKernel,
    Exp2IntCpuAvx2Kernel, Exp2IntCpuPortableKernel, ExpIntCpuAvx2Kernel, ExpIntCpuPortableKernel,
    Expm1IntCpuAvx2Kernel, Expm1IntCpuPortableKernel, FmodCpuAvx2Kernel, FmodCpuAvx512Kernel,
    FmodCpuScalarKernel, FmodCpuSseKernel, FmodF64CpuAvx2Kernel, FmodF64CpuAvx512Kernel,
    FmodF64CpuScalarKernel, FmodF64CpuSseKernel, FmodIntCpuPortableKernel, GeCpuAvx2Kernel,
    GeCpuAvx512Kernel, GeCpuScalarKernel, GeCpuSseKernel, GeF64CpuAvx2Kernel, GeF64CpuAvx512Kernel,
    GeF64CpuScalarKernel, GeF64CpuSseKernel, GeIntCpuAvx2Kernel, GeIntCpuPortableKernel,
    GtCpuAvx2Kernel, GtCpuAvx512Kernel, GtCpuScalarKernel, GtCpuSseKernel, GtF64CpuAvx2Kernel,
    GtF64CpuAvx512Kernel, GtF64CpuScalarKernel, GtF64CpuSseKernel, GtIntCpuAvx2Kernel,
    GtIntCpuPortableKernel, IsFiniteCpuAvx2Kernel, IsFiniteCpuAvx512Kernel,
    IsFiniteCpuScalarKernel, IsFiniteCpuSseKernel, IsInfCpuAvx2Kernel, IsInfCpuAvx512Kernel,
    IsInfCpuScalarKernel, IsInfCpuSseKernel, IsNanCpuAvx2Kernel, IsNanCpuAvx512Kernel,
    IsNanCpuScalarKernel, IsNanCpuSseKernel, LeCpuAvx2Kernel, LeCpuAvx512Kernel, LeCpuScalarKernel,
    LeCpuSseKernel, LeF64CpuAvx2Kernel, LeF64CpuAvx512Kernel, LeF64CpuScalarKernel,
    LeF64CpuSseKernel, LeIntCpuAvx2Kernel, LeIntCpuPortableKernel, Log1pIntCpuAvx2Kernel,
    Log1pIntCpuPortableKernel, Log2IntCpuAvx2Kernel, Log2IntCpuPortableKernel,
    Log10IntCpuAvx2Kernel, Log10IntCpuPortableKernel, LogAddExpIntCpuPortableKernel,
    LogIntCpuAvx2Kernel, LogIntCpuPortableKernel, LtCpuAvx2Kernel, LtCpuAvx512Kernel,
    LtCpuScalarKernel, LtCpuSseKernel, LtF64CpuAvx2Kernel, LtF64CpuAvx512Kernel,
    LtF64CpuScalarKernel, LtF64CpuSseKernel, LtIntCpuAvx2Kernel, LtIntCpuPortableKernel,
    MulIntCpuAvx2Kernel, MulIntCpuPortableKernel, NeCpuAvx2Kernel, NeCpuAvx512Kernel,
    NeCpuScalarKernel, NeCpuSseKernel, NeF64CpuAvx2Kernel, NeF64CpuAvx512Kernel,
    NeF64CpuScalarKernel, NeF64CpuSseKernel, NeIntCpuAvx2Kernel, NeIntCpuPortableKernel,
    ReciprocalIntCpuAvx2Kernel, ReciprocalIntCpuPortableKernel, RemainderCpuAvx2Kernel,
    RemainderCpuAvx512Kernel, RemainderCpuScalarKernel, RemainderCpuSseKernel,
    RemainderF64CpuAvx2Kernel, RemainderF64CpuAvx512Kernel, RemainderF64CpuScalarKernel,
    RemainderF64CpuSseKernel, RemainderIntCpuPortableKernel, RsqrtIntCpuAvx2Kernel,
    RsqrtIntCpuPortableKernel, ShiftLeftIntCpuAvx2Kernel, ShiftLeftIntCpuPortableKernel,
    ShiftRightIntCpuAvx2Kernel, ShiftRightIntCpuPortableKernel, SigmoidIntCpuAvx2Kernel,
    SigmoidIntCpuPortableKernel, SinIntCpuAvx2Kernel, SinIntCpuPortableKernel,
    SinhIntCpuAvx2Kernel, SinhIntCpuPortableKernel, SqrtIntCpuAvx2Kernel, SqrtIntCpuPortableKernel,
    SubIntCpuAvx2Kernel, SubIntCpuPortableKernel, TanIntCpuAvx2Kernel, TanIntCpuPortableKernel,
    TanhIntCpuAvx2Kernel, TanhIntCpuPortableKernel,
};
use train_station::operation::{Numerics, TensorSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::tensor::Layout;

use crate::correctness::oracle::{keeps_non_opaque_schedules, listed_schedules};

/// Layouts one kernel call sees: the operands promoted to one packed dtype and the output.
pub(super) struct Call {
    pub(super) inputs: Vec<(Layout, DtypeIdentity)>,
    pub(super) output: (Layout, DtypeIdentity),
}

/// Whether the kernel accepts the call, and the schedules it lists for up to `limit` workers.
pub(super) type Probe = fn(&Call, u32) -> (bool, Vec<(String, u32)>);

fn probe<K: Kernel<Attributes = ()> + Default>(
    call: &Call,
    limit: u32,
) -> (bool, Vec<(String, u32)>) {
    probe_with::<K>(&(), call, limit)
}

/// A legal integral exponent. `pow_scalar`'s kernel refuses a negative or fractional one.
fn probe_pow_scalar(call: &Call, limit: u32) -> (bool, Vec<(String, u32)>) {
    let exponent = if call.inputs[0].1.name == "bool" {
        train_station::tensor::ScalarRhs::Bool(true)
    } else {
        train_station::tensor::ScalarRhs::Int(3)
    };
    probe_with::<train_station::kernels::PowScalarIntCpuPortableKernel>(&exponent, call, limit)
}

fn probe_with<K: Kernel + Default>(
    attributes: &K::Attributes,
    call: &Call,
    limit: u32,
) -> (bool, Vec<(String, u32)>) {
    let specs: Vec<TensorSpec<&Layout>> = call
        .inputs
        .iter()
        .map(|(layout, dtype)| TensorSpec {
            dtype: *dtype,
            layout,
            device: CPU_DEVICE,
        })
        .collect();
    let outputs = [TensorSpec {
        dtype: call.output.1,
        layout: &call.output.0,
        device: CPU_DEVICE,
    }];
    let signature = KernelSignature {
        inputs: &specs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };

    let kernel = K::default();
    if !kernel.supports(attributes, signature) {
        return (false, Vec::new());
    }

    let query = ConfigurationQuery::new(signature, None, limit);
    let schedules = listed_schedules(&kernel, attributes, query, keeps_non_opaque_schedules);
    (true, schedules)
}

/// One probe row: the registered path name and the probe of its kernel.
fn row<K: Kernel<Attributes = ()> + Default>(name: &'static str) -> (&'static str, Probe) {
    (name, probe::<K> as Probe)
}

/// The probes of a family's kernels by registered path name, in the order the family registers
/// them.
pub(super) fn probes(family: &str) -> Vec<(&'static str, Probe)> {
    candidates::probes(family)
        .or_else(|| arithmetic_probes(family))
        .or_else(|| comparison_probes(family))
        .or_else(|| division_probes(family))
        .or_else(|| bitwise_probes(family))
        .or_else(|| unary_probes(family))
        .or_else(|| promoted_probes(family))
        .unwrap_or_default()
}

/// Integer add, subtract, multiply, divide and shift: the portable kernel and its AVX2 lane.
fn arithmetic_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "add_int" => vec![
            row::<AddIntCpuPortableKernel>("add_int_cpu_portable"),
            row::<AddIntCpuAvx2Kernel>("add_int_cpu_avx2"),
        ],
        "sub_int" => vec![
            row::<SubIntCpuPortableKernel>("sub_int_cpu_portable"),
            row::<SubIntCpuAvx2Kernel>("sub_int_cpu_avx2"),
        ],
        "mul_int" => vec![
            row::<MulIntCpuPortableKernel>("mul_int_cpu_portable"),
            row::<MulIntCpuAvx2Kernel>("mul_int_cpu_avx2"),
        ],
        "pow_int" => vec![row::<train_station::kernels::PowIntCpuPortableKernel>(
            "pow_int_cpu_portable",
        )],
        "pow_scalar_int" => vec![("pow_scalar_int_cpu_portable", probe_pow_scalar as Probe)],
        "reciprocal_int" => vec![
            row::<ReciprocalIntCpuPortableKernel>("reciprocal_int_cpu_portable"),
            row::<ReciprocalIntCpuAvx2Kernel>("reciprocal_int_cpu_avx2"),
        ],
        "div_int" => vec![
            row::<DivIntCpuPortableKernel>("div_int_cpu_portable"),
            row::<DivIntCpuAvx2Kernel>("div_int_cpu_avx2"),
        ],
        "shift_left_int" => vec![
            row::<ShiftLeftIntCpuPortableKernel>("shift_left_int_cpu_portable"),
            row::<ShiftLeftIntCpuAvx2Kernel>("shift_left_int_cpu_avx2"),
        ],
        "shift_right_int" => vec![
            row::<ShiftRightIntCpuPortableKernel>("shift_right_int_cpu_portable"),
            row::<ShiftRightIntCpuAvx2Kernel>("shift_right_int_cpu_avx2"),
        ],
        _ => return None,
    })
}

/// The integer kernels of a comparison, then its F32 and F64 lanes: a mixed pair with a float
/// runs the lane of the float dtype both operands are converted to.
fn comparison_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "eq_int" => vec![
            row::<EqIntCpuPortableKernel>("eq_int_cpu_portable"),
            row::<EqIntCpuAvx2Kernel>("eq_int_cpu_avx2"),
            row::<EqCpuScalarKernel>("eq_cpu_scalar"),
            row::<EqCpuSseKernel>("eq_cpu_sse"),
            row::<EqCpuAvx2Kernel>("eq_cpu_avx2"),
            row::<EqCpuAvx512Kernel>("eq_cpu_avx512"),
            row::<EqF64CpuScalarKernel>("eq_f64_cpu_scalar"),
            row::<EqF64CpuSseKernel>("eq_f64_cpu_sse"),
            row::<EqF64CpuAvx2Kernel>("eq_f64_cpu_avx2"),
            row::<EqF64CpuAvx512Kernel>("eq_f64_cpu_avx512"),
        ],
        "ne_int" => vec![
            row::<NeIntCpuPortableKernel>("ne_int_cpu_portable"),
            row::<NeIntCpuAvx2Kernel>("ne_int_cpu_avx2"),
            row::<NeCpuScalarKernel>("ne_cpu_scalar"),
            row::<NeCpuSseKernel>("ne_cpu_sse"),
            row::<NeCpuAvx2Kernel>("ne_cpu_avx2"),
            row::<NeCpuAvx512Kernel>("ne_cpu_avx512"),
            row::<NeF64CpuScalarKernel>("ne_f64_cpu_scalar"),
            row::<NeF64CpuSseKernel>("ne_f64_cpu_sse"),
            row::<NeF64CpuAvx2Kernel>("ne_f64_cpu_avx2"),
            row::<NeF64CpuAvx512Kernel>("ne_f64_cpu_avx512"),
        ],
        "lt_int" => vec![
            row::<LtIntCpuPortableKernel>("lt_int_cpu_portable"),
            row::<LtIntCpuAvx2Kernel>("lt_int_cpu_avx2"),
            row::<LtCpuScalarKernel>("lt_cpu_scalar"),
            row::<LtCpuSseKernel>("lt_cpu_sse"),
            row::<LtCpuAvx2Kernel>("lt_cpu_avx2"),
            row::<LtCpuAvx512Kernel>("lt_cpu_avx512"),
            row::<LtF64CpuScalarKernel>("lt_f64_cpu_scalar"),
            row::<LtF64CpuSseKernel>("lt_f64_cpu_sse"),
            row::<LtF64CpuAvx2Kernel>("lt_f64_cpu_avx2"),
            row::<LtF64CpuAvx512Kernel>("lt_f64_cpu_avx512"),
        ],
        "le_int" => vec![
            row::<LeIntCpuPortableKernel>("le_int_cpu_portable"),
            row::<LeIntCpuAvx2Kernel>("le_int_cpu_avx2"),
            row::<LeCpuScalarKernel>("le_cpu_scalar"),
            row::<LeCpuSseKernel>("le_cpu_sse"),
            row::<LeCpuAvx2Kernel>("le_cpu_avx2"),
            row::<LeCpuAvx512Kernel>("le_cpu_avx512"),
            row::<LeF64CpuScalarKernel>("le_f64_cpu_scalar"),
            row::<LeF64CpuSseKernel>("le_f64_cpu_sse"),
            row::<LeF64CpuAvx2Kernel>("le_f64_cpu_avx2"),
            row::<LeF64CpuAvx512Kernel>("le_f64_cpu_avx512"),
        ],
        "gt_int" => vec![
            row::<GtIntCpuPortableKernel>("gt_int_cpu_portable"),
            row::<GtIntCpuAvx2Kernel>("gt_int_cpu_avx2"),
            row::<GtCpuScalarKernel>("gt_cpu_scalar"),
            row::<GtCpuSseKernel>("gt_cpu_sse"),
            row::<GtCpuAvx2Kernel>("gt_cpu_avx2"),
            row::<GtCpuAvx512Kernel>("gt_cpu_avx512"),
            row::<GtF64CpuScalarKernel>("gt_f64_cpu_scalar"),
            row::<GtF64CpuSseKernel>("gt_f64_cpu_sse"),
            row::<GtF64CpuAvx2Kernel>("gt_f64_cpu_avx2"),
            row::<GtF64CpuAvx512Kernel>("gt_f64_cpu_avx512"),
        ],
        "ge_int" => vec![
            row::<GeIntCpuPortableKernel>("ge_int_cpu_portable"),
            row::<GeIntCpuAvx2Kernel>("ge_int_cpu_avx2"),
            row::<GeCpuScalarKernel>("ge_cpu_scalar"),
            row::<GeCpuSseKernel>("ge_cpu_sse"),
            row::<GeCpuAvx2Kernel>("ge_cpu_avx2"),
            row::<GeCpuAvx512Kernel>("ge_cpu_avx512"),
            row::<GeF64CpuScalarKernel>("ge_f64_cpu_scalar"),
            row::<GeF64CpuSseKernel>("ge_f64_cpu_sse"),
            row::<GeF64CpuAvx2Kernel>("ge_f64_cpu_avx2"),
            row::<GeF64CpuAvx512Kernel>("ge_f64_cpu_avx512"),
        ],
        "causal_mask_int" => vec![
            row::<LeIntCpuPortableKernel>("le_int_cpu_portable"),
            row::<LeIntCpuAvx2Kernel>("le_int_cpu_avx2"),
        ],
        _ => return None,
    })
}

/// The integer kernel of a quotient or remainder, then the F32 and F64 lanes a pair with a float
/// runs on.
fn division_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "div_trunc_int" => vec![
            row::<DivTruncIntCpuPortableKernel>("div_trunc_int_cpu_portable"),
            row::<DivTruncCpuScalarKernel>("div_trunc_cpu_scalar"),
            row::<DivTruncCpuSseKernel>("div_trunc_cpu_sse"),
            row::<DivTruncCpuAvx2Kernel>("div_trunc_cpu_avx2"),
            row::<DivTruncCpuAvx512Kernel>("div_trunc_cpu_avx512"),
            row::<DivTruncF64CpuScalarKernel>("div_trunc_f64_cpu_scalar"),
            row::<DivTruncF64CpuSseKernel>("div_trunc_f64_cpu_sse"),
            row::<DivTruncF64CpuAvx2Kernel>("div_trunc_f64_cpu_avx2"),
            row::<DivTruncF64CpuAvx512Kernel>("div_trunc_f64_cpu_avx512"),
        ],
        "div_floor_int" => vec![
            row::<DivFloorIntCpuPortableKernel>("div_floor_int_cpu_portable"),
            row::<DivFloorCpuScalarKernel>("div_floor_cpu_scalar"),
            row::<DivFloorCpuSseKernel>("div_floor_cpu_sse"),
            row::<DivFloorCpuAvx2Kernel>("div_floor_cpu_avx2"),
            row::<DivFloorCpuAvx512Kernel>("div_floor_cpu_avx512"),
            row::<DivFloorF64CpuScalarKernel>("div_floor_f64_cpu_scalar"),
            row::<DivFloorF64CpuSseKernel>("div_floor_f64_cpu_sse"),
            row::<DivFloorF64CpuAvx2Kernel>("div_floor_f64_cpu_avx2"),
            row::<DivFloorF64CpuAvx512Kernel>("div_floor_f64_cpu_avx512"),
        ],
        "fmod_int" => vec![
            row::<FmodIntCpuPortableKernel>("fmod_int_cpu_portable"),
            row::<FmodCpuScalarKernel>("fmod_cpu_scalar"),
            row::<FmodCpuSseKernel>("fmod_cpu_sse"),
            row::<FmodCpuAvx2Kernel>("fmod_cpu_avx2"),
            row::<FmodCpuAvx512Kernel>("fmod_cpu_avx512"),
            row::<FmodF64CpuScalarKernel>("fmod_f64_cpu_scalar"),
            row::<FmodF64CpuSseKernel>("fmod_f64_cpu_sse"),
            row::<FmodF64CpuAvx2Kernel>("fmod_f64_cpu_avx2"),
            row::<FmodF64CpuAvx512Kernel>("fmod_f64_cpu_avx512"),
        ],
        "remainder_int" => vec![
            row::<RemainderIntCpuPortableKernel>("remainder_int_cpu_portable"),
            row::<RemainderCpuScalarKernel>("remainder_cpu_scalar"),
            row::<RemainderCpuSseKernel>("remainder_cpu_sse"),
            row::<RemainderCpuAvx2Kernel>("remainder_cpu_avx2"),
            row::<RemainderCpuAvx512Kernel>("remainder_cpu_avx512"),
            row::<RemainderF64CpuScalarKernel>("remainder_f64_cpu_scalar"),
            row::<RemainderF64CpuSseKernel>("remainder_f64_cpu_sse"),
            row::<RemainderF64CpuAvx2Kernel>("remainder_f64_cpu_avx2"),
            row::<RemainderF64CpuAvx512Kernel>("remainder_f64_cpu_avx512"),
        ],
        _ => return None,
    })
}

/// Integer bitwise kernels: the portable kernel and its AVX2 lane.
fn bitwise_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "bitwise_and_int" => vec![
            row::<BitwiseAndIntCpuPortableKernel>("bitwise_and_int_cpu_portable"),
            row::<BitwiseAndIntCpuAvx2Kernel>("bitwise_and_int_cpu_avx2"),
        ],
        "bitwise_or_int" => vec![
            row::<BitwiseOrIntCpuPortableKernel>("bitwise_or_int_cpu_portable"),
            row::<BitwiseOrIntCpuAvx2Kernel>("bitwise_or_int_cpu_avx2"),
        ],
        "bitwise_xor_int" => vec![
            row::<BitwiseXorIntCpuPortableKernel>("bitwise_xor_int_cpu_portable"),
            row::<BitwiseXorIntCpuAvx2Kernel>("bitwise_xor_int_cpu_avx2"),
        ],
        "bitwise_not_int" => vec![
            row::<BitwiseNotIntCpuPortableKernel>("bitwise_not_int_cpu_portable"),
            row::<BitwiseNotIntCpuAvx2Kernel>("bitwise_not_int_cpu_avx2"),
        ],
        _ => return None,
    })
}

/// Classification lanes of `isnan`, `isinf` and `isfinite`.
fn unary_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "isnan_int" => vec![
            row::<IsNanCpuScalarKernel>("isnan_cpu_scalar"),
            row::<IsNanCpuSseKernel>("isnan_cpu_sse"),
            row::<IsNanCpuAvx2Kernel>("isnan_cpu_avx2"),
            row::<IsNanCpuAvx512Kernel>("isnan_cpu_avx512"),
        ],
        "isinf_int" => vec![
            row::<IsInfCpuScalarKernel>("isinf_cpu_scalar"),
            row::<IsInfCpuSseKernel>("isinf_cpu_sse"),
            row::<IsInfCpuAvx2Kernel>("isinf_cpu_avx2"),
            row::<IsInfCpuAvx512Kernel>("isinf_cpu_avx512"),
        ],
        "isfinite_int" => vec![
            row::<IsFiniteCpuScalarKernel>("isfinite_cpu_scalar"),
            row::<IsFiniteCpuSseKernel>("isfinite_cpu_sse"),
            row::<IsFiniteCpuAvx2Kernel>("isfinite_cpu_avx2"),
            row::<IsFiniteCpuAvx512Kernel>("isfinite_cpu_avx512"),
        ],
        _ => return None,
    })
}

/// The conversion-load kernels reuse the F32 scalar math body.
fn promoted_probes(family: &str) -> Option<Vec<(&'static str, Probe)>> {
    Some(match family {
        "atan2_int" => vec![row::<Atan2IntCpuPortableKernel>("atan2_int_cpu_portable")],
        "logaddexp_int" => vec![row::<LogAddExpIntCpuPortableKernel>(
            "logaddexp_int_cpu_portable",
        )],
        "sin_int" => vec![
            row::<SinIntCpuPortableKernel>("sin_int_cpu_portable"),
            row::<SinIntCpuAvx2Kernel>("sin_int_cpu_avx2"),
        ],
        "cos_int" => vec![
            row::<CosIntCpuPortableKernel>("cos_int_cpu_portable"),
            row::<CosIntCpuAvx2Kernel>("cos_int_cpu_avx2"),
        ],
        "tan_int" => vec![
            row::<TanIntCpuPortableKernel>("tan_int_cpu_portable"),
            row::<TanIntCpuAvx2Kernel>("tan_int_cpu_avx2"),
        ],
        "asin_int" => vec![
            row::<AsinIntCpuPortableKernel>("asin_int_cpu_portable"),
            row::<AsinIntCpuAvx2Kernel>("asin_int_cpu_avx2"),
        ],
        "acos_int" => vec![
            row::<AcosIntCpuPortableKernel>("acos_int_cpu_portable"),
            row::<AcosIntCpuAvx2Kernel>("acos_int_cpu_avx2"),
        ],
        "atan_int" => vec![
            row::<AtanIntCpuPortableKernel>("atan_int_cpu_portable"),
            row::<AtanIntCpuAvx2Kernel>("atan_int_cpu_avx2"),
        ],
        "sinh_int" => vec![
            row::<SinhIntCpuPortableKernel>("sinh_int_cpu_portable"),
            row::<SinhIntCpuAvx2Kernel>("sinh_int_cpu_avx2"),
        ],
        "cosh_int" => vec![
            row::<CoshIntCpuPortableKernel>("cosh_int_cpu_portable"),
            row::<CoshIntCpuAvx2Kernel>("cosh_int_cpu_avx2"),
        ],
        "tanh_int" => vec![
            row::<TanhIntCpuPortableKernel>("tanh_int_cpu_portable"),
            row::<TanhIntCpuAvx2Kernel>("tanh_int_cpu_avx2"),
        ],
        "asinh_int" => vec![
            row::<AsinhIntCpuPortableKernel>("asinh_int_cpu_portable"),
            row::<AsinhIntCpuAvx2Kernel>("asinh_int_cpu_avx2"),
        ],
        "acosh_int" => vec![
            row::<AcoshIntCpuPortableKernel>("acosh_int_cpu_portable"),
            row::<AcoshIntCpuAvx2Kernel>("acosh_int_cpu_avx2"),
        ],
        "atanh_int" => vec![
            row::<AtanhIntCpuPortableKernel>("atanh_int_cpu_portable"),
            row::<AtanhIntCpuAvx2Kernel>("atanh_int_cpu_avx2"),
        ],
        "erf_int" => vec![
            row::<ErfIntCpuPortableKernel>("erf_int_cpu_portable"),
            row::<ErfIntCpuAvx2Kernel>("erf_int_cpu_avx2"),
        ],
        "erfc_int" => vec![
            row::<ErfcIntCpuPortableKernel>("erfc_int_cpu_portable"),
            row::<ErfcIntCpuAvx2Kernel>("erfc_int_cpu_avx2"),
        ],
        "sigmoid_int" => vec![
            row::<SigmoidIntCpuPortableKernel>("sigmoid_int_cpu_portable"),
            row::<SigmoidIntCpuAvx2Kernel>("sigmoid_int_cpu_avx2"),
        ],
        "sqrt_int" => vec![
            row::<SqrtIntCpuPortableKernel>("sqrt_int_cpu_portable"),
            row::<SqrtIntCpuAvx2Kernel>("sqrt_int_cpu_avx2"),
        ],
        "rsqrt_int" => vec![
            row::<RsqrtIntCpuPortableKernel>("rsqrt_int_cpu_portable"),
            row::<RsqrtIntCpuAvx2Kernel>("rsqrt_int_cpu_avx2"),
        ],
        "exp_int" => vec![
            row::<ExpIntCpuPortableKernel>("exp_int_cpu_portable"),
            row::<ExpIntCpuAvx2Kernel>("exp_int_cpu_avx2"),
        ],
        "exp2_int" => vec![
            row::<Exp2IntCpuPortableKernel>("exp2_int_cpu_portable"),
            row::<Exp2IntCpuAvx2Kernel>("exp2_int_cpu_avx2"),
        ],
        "expm1_int" => vec![
            row::<Expm1IntCpuPortableKernel>("expm1_int_cpu_portable"),
            row::<Expm1IntCpuAvx2Kernel>("expm1_int_cpu_avx2"),
        ],
        "log_int" => vec![
            row::<LogIntCpuPortableKernel>("log_int_cpu_portable"),
            row::<LogIntCpuAvx2Kernel>("log_int_cpu_avx2"),
        ],
        "log2_int" => vec![
            row::<Log2IntCpuPortableKernel>("log2_int_cpu_portable"),
            row::<Log2IntCpuAvx2Kernel>("log2_int_cpu_avx2"),
        ],
        "log10_int" => vec![
            row::<Log10IntCpuPortableKernel>("log10_int_cpu_portable"),
            row::<Log10IntCpuAvx2Kernel>("log10_int_cpu_avx2"),
        ],
        "log1p_int" => vec![
            row::<Log1pIntCpuPortableKernel>("log1p_int_cpu_portable"),
            row::<Log1pIntCpuAvx2Kernel>("log1p_int_cpu_avx2"),
        ],
        _ => return None,
    })
}
