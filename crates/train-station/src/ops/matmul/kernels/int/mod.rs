//! Integer `matmul` kernel. Same-dtype wrapping GEMM; Bool stays outside the domain.
//!
//! LibTorch 2.14 `mm` / `bmm` / `addmm` (`_AT_DISPATCH_ADDMM_TYPES`,
//! `AT_DISPATCH_ALL_TYPES_AND_COMPLEX_AND2`) accept `u8`, `i8`, `i16`, `i32` and `i64`.
//! `u16`, `u32`, `u64`, `i128` and `u128` are the owner-kept superset (S17.00h). Bool is
//! not in that dispatch. There is no integer gradient.

use crate::dtype::{
    BF16_DTYPE, C64_DTYPE, C128_DTYPE, Dtype, DtypeIdentity, F16_DTYPE, F32_DTYPE, F64_DTYPE,
    I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelDomain, KernelOutcome,
    KernelSignature,
};
use crate::layout::Layout;
use crate::operation::TensorSpec;
use crate::ops::shared::broadcast::shared_float_dtype;
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::ops::register_integer_portable;
use crate::runtime::CPU_DEVICE;
use crate::runtime::RuntimeBuilder;

use super::gemm::setup::gemm_geometry;
use crate::ops::matmul::axes::matmul_output_equals;
use crate::ops::matmul::{MATMUL, Matmul};
pub(in crate::ops::matmul) mod gemm;
pub(in crate::ops::matmul) mod schedule;

const _: () = assert!(!crate::ops::shared::int::vector::contraction_lane_vectorizes(1));
const _: () = assert!(!crate::ops::shared::int::vector::contraction_lane_vectorizes(16));

/// Real and complex floats plus the ten integers. Bool is absent.
pub(crate) const MATMUL_DTYPES: &[DtypeIdentity] = &[
    F32_DTYPE.identity(),
    F64_DTYPE.identity(),
    F16_DTYPE.identity(),
    BF16_DTYPE.identity(),
    C64_DTYPE.identity(),
    C128_DTYPE.identity(),
    I8_DTYPE.identity(),
    U8_DTYPE.identity(),
    I16_DTYPE.identity(),
    U16_DTYPE.identity(),
    I32_DTYPE.identity(),
    U32_DTYPE.identity(),
    I64_DTYPE.identity(),
    U64_DTYPE.identity(),
    I128_DTYPE.identity(),
    U128_DTYPE.identity(),
];

/// Portable blocked-scalar kernel for integer [`Matmul`].
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MatmulIntCpuKernel;

pub(in crate::ops::matmul) fn contraction_dtype(
    name: &'static str,
    operands: [&TensorSpec<&Layout>; 2],
) -> Result<&'static Dtype, TensorError> {
    let [left, right] = operands;
    if let Some(dtype) = integer_contraction_dtype(left.dtype) {
        if right.dtype != left.dtype {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                format!("{name} requires operands of one dtype"),
            ));
        }
        return Ok(dtype);
    }
    shared_float_dtype(name, [left, right])
}

/// Built-in integer dtype of an integer contraction, or `None` for Bool and non-integers.
#[inline]
pub(crate) fn integer_contraction_dtype(identity: DtypeIdentity) -> Option<&'static Dtype> {
    if identity.name == "bool" {
        return None;
    }
    IntLane::of(identity).map(IntLane::dtype)
}

pub(in crate::ops::matmul) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register_integer_portable(
        builder,
        MATMUL,
        ("matmul_int_cpu_portable", MatmulIntCpuKernel),
    )
}

pub(crate) fn run_pair(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if call.outputs()[0].spec().layout.numel() == 0 {
        return Ok(());
    }
    let mut gemm = gemm_geometry(call.inputs()[0], call.inputs()[1], &call.outputs()[0]);
    gemm.out = call.outputs()[0].as_mut_ptr();
    gemm.finish_nan = false;
    gemm::contract(call, gemm)
}

pub(crate) fn run_linear(call: &mut KernelCall<'_>) -> Result<(), TensorError> {
    if call.outputs()[0].spec().layout.numel() == 0 {
        return Ok(());
    }
    let mut gemm = crate::ops::matmul::project::linear_geometry(call);
    gemm.out = call.outputs()[0].as_mut_ptr();
    gemm::contract(call, gemm)
}

// SAFETY: integer CPU only; supports admits the signatures infer produces, including
// empty K and vector collapse; dest is fully initialized; empty outputs write nothing;
// empty K writes zeros and does not read the contraction operands.
unsafe impl Kernel for MatmulIntCpuKernel {
    type Attributes = Matmul;
    const DOMAIN: KernelDomain = KernelDomain::Integral;

    fn supports(&self, attributes: &Matmul, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let [left, right] = inputs else {
            return false;
        };
        let [output] = outputs else {
            return false;
        };
        let Some(dtype) = integer_contraction_dtype(left.dtype) else {
            return false;
        };
        right.dtype == left.dtype
            && output.dtype == dtype.identity()
            && left.device == CPU_DEVICE
            && right.device == CPU_DEVICE
            && output.device == CPU_DEVICE
            && left.layout.element_stride() == dtype.element_stride()
            && right.layout.element_stride() == dtype.element_stride()
            && output.layout.element_stride() == dtype.element_stride()
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && attributes.left_vector() == (left.rank() == 1)
            && attributes.right_vector() == (right.rank() == 1)
            && matmul_output_equals(left.shape(), right.shape(), output.shape())
    }

    fn configurations(
        &self,
        _attributes: &Matmul,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let right = query.signature().inputs[1];
        let columns = if right.rank() == 1 {
            1
        } else {
            right.shape()[right.rank() - 1]
        };
        self::schedule::configurations(query, columns)
    }

    fn run(
        &self,
        _attributes: &Matmul,
        mut call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_pair(&mut call)?;
        Ok(KernelOutcome::Ready)
    }
}
