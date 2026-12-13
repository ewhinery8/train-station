//! Integer and complex prefix scans.
//!
//! ATen’s `cumsum`/`cumprod` meta promotes Bool and every integer of at most 64 bits to
//! `kLong`, then the CPU kernel adds or multiplies in that width and wraps. 128-bit integers
//! keep their width. Complex values keep theirs; the CPU accumulator is `complex<double>`.

use crate::dtype::{Dtype, DtypeIdentity, I64_DTYPE, I128_DTYPE, U128_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    Kernel, KernelCall, KernelDomain, KernelIdentity, KernelOutcome, KernelSignature, KernelSpec,
    partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, OperationIdentity, TensorSpec};
use crate::ops::shared::axis_rows::{along, reduced_axis, row_origin};
use crate::ops::shared::complex::{self, scan_carry, scan_combine, scan_identity, scan_store};
use crate::ops::shared::int::dispatch::IntLane;
use crate::ops::shared::int::vector::scan_lane_vectorizes;
use crate::ops::shared::scan::ScanKind;
use crate::ops::shared::unary::owner::UnaryMessages;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

/// Real floats, Bool, the ten integers, and both complex widths.
pub(crate) const DTYPES: &[DtypeIdentity] = &[
    crate::F32_DTYPE.identity(),
    crate::F64_DTYPE.identity(),
    crate::F16_DTYPE.identity(),
    crate::BF16_DTYPE.identity(),
    crate::C64_DTYPE.identity(),
    crate::C128_DTYPE.identity(),
    crate::BOOL_DTYPE.identity(),
    crate::I8_DTYPE.identity(),
    crate::U8_DTYPE.identity(),
    crate::I16_DTYPE.identity(),
    crate::U16_DTYPE.identity(),
    crate::I32_DTYPE.identity(),
    crate::U32_DTYPE.identity(),
    crate::I64_DTYPE.identity(),
    crate::U64_DTYPE.identity(),
    crate::I128_DTYPE.identity(),
    crate::U128_DTYPE.identity(),
];

/// Published dtype. Floats and complex values stay; Bool and integers through 64 bits become I64.
#[inline]
pub(crate) fn output_dtype(input: DtypeIdentity) -> Option<&'static Dtype> {
    if let Some(dtype) = crate::ops::shared::broadcast::real_float_dtype(input) {
        return Some(dtype);
    }
    if let Some(dtype) = complex::dtype(input) {
        return Some(dtype);
    }
    let lane = IntLane::of(input)?;
    Some(match lane {
        IntLane::I128 => &I128_DTYPE,
        IntLane::U128 => &U128_DTYPE,
        _ => &I64_DTYPE,
    })
}

pub(crate) fn infer(
    messages: UnaryMessages,
    dim: i64,
    inputs: &[TensorSpec<&Layout>],
) -> Result<InferredOutputs, TensorError> {
    let [input] = inputs else {
        return Err(TensorError::new(ErrorKind::Shape, messages.shape));
    };
    let dtype = output_dtype(input.dtype)
        .ok_or_else(|| TensorError::new(ErrorKind::Dtype, messages.dtype))?;
    if input.device != CPU_DEVICE {
        return Err(TensorError::new(ErrorKind::Device, messages.device));
    }

    reduced_axis(input.shape(), dim as isize)?;
    let layout = Layout::from_shape(input.shape(), dtype.element_stride())?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        layout,
        CPU_DEVICE,
    )))
}

pub(crate) fn install<const PRODUCT: bool>(
    builder: &mut RuntimeBuilder,
    operation: OperationIdentity,
    (integer, complex_name): (&'static str, &'static str),
) -> Result<(), TensorError> {
    crate::ops::shared::drivers::register::register_cpu_kernel(
        builder,
        operation,
        (integer, "1.0.0"),
        (
            None,
            crate::ops::shared::drivers::register::PrioritySlot::Integral,
        ),
        IntegerKernel::<PRODUCT>,
    )?;
    builder.register_kernel(
        KernelSpec {
            operation,
            identity: KernelIdentity {
                name: complex_name,
                version: "1.0.0",
            },
            priority: 900,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ComplexKernel::<PRODUCT>,
    )
}

/// Portable integer prefix scan. The carry is not vectorized.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct IntegerKernel<const PRODUCT: bool>;

// SAFETY: supports admits only an integer or Bool input and its promoted packed output.
// Each rank writes disjoint rows and joins before the call returns.
unsafe impl<const PRODUCT: bool> Kernel for IntegerKernel<PRODUCT> {
    type Attributes = i64;
    const DOMAIN: KernelDomain = KernelDomain::Integral;

    fn supports(&self, dim: &i64, signature: KernelSignature<'_>) -> bool {
        let Some(lane) = signed_lane(signature) else {
            return false;
        };
        let dtype = output_dtype(signature.inputs[0].dtype).expect("lane has a result");
        packed_output(signature, dtype)
            && signature.inputs[0].layout.element_stride() == lane.bytes()
            && reduced_axis(signature.inputs[0].shape(), *dim as isize).is_ok()
            && !scan_lane_vectorizes(lane.bytes())
    }

    fn run(&self, dim: &i64, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run(
            *dim,
            if PRODUCT {
                ScanKind::Prod
            } else {
                ScanKind::Sum
            },
            &mut call,
        )
    }
}

/// Portable complex prefix scan. C64 carries stay in C128 until each store.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub(crate) struct ComplexKernel<const PRODUCT: bool>;

// SAFETY: supports admits only a complex input and a same-dtype packed output.
// Each rank writes disjoint rows and joins before the call returns.
unsafe impl<const PRODUCT: bool> Kernel for ComplexKernel<PRODUCT> {
    type Attributes = i64;
    const DOMAIN: KernelDomain = KernelDomain::Complex;

    fn supports(&self, dim: &i64, signature: KernelSignature<'_>) -> bool {
        let Some([input, output]) = pair(signature) else {
            return false;
        };
        let Some(dtype) = complex::dtype(input.dtype) else {
            return false;
        };
        input.dtype == output.dtype
            && packed_output(signature, dtype)
            && input.layout.element_stride() == dtype.element_stride()
            && reduced_axis(input.shape(), *dim as isize).is_ok()
    }

    fn run(&self, dim: &i64, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        run(
            *dim,
            if PRODUCT {
                ScanKind::Prod
            } else {
                ScanKind::Sum
            },
            &mut call,
        )
    }
}

pub(crate) fn run(
    dim: i64,
    kind: ScanKind,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let dtype = input.spec().dtype;
    if complex::dtype(dtype).is_some() {
        if dtype == crate::C64_DTYPE.identity() {
            return walk(dim, call, |row| complex_row::<crate::C64>(row, kind));
        }
        return walk(dim, call, |row| complex_row::<crate::C128>(row, kind));
    }
    let lane = IntLane::of(dtype).ok_or_else(|| {
        TensorError::new(ErrorKind::Dtype, "scan dtype is not integer or complex")
    })?;
    match lane {
        IntLane::I128 => walk(dim, call, |row| integer_row::<i128>(row, kind, lane)),
        IntLane::U128 => walk(dim, call, |row| integer_row::<u128>(row, kind, lane)),
        _ => walk(dim, call, |row| integer_row::<i64>(row, kind, lane)),
    }
}

fn signed_lane(signature: KernelSignature<'_>) -> Option<IntLane> {
    let [input, _] = pair(signature)?;
    IntLane::of(input.dtype)
}

fn pair(signature: KernelSignature<'_>) -> Option<[TensorSpec<&Layout>; 2]> {
    let [input] = signature.inputs else {
        return None;
    };
    let [output] = signature.outputs else {
        return None;
    };
    Some([*input, *output])
}

fn packed_output(signature: KernelSignature<'_>, dtype: &Dtype) -> bool {
    let [input, output] = pair(signature).expect("pair");
    input.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && input.shape() == output.shape()
        && output.dtype == dtype.identity()
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && output.layout.element_stride() == dtype.element_stride()
}

#[derive(Clone, Copy)]
struct Pointers {
    source: *const u8,
    destination: *mut u8,
}

// SAFETY: the ranked launch joins before either lease is released.
unsafe impl Send for Pointers {}
// SAFETY: ranks read the input and write disjoint output rows.
unsafe impl Sync for Pointers {}

struct View<'a> {
    source: *const u8,
    destination: *mut u8,
    source_layout: &'a Layout,
    destination_layout: &'a Layout,
    axis: usize,
    extent: usize,
    row: usize,
}

fn walk(
    dim: i64,
    call: &mut KernelCall<'_>,
    body: impl Fn(View<'_>) + Sync,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let source_layout = input.spec().layout;
    let axis = reduced_axis(source_layout.shape(), dim as isize)?;

    if source_layout.numel() == 0 || axis.rows == 0 || axis.extent == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let destination_layout = call.outputs()[0].spec().layout;
    let pointers = Pointers {
        source: input.as_ptr(),
        destination: call.outputs()[0].as_mut_ptr(),
    };

    let workers = call
        .configuration()
        .map(|configuration| configuration.workers().max(1) as usize)
        .unwrap_or(1)
        .min(axis.rows);

    call.run_ranked(workers, move |rank| {
        let pointers = &pointers;
        if rank >= workers {
            return;
        }
        let (start, end) = partition_contiguous(axis.rows, rank, workers);
        for row in start..end {
            body(View {
                source: pointers.source,
                destination: pointers.destination,
                source_layout,
                destination_layout,
                axis: axis.axis,
                extent: axis.extent,
                row,
            });
        }
    })?;

    Ok(KernelOutcome::Ready)
}

trait Wrap: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    /// # Safety
    /// `offset` addresses an initialized element of this width inside `source`.
    unsafe fn load(source: *const u8, offset: usize, lane: IntLane) -> Self;
    /// # Safety
    /// `offset` addresses an exclusive output element of this width.
    unsafe fn store(destination: *mut u8, offset: usize, value: Self);
}

impl Wrap for i64 {
    fn zero() -> Self {
        0
    }
    fn one() -> Self {
        1
    }
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    unsafe fn load(source: *const u8, offset: usize, lane: IntLane) -> Self {
        // SAFETY: the caller addresses one initialized element of this lane.
        unsafe {
            let pointer = source.add(offset);
            match lane {
                IntLane::U8 => i64::from(pointer.cast::<u8>().read_unaligned()),
                IntLane::I8 => i64::from(pointer.cast::<i8>().read_unaligned()),
                IntLane::U16 => i64::from(pointer.cast::<u16>().read_unaligned()),
                IntLane::I16 => i64::from(pointer.cast::<i16>().read_unaligned()),
                IntLane::U32 => i64::from(pointer.cast::<u32>().read_unaligned()),
                IntLane::I32 => i64::from(pointer.cast::<i32>().read_unaligned()),
                IntLane::U64 => pointer.cast::<u64>().read_unaligned() as i64,
                IntLane::I64 => pointer.cast::<i64>().read_unaligned(),
                IntLane::I128 | IntLane::U128 => unreachable!("128-bit scans use their own carry"),
            }
        }
    }
    unsafe fn store(destination: *mut u8, offset: usize, value: Self) {
        // SAFETY: the caller addresses one exclusive output element.
        unsafe {
            destination.add(offset).cast::<i64>().write_unaligned(value);
        }
    }
}

impl Wrap for i128 {
    fn zero() -> Self {
        0
    }
    fn one() -> Self {
        1
    }
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    unsafe fn load(source: *const u8, offset: usize, _: IntLane) -> Self {
        // SAFETY: the caller addresses one initialized i128 element.
        unsafe { source.add(offset).cast::<i128>().read_unaligned() }
    }
    unsafe fn store(destination: *mut u8, offset: usize, value: Self) {
        // SAFETY: the caller addresses one exclusive i128 output element.
        unsafe {
            destination
                .add(offset)
                .cast::<i128>()
                .write_unaligned(value);
        }
    }
}

impl Wrap for u128 {
    fn zero() -> Self {
        0
    }
    fn one() -> Self {
        1
    }
    fn add(self, other: Self) -> Self {
        self.wrapping_add(other)
    }
    fn mul(self, other: Self) -> Self {
        self.wrapping_mul(other)
    }
    unsafe fn load(source: *const u8, offset: usize, _: IntLane) -> Self {
        // SAFETY: the caller addresses one initialized u128 element.
        unsafe { source.add(offset).cast::<u128>().read_unaligned() }
    }
    unsafe fn store(destination: *mut u8, offset: usize, value: Self) {
        // SAFETY: the caller addresses one exclusive u128 output element.
        unsafe {
            destination
                .add(offset)
                .cast::<u128>()
                .write_unaligned(value);
        }
    }
}

fn integer_row<T: Wrap>(row: View<'_>, kind: ScanKind, lane: IntLane) {
    let (source_origin, source_stride) = origin(row.source_layout, row.axis, row.row);
    let (destination_origin, destination_stride) =
        origin(row.destination_layout, row.axis, row.row);

    let mut carry = match kind {
        ScanKind::Sum => T::zero(),
        ScanKind::Prod => T::one(),
    };

    for index in 0..row.extent {
        let source_offset = along(source_origin, source_stride, index);
        // SAFETY: the realized input covers this logical element at the lane width.
        let value = unsafe { T::load(row.source, source_offset, lane) };
        carry = match kind {
            ScanKind::Sum => carry.add(value),
            ScanKind::Prod => carry.mul(value),
        };
        let destination_offset = along(destination_origin, destination_stride, index);
        // SAFETY: the fresh output lease covers this logical element.
        unsafe { T::store(row.destination, destination_offset, carry) };
    }
}

fn complex_row<C: crate::dtype::Complex>(row: View<'_>, kind: ScanKind) {
    let product = matches!(kind, ScanKind::Prod);
    let (source_origin, source_stride) = origin(row.source_layout, row.axis, row.row);
    let (destination_origin, destination_stride) =
        origin(row.destination_layout, row.axis, row.row);
    let mut carry = scan_identity(product);

    for index in 0..row.extent {
        let source_offset = along(source_origin, source_stride, index);
        // SAFETY: the realized complex input covers this logical element.
        let value =
            unsafe { scan_carry(row.source.add(source_offset).cast::<C>().read_unaligned()) };
        carry = scan_combine(carry, value, product);
        let destination_offset = along(destination_origin, destination_stride, index);
        // SAFETY: the fresh output lease covers this logical element.
        unsafe {
            row.destination
                .add(destination_offset)
                .cast::<C>()
                .write_unaligned(scan_store::<C>(carry));
        }
    }
}

pub(in crate::ops::cumsum) fn origin(layout: &Layout, axis: usize, row: usize) -> (usize, isize) {
    (
        row_origin(
            layout.shape(),
            layout.byte_strides(),
            layout.byte_offset(),
            axis,
            row,
        ),
        layout.byte_strides().get(axis).copied().unwrap_or(0),
    )
}
