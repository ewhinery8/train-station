//! Per-call glue of the integer kernels: which element kind a call carries, eligibility,
//! schedules, and the instantiation of a body per element width and lane.

use super::engine::{IntArgs, IntBody, IntElement, Job, OutputKind, Plan, Pointers, run_range};
use super::vector::lane_vectorizes;
use crate::dtype::{
    BOOL_DTYPE, Dtype, DtypeIdentity, F32_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    I128_DTYPE, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE, U128_DTYPE,
};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, KernelCall,
    KernelConfiguration, KernelOutcome, KernelSignature, LiveSpan, TailStrategy, cap_workers,
    elementwise_candidates, partition_contiguous, signature_access,
};
use crate::ops::shared::broadcast::broadcast_output_equals;
use crate::ops::shared::cpu::packed_widths;
use crate::ops::shared::drivers::launch::indexed_failure;
use crate::ops::shared::index_lines::FirstFailure;
use crate::runtime::CPU_DEVICE;

/// The element kind of an integer call. Bool runs as `U8`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum IntLane {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    U128,
    I128,
}

impl IntLane {
    /// The lane of a built-in integer or Bool dtype; `None` for any other dtype.
    #[inline]
    pub(crate) fn of(identity: DtypeIdentity) -> Option<Self> {
        if identity.version != "1.0.0" {
            return None;
        }
        Some(match identity.name {
            "u8" | "bool" => Self::U8,
            "i8" => Self::I8,
            "u16" => Self::U16,
            "i16" => Self::I16,
            "u32" => Self::U32,
            "i32" => Self::I32,
            "u64" => Self::U64,
            "i64" => Self::I64,
            "u128" => Self::U128,
            "i128" => Self::I128,
            _ => return None,
        })
    }

    /// The dtype of this lane (`U8` for a Bool as well; a Bool result is named by its input).
    #[inline]
    pub(crate) const fn dtype(self) -> &'static Dtype {
        match self {
            Self::U8 => &U8_DTYPE,
            Self::I8 => &I8_DTYPE,
            Self::U16 => &U16_DTYPE,
            Self::I16 => &I16_DTYPE,
            Self::U32 => &U32_DTYPE,
            Self::I32 => &I32_DTYPE,
            Self::U64 => &U64_DTYPE,
            Self::I64 => &I64_DTYPE,
            Self::U128 => &U128_DTYPE,
            Self::I128 => &I128_DTYPE,
        }
    }

    #[inline]
    pub(crate) const fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 => 4,
            Self::U64 | Self::I64 => 8,
            Self::U128 | Self::I128 => 16,
        }
    }
}

/// The lane of a call this kernel can run: the operand or operands of one integer or Bool
/// dtype on the CPU (a shift count may also be the signed twin of an unsigned first operand),
/// a packed fresh output of the body's result dtype, and inputs that broadcast to it.
pub(crate) fn admitted_lane<B: IntBody>(signature: KernelSignature<'_>) -> Option<IntLane> {
    let KernelSignature {
        inputs, outputs, ..
    } = signature;
    let [output] = outputs else {
        return None;
    };
    let (left, right) = match (B::UNARY, inputs) {
        (true, [only]) => (only, only),
        (false, [left, right]) => (left, right),
        _ => return None,
    };
    let lane = IntLane::of(left.dtype)?;
    let width = lane.bytes();
    let (wanted, output_width) = match B::OUTPUT {
        OutputKind::Input => (left.dtype, width),
        OutputKind::Bool => (BOOL_DTYPE.identity(), 1),
        OutputKind::F32 => (F32_DTYPE.identity(), 4),
    };
    (right.dtype == left.dtype
        && output.dtype == wanted
        && left.device == CPU_DEVICE
        && right.device == CPU_DEVICE
        && output.device == CPU_DEVICE
        && left.layout.element_stride() == width
        && right.layout.element_stride() == width
        && output.layout.element_stride() == output_width
        && output.layout.is_contiguous()
        && output.layout.byte_offset() == 0
        && broadcast_output_equals(left.shape(), right.shape(), output.shape()))
    .then_some(lane)
}

/// Whether the vector lane serves this call: admitted, and the lane table says the body
/// vectorizes at this width.
pub(crate) fn admitted_vector_lane<B: IntBody>(signature: KernelSignature<'_>) -> bool {
    admitted_lane::<B>(signature).is_some_and(|lane| lane_vectorizes(B::OP, lane.bytes()))
}

/// Schedules: serial, plus the 2 and 4 worker teams the issued traffic pays for. The vector
/// lane has no masked edge: its tail is the scalar cleanup of the same body.
pub(crate) fn configurations<B: IntBody>(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
) -> ConfigurationSet {
    let signature = query.signature();
    let left = signature.inputs[0];
    let right = signature.inputs[if B::UNARY { 0 } else { 1 }];
    let output = signature.outputs[0].layout;
    let width = left.layout.element_stride();
    let output_width = output.element_stride();
    let numel = output.numel();
    let (_, cache_bytes, issued_bytes) = signature_access(signature);
    // The span also identifies the actual scalar/vector traversal on tiny calls.
    let span = if packed_widths([left.layout, right.layout, output], [width, output_width]) {
        LiveSpan::Packed
    } else if Plan::new(left.layout, right.layout, output)
        .vector_rows(width as isize, output_width as isize)
    {
        LiveSpan::ContiguousInner
    } else {
        LiveSpan::General
    };
    let base = elementwise_candidates(ElementwiseSpec {
        isa,
        span,
        numel,
        worker_limit: cap_workers(query),
        flops_per_element: u64::from(B::OUTPUT == OutputKind::F32),
        logical_bytes: (numel as u64)
            .saturating_mul(((if B::UNARY { 1 } else { 2 }) * width + output_width) as u64),
        issued_bytes,
        cache_bytes,
        dtype_bytes: width as u16,
        proposal: query.proposal(),
    });
    let mut set = ConfigurationSet::EMPTY;
    for configuration in base.as_slice() {
        if configuration.tail() != TailStrategy::MaskedEdge {
            set.push(*configuration);
        }
    }
    set
}

/// Runs the body over the call; `vector` selects the vector lane where the table allows it.
pub(crate) fn run_call<B: IntBody>(
    vector: bool,
    call: &mut KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    run_call_with::<B>(vector, call, IntArgs::NONE)
}

/// [`run_call`] for a body that reads per-call integer arguments (`IntBody::for_call`).
pub(crate) fn run_call_with<B: IntBody>(
    vector: bool,
    call: &mut KernelCall<'_>,
    args: IntArgs,
) -> Result<KernelOutcome, TensorError> {
    #[cfg(test)]
    crate::runtime::note_numeric_affinity();
    let left = call.inputs()[0];
    let right = call.inputs()[if B::UNARY { 0 } else { 1 }];
    let output = call.outputs()[0].spec().layout;
    let numel = output.numel();
    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }
    let lane = IntLane::of(left.spec().dtype).expect("supports admitted an integer lane");
    let plan = Plan::new(left.spec().layout, right.spec().layout, output);
    let failure = FirstFailure::new();
    let job = Job {
        plan: &plan,
        pointers: Pointers {
            inputs: [left.as_ptr(), right.as_ptr()],
            output: call.outputs()[0].as_mut_ptr(),
        },
        failure: &failure,
    };
    let workers = call
        .configuration()
        .unwrap_or(KernelConfiguration::OPAQUE)
        .workers()
        .max(1) as usize;
    let launch = Launch {
        lane,
        vector,
        bool_input: left.spec().dtype == BOOL_DTYPE.identity(),
        args,
        numel,
        workers,
        work: work_of::<B>,
    };
    launch_ranks(call, &job, launch)?;
    match failure.get() {
        Some(position) => Err(indexed_failure(B::REJECTION, position)),
        None => Ok(KernelOutcome::Ready),
    }
}

/// One worker's entry into a body's instantiations.
type Work = unsafe fn(&Job<'_>, Share);

/// How a call is split across ranks. The body is erased to a function pointer here, so the team
/// machinery below is instantiated once for every integer operation, not once per body.
#[derive(Clone, Copy)]
struct Launch {
    lane: IntLane,
    vector: bool,
    bool_input: bool,
    args: IntArgs,
    numel: usize,
    workers: usize,
    work: Work,
}

fn launch_ranks(
    call: &mut KernelCall<'_>,
    job: &Job<'_>,
    launch: Launch,
) -> Result<(), TensorError> {
    let Launch {
        lane,
        vector,
        bool_input,
        args,
        numel,
        workers,
        work,
    } = launch;
    call.run_ranked(workers, |rank| {
        let range = partition_contiguous(numel, rank, workers);
        // SAFETY: `supports` admitted the dtype, layouts and packed output; ranks write
        // disjoint ranges of the exclusive output.
        unsafe {
            work(
                job,
                Share {
                    lane,
                    vector,
                    bool_input,
                    args,
                    range,
                },
            )
        };
    })
}

/// The part of a call one worker runs, and the lane it runs on.
#[derive(Clone, Copy)]
struct Share {
    lane: IntLane,
    // Only the x86 AVX2 lane reads it; gating it would ripple through every `run_call` caller.
    #[cfg_attr(
        not(any(target_arch = "x86", target_arch = "x86_64")),
        allow(dead_code)
    )]
    vector: bool,
    bool_input: bool,
    args: IntArgs,
    range: (usize, usize),
}

/// # Safety
/// As [`run_range`] for the element type of the share's lane.
unsafe fn work_of<B: IntBody>(job: &Job<'_>, share: Share) {
    let body = B::for_call(share.bool_input, share.args);
    // SAFETY: forwarded from the caller.
    unsafe {
        match share.lane {
            IntLane::U8 => instantiate::<u8, B>(body, job, share),
            IntLane::I8 => instantiate::<i8, B>(body, job, share),
            IntLane::U16 => instantiate::<u16, B>(body, job, share),
            IntLane::I16 => instantiate::<i16, B>(body, job, share),
            IntLane::U32 => instantiate::<u32, B>(body, job, share),
            IntLane::I32 => instantiate::<i32, B>(body, job, share),
            IntLane::U64 => instantiate::<u64, B>(body, job, share),
            IntLane::I64 => instantiate::<i64, B>(body, job, share),
            IntLane::U128 => instantiate::<u128, B>(body, job, share),
            IntLane::I128 => instantiate::<i128, B>(body, job, share),
        }
    }
}

/// # Safety
/// As [`run_range`].
#[inline(always)]
unsafe fn instantiate<T: IntElement, B: IntBody>(body: B, job: &Job<'_>, share: Share) {
    // SAFETY: forwarded from the caller; the vector lane is selected only on a host that
    // reports AVX2 (`supports` checked it) and for a width the lane table lists.
    unsafe {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if share.vector && lane_vectorizes(B::OP, size_of::<T>()) {
            return vector_lane::<T, B>(body, job, share.range);
        }
        portable_lane::<T, B>(body, job, share.range)
    }
}

/// The row loop at the crate's baseline target. One symbol per (body, width), so the lane
/// census reads each instantiation on its own.
///
/// # Safety
/// As [`run_range`].
#[inline(never)]
unsafe fn portable_lane<T: IntElement, B: IntBody>(body: B, job: &Job<'_>, range: (usize, usize)) {
    // SAFETY: forwarded from the caller.
    unsafe { run_range::<T, B>(body, job, range) }
}

/// The whole row loop compiled with AVX2 enabled, so the body vectorizes at 256 bits.
///
/// # Safety
/// As [`run_range`], on a host with AVX2.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn vector_lane<T: IntElement, B: IntBody>(body: B, job: &Job<'_>, range: (usize, usize)) {
    // SAFETY: forwarded from the caller.
    unsafe { run_range::<T, B>(body, job, range) }
}
