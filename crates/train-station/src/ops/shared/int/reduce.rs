//! Integer reductions: widen before modular accumulation, then publish the result.

use super::dispatch::IntLane;
use super::reduce_lanes::{Accumulator, Source, packed_part, vector_part};
use crate::dtype::{Dtype, DtypeIdentity, F32_DTYPE, I64_DTYPE};
use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelDomain,
    KernelIdentity, KernelOutcome, KernelSignature, KernelSpec, reduction_tree_chunks,
};
use crate::layout::Layout;
use crate::operation::{InferredOutputs, OperationIdentity, TensorSpec};
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::index_lines::{Channels, Segments};
use crate::ops::shared::rank_slots::Slots;
use crate::ops::shared::reduction::{ReduceOptions, Reduction};
use crate::ops::shared::small::Small;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};

/// The integer result dtype; mean publishes F32 after division.
///
/// Every integer of at most 64 bits (Bool included) sums and multiplies to `I64`, as ATen
/// promotes them to `kLong` (`ReduceOps.cpp`). An unsigned source accumulates in `u64` and
/// publishes the same bits as `I64`: modular arithmetic does not depend on the reading, so a
/// total of `2^63` or more reads as the wrapped negative value ATen gives.
#[inline]
pub(crate) fn output_dtype(input: DtypeIdentity, mean: bool) -> Option<&'static Dtype> {
    let lane = IntLane::of(input)?;
    Some(if mean {
        &F32_DTYPE
    } else {
        match lane {
            IntLane::I8
            | IntLane::I16
            | IntLane::I32
            | IntLane::I64
            | IntLane::U8
            | IntLane::U16
            | IntLane::U32
            | IntLane::U64 => &I64_DTYPE,
            IntLane::I128 | IntLane::U128 => lane.dtype(),
        }
    })
}

/// Inference for a built-in integer reduction. Called only after the float fast path.
pub(crate) fn infer(
    input: &TensorSpec<&Layout>,
    options: &ReduceOptions,
    mean: bool,
) -> Result<InferredOutputs, TensorError> {
    let dtype = output_dtype(input.dtype, mean).ok_or_else(|| {
        TensorError::new(
            ErrorKind::Dtype,
            "reduction requires a supported numeric dtype",
        )
    })?;

    if input.device != CPU_DEVICE {
        return Err(TensorError::new(
            ErrorKind::Device,
            "integer reduction requires cpu",
        ));
    }

    let plan = Reduction::prepare(input.shape(), options)?;
    Ok(InferredOutputs::one(TensorSpec::new(
        dtype.identity(),
        Layout::from_shape(plan.output_shape(), dtype.element_stride())?,
        CPU_DEVICE,
    )))
}

fn supports(options: &ReduceOptions, signature: KernelSignature<'_>, mean: bool) -> bool {
    let ([input], [output]) = (signature.inputs, signature.outputs) else {
        return false;
    };
    IntLane::of(input.dtype).is_some()
        && output_dtype(input.dtype, mean).is_some_and(|dtype| {
            input.device == CPU_DEVICE
                && output.device == CPU_DEVICE
                && input.layout.element_stride() == IntLane::of(input.dtype).unwrap().bytes()
                && output.dtype == dtype.identity()
                && output.layout.is_contiguous()
                && output.layout.byte_offset() == 0
                && output.layout.element_stride() == dtype.element_stride()
                && Reduction::prepare(input.shape(), options)
                    .is_ok_and(|plan| plan.output_shape() == output.shape())
        })
}

macro_rules! dimension_kernel {
    ($name:ident, $mode:expr, $vector:expr) => {
        /// Integer reduction over live layouts with a widened modular accumulator.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;
        // SAFETY: supports proves the input and output encodings and layouts. Each rank owns
        // disjoint rows or partials; execution joins before publication or lease release.
        unsafe impl Kernel for $name {
            type Attributes = ReduceOptions;
            const DOMAIN: KernelDomain = KernelDomain::Integral;
            fn supports(&self, options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
                supports(options, signature, $mode == 2)
                    && (!$vector || vector_supports(options, signature))
            }

            fn configurations(
                &self,
                options: &ReduceOptions,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                let extent = Reduction::prepare(query.signature().inputs[0].shape(), options)
                    .expect("supports validated axes")
                    .reduced_extent();
                floating_work(
                    reduction_tree_chunks(
                        query,
                        if $vector {
                            IsaLane::Avx2
                        } else {
                            IsaLane::Scalar
                        },
                        extent,
                    ),
                    if $mode == 2 {
                        query.signature().outputs[0].layout.numel() as u64
                    } else {
                        0
                    },
                )
            }

            fn run(
                &self,
                options: &ReduceOptions,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                execute::<$mode>(options, call, $vector)
            }
        }
    };
}
dimension_kernel!(SumDimsIntCpuPortableKernel, 0, false);
dimension_kernel!(SumDimsIntCpuAvx2Kernel, 0, true);
dimension_kernel!(ProductIntCpuPortableKernel, 1, false);
dimension_kernel!(MeanIntCpuPortableKernel, 2, false);
dimension_kernel!(MeanIntCpuAvx2Kernel, 2, true);

macro_rules! full_kernel {
    ($name:ident, $vector:expr) => {
        /// Full integer sum with widened modular accumulation.
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $name;
        // SAFETY: as for the dimension kernels, with all axes reduced.
        unsafe impl Kernel for $name {
            type Attributes = ();
            const DOMAIN: KernelDomain = KernelDomain::Integral;
            fn supports(&self, _: &(), signature: KernelSignature<'_>) -> bool {
                supports(&ReduceOptions::all(), signature, false)
                    && (!$vector || vector_supports(&ReduceOptions::all(), signature))
            }

            fn configurations(&self, _: &(), query: ConfigurationQuery<'_>) -> ConfigurationSet {
                floating_work(
                    crate::kernel::reduction_tree(
                        query,
                        if $vector {
                            IsaLane::Avx2
                        } else {
                            IsaLane::Scalar
                        },
                    ),
                    0,
                )
            }

            fn run(&self, _: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
                execute::<0>(&ReduceOptions::all(), call, $vector)
            }
        }
    };
}
full_kernel!(SumIntCpuPortableKernel, false);
full_kernel!(SumIntCpuAvx2Kernel, true);

fn vector_supports(options: &ReduceOptions, signature: KernelSignature<'_>) -> bool {
    let input = signature.inputs[0];
    crate::ops::shared::simd::Isa::Avx2.host_available()
        && input.layout.element_stride() <= 8
        && input.layout.is_contiguous()
        && Reduction::prepare(input.shape(), options).is_ok_and(|plan| {
            plan.reduced()
                .iter()
                .copied()
                .eq(input.layout.rank() - plan.reduced().len()..input.layout.rank())
        })
}

fn floating_work(base: ConfigurationSet, flops: u64) -> ConfigurationSet {
    let mut result = ConfigurationSet::EMPTY;
    for configuration in base.as_slice() {
        result.push(configuration.with_work(configuration.work().with_flops(flops)));
    }
    result
}

pub(crate) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    register(builder, "sum", SumIntCpuPortableKernel)?;
    register_vector(builder, "sum", SumIntCpuAvx2Kernel)?;
    register(builder, "sum_dims", SumDimsIntCpuPortableKernel)?;
    register_vector(builder, "sum_dims", SumDimsIntCpuAvx2Kernel)?;
    register(builder, "product", ProductIntCpuPortableKernel)?;
    register(builder, "mean", MeanIntCpuPortableKernel)?;
    register_vector(builder, "mean", MeanIntCpuAvx2Kernel)
}

fn register<K: Kernel>(
    builder: &mut RuntimeBuilder,
    name: &'static str,
    kernel: K,
) -> Result<(), TensorError> {
    let kernel_name = match name {
        "sum" => "sum_int_cpu_portable",
        "sum_dims" => "sum_dims_int_cpu_portable",
        "product" => "product_int_cpu_portable",
        _ => "mean_int_cpu_portable",
    };

    builder.register_kernel(
        KernelSpec {
            operation: OperationIdentity {
                name,
                version: "1.0.0",
            },
            identity: KernelIdentity {
                name: kernel_name,
                version: "1.0.0",
            },
            priority: crate::kernel::DEFAULT_KERNEL_PRIORITY - 2,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        kernel,
    )
}

fn register_vector<K: Kernel>(
    builder: &mut RuntimeBuilder,
    name: &'static str,
    kernel: K,
) -> Result<(), TensorError> {
    let kernel_name = match name {
        "sum" => "sum_int_cpu_avx2",
        "sum_dims" => "sum_dims_int_cpu_avx2",
        _ => "mean_int_cpu_avx2",
    };
    let isa = crate::ops::shared::simd::Isa::Avx2;
    crate::ops::shared::simd::register_specialist(
        builder,
        crate::ops::shared::simd::SpecialistReg {
            spec: KernelSpec {
                operation: OperationIdentity {
                    name,
                    version: "1.0.0",
                },
                identity: KernelIdentity {
                    name: kernel_name,
                    version: "1.0.0",
                },
                priority: isa.priority() + 2,
                provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
            },
            kernel,
            feature: isa.feature(),
        },
    )
}

struct Job<'a> {
    input: *const u8,
    output: *mut u8,
    layout: &'a Layout,
    plan: &'a Reduction,
    shape: Small<usize, INLINE_RANK>,
    strides: Small<isize, INLINE_RANK>,
    packed: bool,
    vector: bool,
}
// SAFETY: the call retains both leases through run_ranked; input is read-only.
unsafe impl Send for Job<'_> {}
// SAFETY: output writes are to disjoint rows; partial slots are separately owned by rank.
unsafe impl Sync for Job<'_> {}
impl Job<'_> {
    fn origin(&self, row: usize) -> usize {
        self.plan.element_offset(self.layout, (row, 0))
    }

    fn store<A: Accumulator, const MODE: u8>(&self, row: usize, value: A) {
        // SAFETY: each row belongs to one worker or the joined caller; supports proved dtype.
        unsafe {
            if MODE == 2 {
                self.output
                    .cast::<f32>()
                    .add(row)
                    .write((value.to_f64() / self.plan.reduced_extent() as f64) as f32);
            } else {
                self.output.cast::<A>().add(row).write(value);
            }
        }
    }
}

fn execute<const MODE: u8>(
    options: &ReduceOptions,
    mut call: KernelCall<'_>,
    vector: bool,
) -> Result<KernelOutcome, TensorError> {
    let input = call.inputs()[0];
    let layout = input.spec().layout;
    let plan = Reduction::prepare(layout.shape(), options)?;

    if plan.output_count() == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let mut shape = Small::filled(plan.reduced().len(), 0);
    let mut strides = Small::filled(plan.reduced().len(), 0);
    for (index, axis) in plan.reduced().iter().copied().enumerate() {
        shape.as_mut_slice()[index] = layout.shape()[axis];
        strides.as_mut_slice()[index] = layout.byte_strides()[axis];
    }

    let packed = layout.is_contiguous()
        && plan
            .reduced()
            .iter()
            .copied()
            .eq(layout.rank() - plan.reduced().len()..layout.rank());

    let job = Job {
        input: input.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        layout,
        plan: &plan,
        shape,
        strides,
        packed,
        vector,
    };

    let workers = call
        .configuration()
        .map_or(1, |config| config.workers().max(1) as usize);

    macro_rules! run {
        ($ty:ty) => {
            run::<$ty, MODE>(&call, &job, workers)?
        };
    }

    match IntLane::of(input.spec().dtype).expect("supports admitted the integer dtype") {
        IntLane::I8 => run!(i8),
        IntLane::U8 => run!(u8),
        IntLane::I16 => run!(i16),
        IntLane::U16 => run!(u16),
        IntLane::I32 => run!(i32),
        IntLane::U32 => run!(u32),
        IntLane::I64 => run!(i64),
        IntLane::U64 => run!(u64),
        IntLane::I128 => run!(i128),
        IntLane::U128 => run!(u128),
    }

    Ok(KernelOutcome::Ready)
}

#[inline(always)]
pub(in crate::ops::shared) fn combine<A: Accumulator, const MODE: u8>(left: A, right: A) -> A {
    if MODE == 1 {
        left.wrapping_mul(right)
    } else {
        left.wrapping_add(right)
    }
}

#[inline(always)]
pub(in crate::ops::shared) fn identity<A: Accumulator, const MODE: u8>() -> A {
    if MODE == 1 { A::ONE } else { A::ZERO }
}

fn run<S: Source, const MODE: u8>(
    call: &KernelCall<'_>,
    job: &Job<'_>,
    workers: usize,
) -> Result<(), TensorError> {
    let count = job.plan.output_count();
    let extent = job.plan.reduced_extent();

    if workers == 1 || count >= workers {
        return call.run_ranked(workers, |rank| {
            for row in rank * count / workers..(rank + 1) * count / workers {
                job.store::<S::Acc, MODE>(row, row_part::<S, MODE>(job, row, (0, extent)));
            }
        });
    }

    // At most four ranks are enumerated. Each rank initializes its unique slot before join.
    let mut values = [identity::<S::Acc, MODE>(); 4];
    let slots = Slots::new(values.as_mut_ptr());
    for row in 0..count {
        call.run_ranked(workers, |rank| {
            let value = row_part::<S, MODE>(
                job,
                row,
                (rank * extent / workers, (rank + 1) * extent / workers),
            );
            slots.write(rank, value);
        })?;

        let total = values[..workers]
            .iter()
            .copied()
            .fold(identity::<S::Acc, MODE>(), combine::<S::Acc, MODE>);
        job.store::<S::Acc, MODE>(row, total);
    }

    Ok(())
}

fn row_part<S: Source, const MODE: u8>(job: &Job<'_>, row: usize, range: (usize, usize)) -> S::Acc {
    let (start, end) = range;
    if start == end {
        return identity::<S::Acc, MODE>();
    }

    let origin = job.origin(row);
    if job.packed {
        let pointer = job.input.wrapping_add(origin).cast::<S>();
        // SAFETY: supports admits the source and all elements of this rank's packed range.
        return unsafe {
            if job.vector && MODE != 1 && size_of::<S>() <= 8 {
                vector_part::<S, MODE>(pointer, range)
            } else {
                packed_part::<S, MODE>(pointer, range)
            }
        };
    }

    strided_part::<S, MODE>(job, origin, range)
}

#[inline(never)]
fn strided_part<S: Source, const MODE: u8>(
    job: &Job<'_>,
    origin: usize,
    range: (usize, usize),
) -> S::Acc {
    let (start, end) = range;
    let mut total = identity::<S::Acc, MODE>();

    let mut walk = Segments::at(
        Channels {
            shape: job.shape.as_slice(),
            strides: [job.strides.as_slice()],
            bases: [origin as isize],
        },
        start,
    );

    let step = walk.steps()[0];
    let mut position = start;
    while position < end {
        let segment = walk.next(end - position);
        let pointer = job.input.wrapping_offset(segment.offsets[0]);

        for index in 0..segment.len {
            // SAFETY: Segments walks only this reduced subspace in the validated input.
            let value = unsafe {
                pointer
                    .offset(index as isize * step)
                    .cast::<S>()
                    .read_unaligned()
            }
            .widen();
            total = combine::<S::Acc, MODE>(total, value);
        }

        position += segment.len;
    }
    total
}
