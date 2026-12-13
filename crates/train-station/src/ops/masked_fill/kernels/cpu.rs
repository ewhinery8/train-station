//! The CPU masked_fill kernel: `out = mask ? value : target` in one pass.

use crate::dtype::{BOOL_DTYPE, NumericKind};
use crate::error::TensorError;
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, IsaLane, Kernel, KernelCall, KernelOutcome,
    KernelSignature, partition_contiguous,
};
use crate::ops::copy::host_width;
use crate::ops::masked_select::kernels::cpu::mask_configurations;
use crate::ops::shared::INLINE_RANK;
use crate::ops::shared::cpu::fill_input_strides;
use crate::ops::shared::drivers::register::{PrioritySlot, register_cpu_kernel};
use crate::ops::shared::index_lines::fits_target;
use crate::ops::shared::index_lines::{
    Channels, Run, Segments, copy_configurations, nonempty_shape, nonempty_strides,
};
use crate::ops::shared::simd::Isa;
use crate::ops::shared::small::Small;
use crate::runtime::{CPU_DEVICE, RuntimeBuilder};

use crate::ops::masked_fill::{MASKED_FILL, MaskedFillValue};

/// Fills the masked positions of a fresh packed copy of the target.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct MaskedFillCpuKernel;

#[derive(Clone, Copy)]
pub(in crate::ops::masked_fill) struct FillOperands {
    pub(in crate::ops::masked_fill) target: *const u8,
    pub(in crate::ops::masked_fill) mask: *const u8,
    pub(in crate::ops::masked_fill) output: *mut u8,
    pub(in crate::ops::masked_fill) value: [u8; 16],
    pub(in crate::ops::masked_fill) width: usize,
}

// SAFETY: the launch joins before the operands drop; ranks read the target and
// mask and write disjoint output ranges.
unsafe impl Send for FillOperands {}
// SAFETY: as above.
unsafe impl Sync for FillOperands {}

// SAFETY: `supports` admits a built-in target and Bool mask on cpu, a packed
// output from offset 0 of the target's shape, and a mask that broadcasts onto
// it. The walk addresses only target and mask elements the layouts reach, and
// every output element is written once by its rank's disjoint range.
unsafe impl Kernel for MaskedFillCpuKernel {
    type Attributes = MaskedFillValue;

    fn supports(&self, _value: &MaskedFillValue, signature: KernelSignature<'_>) -> bool {
        let KernelSignature {
            inputs, outputs, ..
        } = signature;
        let ([target, mask], [output]) = (inputs, outputs) else {
            return false;
        };
        host_width(target.dtype).is_some_and(|width| output.layout.element_stride() == width)
            && output.dtype == target.dtype
            && mask.dtype == BOOL_DTYPE.identity()
            && [target.device, mask.device, output.device]
                .iter()
                .all(|device| *device == CPU_DEVICE)
            && output.layout.is_contiguous()
            && output.layout.byte_offset() == 0
            && output.shape() == target.shape()
            && fits_target(mask.shape(), target.shape())
    }

    fn configurations(
        &self,
        _value: &MaskedFillValue,
        query: ConfigurationQuery<'_>,
    ) -> ConfigurationSet {
        let numel = query.signature().outputs[0].layout.numel();
        copy_configurations(query, numel)
    }

    fn run(
        &self,
        value: &MaskedFillValue,
        call: KernelCall<'_>,
    ) -> Result<KernelOutcome, TensorError> {
        run_fill::<0>(value, call)
    }
}

macro_rules! blend_kernel {
    ($kernel:ident, $isa:expr, $lane:expr, $tier:literal, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
        pub struct $kernel;

        // SAFETY: the scalar layout/ownership contract applies, with an ISA
        // gate and supported target/mask inner strides for the byte blends.
        unsafe impl Kernel for $kernel {
            type Attributes = MaskedFillValue;

            fn supports(&self, value: &MaskedFillValue, signature: KernelSignature<'_>) -> bool {
                $isa.host_available()
                    && MaskedFillCpuKernel.supports(value, signature)
                    && signature.inputs[0].layout.byte_strides().last().copied()
                        == Some(signature.outputs[0].layout.element_stride() as isize)
                    && signature.inputs[1]
                        .layout
                        .byte_strides()
                        .last()
                        .is_none_or(|&step| step == 0 || step == 1)
            }

            fn configurations(
                &self,
                _: &MaskedFillValue,
                query: ConfigurationQuery<'_>,
            ) -> ConfigurationSet {
                mask_configurations(query, query.signature().outputs[0].layout.numel(), $lane)
            }

            fn run(
                &self,
                value: &MaskedFillValue,
                call: KernelCall<'_>,
            ) -> Result<KernelOutcome, TensorError> {
                run_fill::<$tier>(value, call)
            }
        }
    };
}

blend_kernel!(
    MaskedFillCpuSseKernel,
    Isa::Sse,
    IsaLane::Sse,
    1,
    "SSE2 byte blend over contiguous target runs with a scalar tail."
);
blend_kernel!(
    MaskedFillCpuAvx2Kernel,
    Isa::Avx2,
    IsaLane::Avx2,
    2,
    "AVX2 byte blend over contiguous target runs with a scalar tail."
);

fn run_fill<const ISA: u8>(
    value: &MaskedFillValue,
    mut call: KernelCall<'_>,
) -> Result<KernelOutcome, TensorError> {
    let [target, mask] = [call.inputs()[0], call.inputs()[1]];
    let output = call.outputs()[0].spec().layout;
    let numel = output.numel();

    if numel == 0 {
        return Ok(KernelOutcome::Ready);
    }

    let mut mask_strides = Small::<isize, INLINE_RANK>::filled(output.rank(), 0);
    fill_input_strides(
        mask.spec().layout,
        output.shape(),
        mask_strides.as_mut_slice(),
    );

    let shape = nonempty_shape(output.shape());
    let strides = [
        nonempty_strides(target.spec().layout.byte_strides()),
        nonempty_strides(mask_strides.as_slice()),
    ];
    let bases = [
        target.spec().layout.byte_offset() as isize,
        mask.spec().layout.byte_offset() as isize,
    ];

    let pointers = FillOperands {
        target: target.as_ptr(),
        mask: mask.as_ptr(),
        output: call.outputs()[0].as_mut_ptr(),
        value: value.encode(
            NumericKind::from_identity(target.spec().dtype).expect("supports admits built-ins"),
        )?,
        width: output.element_stride(),
    };

    let workers = call
        .configuration()
        .map_or(1, |configuration| configuration.workers().max(1) as usize);

    call.run_ranked(workers, |rank| {
        if rank >= workers {
            return;
        }

        let (start, end) = partition_contiguous(numel, rank, workers);
        if start >= end {
            return;
        }

        let mut walk = Segments::<2>::at(
            Channels {
                shape,
                strides,
                bases,
            },
            start,
        );
        let steps = walk.steps();
        let mut position = start;

        while position < end {
            let run = walk.next(end - position);
            // SAFETY: `supports` fixed the geometry; both inputs are realized
            // and the output range is exclusively this rank's.
            unsafe { fill_run::<ISA>(pointers, (&run, steps), position) };
            position += run.len;
        }
    })?;

    Ok(KernelOutcome::Ready)
}

/// Writes one run: `value` where the mask byte is nonzero, else the target element.
///
/// # Safety
///
/// The run's offsets and steps address `len` initialized target and mask
/// elements; `pointers.output` is exclusively owned for `len` elements at `position`.
/// A nonzero `ISA` requires SSE2 (1) or AVX2 (2) on the executing thread.
#[inline]
unsafe fn fill_run<const ISA: u8>(
    pointers: FillOperands,
    run: (&Run<2>, [isize; 2]),
    position: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let used = if ISA != 0 && run.1[0] == pointers.width as isize && matches!(run.1[1], 0 | 1) {
        // SAFETY: the specialist proves its ISA and this run has supported strides.
        unsafe { super::simd::blend::<ISA>(pointers, run, position) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let used = 0;

    let tail = Run {
        offsets: [
            run.0.offsets[0] + used as isize * run.1[0],
            run.0.offsets[1] + used as isize * run.1[1],
        ],
        len: run.0.len - used,
    };
    let run = (&tail, run.1);
    let position = position + used;

    // SAFETY: the width is the validated packed output encoding.
    unsafe {
        match pointers.width {
            1 => fill_typed::<u8>(pointers, run, position),
            2 => fill_typed::<u16>(pointers, run, position),
            4 => fill_typed::<u32>(pointers, run, position),
            8 => fill_typed::<u64>(pointers, run, position),
            16 => fill_typed::<u128>(pointers, run, position),
            _ => unreachable!("built-in element width"),
        }
    }
}

/// # Safety
/// As [`fill_run`], with `T` matching the encoded width.
#[inline]
unsafe fn fill_typed<T: Copy>(pointers: FillOperands, run: (&Run<2>, [isize; 2]), position: usize) {
    let (run, [target_step, mask_step]) = run;
    let [mut target_at, mut mask_at] = run.offsets;
    // SAFETY: all bytes of the scalar encoding are initialized.
    let value = unsafe { pointers.value.as_ptr().cast::<T>().read_unaligned() };

    for slot in 0..run.len {
        // SAFETY: forwarded from the caller.
        unsafe {
            let masked = pointers.mask.offset(mask_at).read() != 0;
            let kept = pointers
                .target
                .offset(target_at)
                .cast::<T>()
                .read_unaligned();
            pointers
                .output
                .cast::<T>()
                .add(position + slot)
                .write(if masked { value } else { kept });
        }

        target_at += target_step;
        mask_at += mask_step;
    }
}

pub(in crate::ops::masked_fill) fn install_kernel(
    builder: &mut RuntimeBuilder,
) -> Result<(), TensorError> {
    register_cpu_kernel(
        builder,
        MASKED_FILL,
        ("masked_fill_cpu", "1.0.0"),
        (None, PrioritySlot::F32),
        MaskedFillCpuKernel,
    )?;
    register_cpu_kernel(
        builder,
        MASKED_FILL,
        ("masked_fill_cpu_sse", "1.0.0"),
        (Some(Isa::Sse), PrioritySlot::F32),
        MaskedFillCpuSseKernel,
    )?;
    register_cpu_kernel(
        builder,
        MASKED_FILL,
        ("masked_fill_cpu_avx2", "1.0.0"),
        (Some(Isa::Avx2), PrioritySlot::F32),
        MaskedFillCpuAvx2Kernel,
    )
}
