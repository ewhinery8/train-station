//! Strict Add/Relu at the final ascending-K C store, including demanded source outputs.

use super::kernels::microkernel::Micro;
use crate::TensorError;
use crate::kernel::{IsaLane, KernelCall, KernelOutput};
use crate::ops::{
    shared::lane_ops::canonical_nan,
    shared::lanes::{F32x1, Lanes},
    shared::math::act::relu_lanes,
    shared::simd::Isa,
};
use crate::tensor::Layout;

/// Invocation-owned epilogue spans. The synchronous GEMM join bounds every access.
pub(crate) struct Epilogue {
    bias: *const u8,
    mapping: *const Layout,
    /// Byte offset of bias column zero when the bias varies only along the contiguous
    /// output columns, so a full output vector reads one contiguous bias vector.
    columns: Option<usize>,
    outputs: [*mut f32; 3],
    bias_first: bool,
}
// SAFETY: immutable checked mapping and initialized bias; each joined tile owns its
// disjoint output ranges. The owner keeps the descriptor and all spans alive.
unsafe impl Sync for Epilogue {}

pub(crate) fn run(
    call: &mut KernelCall<'_>,
    (operands, mapping, bias_first): ([usize; 3], &Layout, bool),
    projected: [Option<usize>; 3],
) -> Result<(), TensorError> {
    let inputs = [call.inputs()[operands[0]], call.inputs()[operands[1]]];
    let bias = call.inputs()[operands[2]];
    let executor = call.executor();
    let grant = call.grant();
    let client = call.client();
    let configuration = call.configuration();
    let pool = call.pool();
    let device = call.device();

    let mut pointers = [std::ptr::null_mut(); 3];
    for (stage, ordinal) in projected.into_iter().enumerate() {
        if let Some(ordinal) = ordinal {
            let output = &mut call.outputs()[ordinal];
            pointers[stage] = output
                .as_mut_ptr()
                .wrapping_add(output.spec().layout.byte_offset())
                .cast::<f32>();
        }
    }

    let primary = projected
        .into_iter()
        .flatten()
        .next()
        .expect("observable structured output");
    let output = &mut call.outputs()[primary];
    let spec = output.spec();
    let pointer = output.as_mut_ptr();
    let capacity = output.capacity();

    // SAFETY: primary output is exclusively held by this call; no other output
    // borrow overlaps, and all structured projections have the same packed layout.
    let mut output = [unsafe { KernelOutput::new(spec, pointer, capacity) }];

    let epilogue = Epilogue {
        bias: bias.as_ptr(),
        mapping,
        columns: column_bias(mapping),
        outputs: pointers,
        bias_first,
    };

    let mut inner = KernelCall::new(&inputs, &mut output, crate::operation::Numerics::STRICT)
        .with_cpu_features(call.cpu_features());
    if let Some(value) = executor {
        inner = inner.on_executor(value);
    }
    if let Some(value) = grant {
        inner = inner.with_grant(value);
    }
    if let Some(value) = client {
        inner = inner.for_client(value);
    }
    if let Some(value) = configuration {
        inner = inner.with_configuration(value);
    }
    if let Some(value) = pool {
        inner = inner.with_pool(value);
    }
    if let Some(value) = device {
        inner = inner.with_device(value);
    }

    let Some(mut gemm) =
        super::kernels::gemm::setup::gemm_from(&inputs[0], &inputs[1], &inner.outputs()[0])
    else {
        // Empty output writes nothing; K=0 supplies the canonical positive-zero
        // accumulator directly to the same epilogue without allocating a panel.
        let width = spec.layout.shape().last().copied().unwrap_or(1).max(1);
        for index in 0..spec.layout.numel() {
            // SAFETY: each packed projected output owns this logical element.
            unsafe { epilogue.store((index, index % width), F32x1::splat(0.0)) };
        }
        return Ok(());
    };

    gemm.epilogue = &epilogue;

    let isa = match configuration.expect("structured configuration").isa() {
        IsaLane::Avx512 => Isa::Avx512,
        IsaLane::Avx2 => Isa::Avx2,
        _ => Isa::Sse,
    };

    super::kernels::gemm::launch::<f32>(isa, &mut inner, Some(&gemm))
}

/// Byte offset of column zero when every leading axis repeats one bias row and the last axis
/// is unit-stride; the packed projected outputs then make `column` the logical last index.
fn column_bias(mapping: &Layout) -> Option<usize> {
    let (shape, strides) = (mapping.shape(), mapping.byte_strides());
    let last = shape.len().checked_sub(1)?;
    (shape[last] > 1
        && strides[last] == 4
        && shape[..last]
            .iter()
            .zip(&strides[..last])
            .all(|(&size, &stride)| size == 1 || stride == 0))
    .then(|| mapping.byte_offset())
}

impl Epilogue {
    #[inline]
    fn bias_offset(&self, index: usize) -> usize {
        // SAFETY: descriptor and immutable layout outlive this joined numeric invocation.
        let layout = unsafe { &*self.mapping };

        if layout.is_contiguous() && layout.element_stride() == 4 {
            return layout.byte_offset() + index * 4;
        }

        let mut index = index;
        let mut offset = layout.byte_offset();

        for (&size, &stride) in layout.shape().iter().zip(layout.byte_strides()).rev() {
            offset = offset.wrapping_add_signed((index % size.max(1)) as isize * stride);
            index /= size.max(1);
        }

        offset
    }

    /// # Safety
    /// `L`'s ISA is enabled, and this exclusive tile owns `L::WIDTH` logical outputs starting at
    /// `index`, whose first lane is output column `column`; a column-bias vector lies within
    /// one output row.
    #[inline(always)]
    unsafe fn store<L: Lanes>(&self, (index, column): (usize, usize), accumulator: L) {
        let bias = match self.columns {
            // SAFETY: the bias is unit-stride over the output's last axis and the vector lies
            // within one row, so `L::WIDTH` initialized bias scalars follow column `column`.
            Some(base) => unsafe { L::load(self.bias.add(base + column * 4).cast::<f32>()) },
            None => {
                let mut bias = [0.0f32; 16];
                for (lane, value) in bias.iter_mut().enumerate().take(L::WIDTH) {
                    // SAFETY: checked expanded mapping addresses only initialized bias scalars.
                    *value = unsafe {
                        self.bias
                            .add(self.bias_offset(index + lane))
                            .cast::<f32>()
                            .read_unaligned()
                    };
                }
                // SAFETY: bias has at least L::WIDTH initialized lanes.
                unsafe { L::load(bias.as_ptr()) }
            }
        };

        let (left, right) = if self.bias_first {
            (bias, accumulator)
        } else {
            (accumulator, bias)
        };

        let added = canonical_nan((left, right), left.add(right));
        let values = [accumulator, added, relu_lanes(added)];

        for (pointer, value) in self.outputs.into_iter().zip(values) {
            if !pointer.is_null() {
                // SAFETY: requested output is exclusive and this tile owns the whole lane span.
                unsafe { value.store(pointer.add(index)) };
            }
        }
    }
}

/// # Safety
/// Panel's final-K descriptor and spans outlive the store; row/col identifies one live scalar.
#[inline(always)]
pub(super) unsafe fn scalar_store(panel: Micro, (row, col): (usize, usize), value: f32) {
    if panel.epilogue.is_null() {
        // SAFETY: caller owns this live C element.
        unsafe { super::finish::scalar_store(panel, (row, col), value) };
    } else {
        let value = if panel.finish_nan {
            super::finish::scalar(value)
        } else {
            value
        };

        let index = (panel.c_base.wrapping_add_signed(
            (panel.row0 + row) as isize * panel.c_row + (panel.col0 + col) as isize * panel.c_col,
        )) / 4;

        // SAFETY: caller proves descriptor, mapping and exclusive output spans.
        unsafe { (*panel.epilogue).store((index, panel.col0 + col), F32x1::splat(value)) };
    }
}

macro_rules! vector_store {
    ($name:ident, $register:ty, $lanes:ty) => {
        /// # Safety
        /// The host supports the register's ISA, `panel` describes a full contiguous output vector
        /// at `(row, col)`, and any epilogue mapping and output spans are valid and exclusive.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        #[inline(always)]
        pub(super) unsafe fn $name(panel: Micro, (row, col): (usize, usize), value: $register) {
            if panel.epilogue.is_null() {
                // SAFETY: caller owns a full contiguous output vector.
                unsafe { super::finish::$name(panel, (row, col), value) };
            } else {
                // SAFETY: the lane type is a transparent wrapper of this register.
                let mut lanes = unsafe { std::mem::transmute::<$register, $lanes>(value) };

                if panel.finish_nan {
                    lanes = <$lanes>::select(
                        lanes.cmpne(lanes),
                        <$lanes>::splat(super::finish::CANONICAL_NAN),
                        lanes,
                    );
                }

                let index = (panel.c_base.wrapping_add_signed(
                    (panel.row0 + row) as isize * panel.c_row
                        + (panel.col0 + col) as isize * panel.c_col,
                )) / 4;

                // SAFETY: ISA and all projected spans are established by the caller.
                unsafe { (*panel.epilogue).store((index, panel.col0 + col), lanes) };
            }
        }
    };
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::ops::shared::arch;
vector_store!(store_avx2, arch::__m256, crate::ops::shared::lanes::F32x8);
vector_store!(
    store_avx512,
    arch::__m512,
    crate::ops::shared::lanes::F32x16
);
