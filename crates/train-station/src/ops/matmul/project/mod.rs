//! Linear projection on the packed GEMM. Weight `[N,K]` is the transposed B panel.

use crate::kernel::{KernelCall, KernelInput};
use crate::layout::Layout;
use crate::ops::shared::simd::Isa;

use super::kernels::gemm::{Gemm, launch};
use super::kernels::microkernel::GemmElement;
use super::kernels::{gemm, gemm::setup::left_matrix_strides, gemm::setup::out_matrix_strides};
use super::orient::{Facts, Projection, swapped};

/// Run `linear` through the packed ascending-K GEMM. Bias is a C-tile epilogue.
pub(super) fn run_linear<T: GemmElement>(
    isa: Isa,
    call: &mut KernelCall<'_>,
) -> Result<(), crate::error::TensorError> {
    let numel = call.outputs()[0].spec().layout.numel();
    if numel == 0 {
        return Ok(());
    }

    let k = call.inputs()[0]
        .spec()
        .layout
        .shape()
        .last()
        .copied()
        .unwrap_or(0);

    if k == 0 {
        write_empty_contraction::<T>(call);
        return Ok(());
    }

    let natural = linear_gemm(call);
    let features = call.cpu_features();
    let whole = cfg!(any(target_arch = "x86", target_arch = "x86_64"))
        && matches!(isa, Isa::Avx2)
        && features.avx2()
        && features.fma();

    match Projection::of(&Facts::of(&natural, T::BYTES, whole)) {
        Projection::Rows => launch::<T>(isa, call, Some(&natural)),
        Projection::Vector => launch::<T>(isa, call, Some(&swapped(&natural))),
        Projection::Transposed => super::kernels::transposed::run::<T>(isa, call, &natural),
    }
}

/// The call as one product: every leading index of the input is a row when the input's
/// leading axes fold ([`folded_rows`](crate::ops::matmul::kernels::gemm::setup::folded_rows)).
pub(super) fn linear_gemm(call: &mut KernelCall<'_>) -> Gemm {
    let mut gemm = linear_geometry(call);
    let input = call.inputs()[0].spec().layout;
    gemm::setup::fold(&mut gemm, input, call.outputs()[0].spec().layout);
    gemm
}

/// The call as a batch of products of the input's last two axes. Integer teams share
/// the batch, so they keep this walk.
pub(super) fn linear_geometry(call: &mut KernelCall<'_>) -> Gemm {
    let input = call.inputs()[0];
    let weight = call.inputs()[1];
    let in_layout = input.spec().layout;
    let weight_layout = weight.spec().layout;
    let left_vector = in_layout.rank() == 1;
    let weight_vector = weight_layout.rank() == 1;
    let k = in_layout.shape()[in_layout.rank() - 1];

    let n = if weight_vector {
        1
    } else {
        weight_layout.shape()[0]
    };
    let rows = if left_vector {
        1
    } else {
        in_layout.shape()[in_layout.rank() - 2]
    };

    let (left_row, left_k) = left_matrix_strides(in_layout, left_vector);
    let weight_strides = weight_layout.byte_strides();
    let (right_n, right_k) = if weight_vector {
        (0, weight_strides[0])
    } else {
        // B[k, n] = weight[n, k] from the live layout. No transposed tensor.
        (weight_strides[0], weight_strides[1])
    };

    let plan = LinearPlan {
        left: input.as_ptr(),
        right: weight.as_ptr(),
        rows,
        n,
        k,
        left_row,
        left_k,
        right_n,
        right_k,
        batch_rank: if left_vector { 0 } else { in_layout.rank() - 2 },
        left_prefix: gemm::setup::prefix_len(in_layout.rank(), left_vector),
        left_off: in_layout.byte_offset(),
        right_off: weight_layout.byte_offset(),
        left_vector,
        weight_vector,
        // One output feature reads one bias element whatever the bias's stride, which a
        // one-column product applies per row (`super::column`).
        bias: bias_view(call.inputs().get(2).copied(), n == 1),
    };

    let output = call.outputs()[0].spec().layout;
    let (out_row, out_n) = out_matrix_strides(output, plan.left_vector, plan.weight_vector);
    Gemm {
        epilogue: std::ptr::null(),
        finish_nan: false,
        left: plan.left,
        right: plan.right,
        out: std::ptr::null_mut(),
        rows: plan.rows,
        n: plan.n,
        k: plan.k,
        left_row: plan.left_row,
        left_k: plan.left_k,
        right_n: plan.right_n,
        right_k: plan.right_k,
        out_row,
        out_n,
        batch_rank: plan.batch_rank,
        left_prefix: plan.left_prefix,
        right_prefix: 0,
        left_off: plan.left_off,
        right_off: plan.right_off,
        out_off: output.byte_offset(),
        bias: plan.bias.map(|view| view.base).unwrap_or(std::ptr::null()),
        bias_stride: plan.bias.map(|view| view.stride).unwrap_or(0),
        bias_off: plan.bias.map(|view| view.offset).unwrap_or(0),
    }
}

struct LinearPlan {
    left: *const u8,
    right: *const u8,
    rows: usize,
    n: usize,
    k: usize,
    left_row: isize,
    left_k: isize,
    right_n: isize,
    right_k: isize,
    batch_rank: usize,
    left_prefix: usize,
    left_off: usize,
    right_off: usize,
    left_vector: bool,
    weight_vector: bool,
    bias: Option<BiasView>,
}

#[derive(Clone, Copy)]
struct BiasView {
    base: *const u8,
    stride: isize,
    offset: usize,
    scalar: bool,
}

fn bias_view(input: Option<KernelInput<'_>>, weight_vector: bool) -> Option<BiasView> {
    let input = input?;
    let layout = input.spec().layout;
    let scalar = weight_vector || layout.rank() == 0;
    let stride = if scalar { 0 } else { layout.byte_strides()[0] };
    Some(BiasView {
        base: input.as_ptr(),
        stride,
        offset: layout.byte_offset(),
        scalar,
    })
}

/// `K = 0` writes `+0`, then one IEEE bias add; a bias that LibTorch fuses into `addmm` is
/// copied instead, so a `-0` stays `-0`. No packed panel.
fn write_empty_contraction<T: GemmElement>(call: &mut KernelCall<'_>) {
    let weight = call.inputs()[1].spec().layout;
    let weight_vector = weight.rank() == 1;
    let bias = bias_view(call.inputs().get(2).copied(), weight_vector);
    let copied = bias_is_fused(call.inputs());
    let layout = call.outputs()[0].spec().layout;
    let numel = layout.numel();
    let columns = output_columns(layout, weight_vector);
    let stride = layout.element_stride();
    let mut cursor = call.outputs()[0]
        .as_mut_ptr()
        .wrapping_add(layout.byte_offset());

    for index in 0..numel {
        let value = match bias {
            None => T::ZERO,
            Some(view) if copied => read_bias::<T>(view, index % columns),
            Some(view) => T::ZERO + read_bias::<T>(view, index % columns),
        };

        // SAFETY: infer built a packed nonempty dest; realize gave exclusive storage.
        // A present bias addresses one initialized element of T.
        unsafe {
            cursor.cast::<T>().write(value);
            cursor = cursor.add(stride);
        }
    }
}

/// Whether `at::linear` (2.14) hands the bias to `addmm` with a matrix weight, which copies the
/// bias over an empty contraction: any bias beside a rank-2 input, or a contiguous vector bias
/// beside a contiguous input. Every other form adds the bias to the `+0` of an empty `matmul`.
pub(crate) fn bias_is_fused(inputs: &[KernelInput<'_>]) -> bool {
    let [input, weight, bias] = inputs else {
        return false;
    };
    let (input, weight, bias) = (
        input.spec().layout,
        weight.spec().layout,
        bias.spec().layout,
    );

    weight.rank() == 2
        && (input.rank() == 2
            || (bias.rank() == 1 && bias.is_contiguous() && input.is_contiguous()))
}

fn output_columns(output: &Layout, weight_vector: bool) -> usize {
    if weight_vector || output.rank() == 0 {
        1
    } else {
        output.shape()[output.rank() - 1].max(1)
    }
}

fn read_bias<T: GemmElement>(bias: BiasView, column: usize) -> T {
    let index = if bias.scalar { 0 } else { column };
    let offset = bias
        .offset
        .wrapping_add_signed((index as isize).wrapping_mul(bias.stride));

    // SAFETY: bias layout spans this initialized T.
    unsafe { bias.base.wrapping_add(offset).cast::<T>().read() }
}

/// One finished C tile that still needs its bias add.
pub(super) struct BiasTile {
    pub base: usize,
    pub origin: (usize, usize),
    pub size: (usize, usize),
}

/// Add bias to one finished C tile. One IEEE add after the ascending-K chain.
pub(super) fn add_bias<T: GemmElement>(gemm: Gemm, tile: BiasTile) {
    if gemm.bias.is_null() {
        return;
    }

    let (row0, col0) = tile.origin;
    let (rows, cols) = tile.size;
    let base = tile.base;

    for row in 0..rows {
        for col in 0..cols {
            let offset = base.wrapping_add_signed(
                (row0 as isize + row as isize).wrapping_mul(gemm.out_row)
                    + (col0 as isize + col as isize).wrapping_mul(gemm.out_n),
            );
            let slot = gemm.out.wrapping_add(offset).cast::<T>();
            let bias_off = gemm
                .bias_off
                .wrapping_add_signed(((col0 + col) as isize).wrapping_mul(gemm.bias_stride));

            // SAFETY: the microkernel initialized this C element in the exclusive
            // output. Bias addresses one initialized T. The add rounds separately.
            unsafe {
                let acc = slot.read();
                let bias = gemm.bias.wrapping_add(bias_off).cast::<T>().read();
                slot.write(acc + bias);
            }
        }
    }
}

#[cfg(test)]
mod tests;
