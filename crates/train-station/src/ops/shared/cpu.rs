//! Shared scalar elementwise loops and strided odometers for CPU kernels.

use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, ElementwiseSpec, IsaLane, LiveSpan, cap_workers,
    elementwise_candidates, serial_direct, signature_access, team_limit,
};
use crate::layout::Layout;

use super::span::{SpanClass, binary_span_class, unary_span_class};

#[derive(Clone, Copy)]
pub(crate) struct Offsets {
    pub left: usize,
    pub right: usize,
    pub out: usize,
}

pub(crate) struct StridedAxes<'a> {
    pub shape: &'a [usize],
    pub left_strides: &'a [isize],
    pub right_strides: &'a [isize],
    pub out_strides: &'a [isize],
    pub coords: &'a mut [usize],
}

#[derive(Clone, Copy)]
pub(crate) struct UnaryOffsets {
    pub input: usize,
    pub out: usize,
}

pub(crate) struct UnaryStridedAxes<'a> {
    pub shape: &'a [usize],
    pub input_strides: &'a [isize],
    pub out_strides: &'a [isize],
    pub coords: &'a mut [usize],
}

pub(crate) fn packed_elementwise(left: &Layout, right: &Layout, out: &Layout) -> bool {
    packed_widths(
        [left, right, out],
        [out.element_stride(), out.element_stride()],
    )
}

pub(crate) fn packed_widths(layouts: [&Layout; 3], widths: [usize; 2]) -> bool {
    let [left, right, out] = layouts;
    let [in_stride, out_stride] = widths;
    left.is_contiguous()
        && right.is_contiguous()
        && out.is_contiguous()
        && left.shape() == out.shape()
        && right.shape() == out.shape()
        && left.element_stride() == in_stride
        && right.element_stride() == in_stride
        && out.element_stride() == out_stride
}

pub(crate) fn packed_unary(input: &Layout, out: &Layout) -> bool {
    packed_unary_widths([input, out], [out.element_stride(), out.element_stride()])
}

pub(crate) fn packed_unary_widths(layouts: [&Layout; 2], widths: [usize; 2]) -> bool {
    let [input, out] = layouts;
    let [in_stride, out_stride] = widths;
    input.is_contiguous()
        && out.is_contiguous()
        && input.shape() == out.shape()
        && input.element_stride() == in_stride
        && out.element_stride() == out_stride
}

pub(crate) fn elementwise_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();
    let class = if signature.inputs.len() == 2 && signature.outputs.len() == 1 {
        binary_span_class(
            signature.inputs[0].layout,
            signature.inputs[1].layout,
            signature.outputs[0].layout,
        )
    } else {
        SpanClass::GeneralStrided
    };

    let limit = team_limit(query);
    elementwise_candidates(binary_spec(
        query,
        lane_for(isa, class),
        (live_span(class), limit),
    ))
}

pub(crate) fn unary_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    unary_configs_under(query, isa, team_limit(query))
}

/// Unary schedules whose teams stop at `limit` workers.
fn unary_configs_under(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    limit: u32,
) -> ConfigurationSet {
    let signature = query.signature();
    let class = if signature.inputs.len() == 1 && signature.outputs.len() == 1 {
        unary_span_class(signature.inputs[0].layout, signature.outputs[0].layout)
    } else {
        SpanClass::GeneralStrided
    };

    elementwise_candidates(binary_spec(
        query,
        lane_for(isa, class),
        (live_span(class), limit),
    ))
}

/// Half scans widen their carries in the kernel, including for packed storage.
pub(crate) fn scan_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();
    if let ([input], [output]) = (signature.inputs, signature.outputs)
        && output.layout.element_stride() == 2
        && packed_unary(input.layout, output.layout)
    {
        let span = (LiveSpan::Packed, cap_workers(query));
        return elementwise_candidates(binary_spec(query, isa, span));
    }

    unary_configs_under(query, isa, cap_workers(query))
}

fn lane_for(isa: IsaLane, class: SpanClass) -> IsaLane {
    if class.is_vector() {
        isa
    } else {
        IsaLane::Scalar
    }
}

fn live_span(class: SpanClass) -> LiveSpan {
    match class {
        SpanClass::PackedContiguous => LiveSpan::Packed,
        SpanClass::ScalarSplat => LiveSpan::ScalarSplat,
        SpanClass::RowBroadcast => LiveSpan::RowBroadcast,
        SpanClass::ContiguousInner => LiveSpan::ContiguousInner,
        SpanClass::GeneralStrided => LiveSpan::General,
    }
}

pub(crate) fn direct_serial(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    serial_direct(query, isa)
}

#[inline]
pub(crate) fn declared_isa(packed: bool, isa: IsaLane) -> IsaLane {
    if packed { isa } else { IsaLane::Scalar }
}

/// Integer classification is an output-only constant fill, not floating SIMD arithmetic.
pub(crate) fn classify_configs(query: ConfigurationQuery<'_>, isa: IsaLane) -> ConfigurationSet {
    let signature = query.signature();
    if signature.inputs[0].dtype != crate::F32_DTYPE.identity() {
        let output_only = crate::kernel::KernelSignature {
            inputs: &[],
            outputs: signature.outputs,
            numerics: signature.numerics,
        };

        let base = serial_direct(
            ConfigurationQuery::new(output_only, query.hardware(), 1),
            IsaLane::Scalar,
        );

        let bytes = signature.outputs[0].layout.numel() as u64;
        let mut result = ConfigurationSet::EMPTY;
        for configuration in base.as_slice() {
            result.push(
                configuration.with_work(crate::kernel::WorkFacts::analytical(
                    (0, bytes, bytes, bytes),
                    (1, 1, 1),
                    configuration.work().cache_known(),
                )),
            );
        }

        return result;
    }

    direct_serial(query, declared_isa(classify_packed(query), isa))
}

pub(crate) fn classify_packed(query: ConfigurationQuery<'_>) -> bool {
    let signature = query.signature();
    signature.inputs.len() == 1
        && signature.outputs.len() == 1
        && packed_unary_widths(
            [signature.inputs[0].layout, signature.outputs[0].layout],
            [signature.inputs[0].layout.element_stride(), 1],
        )
}

pub(crate) fn compare_packed(query: ConfigurationQuery<'_>) -> bool {
    let signature = query.signature();
    signature.inputs.len() == 2
        && signature.outputs.len() == 1
        && packed_widths(
            [
                signature.inputs[0].layout,
                signature.inputs[1].layout,
                signature.outputs[0].layout,
            ],
            [signature.inputs[0].layout.element_stride(), 1],
        )
}

pub(crate) fn elementwise_packed(query: ConfigurationQuery<'_>) -> bool {
    let signature = query.signature();
    signature.inputs.len() == 2
        && signature.outputs.len() == 1
        && packed_elementwise(
            signature.inputs[0].layout,
            signature.inputs[1].layout,
            signature.outputs[0].layout,
        )
}

pub(crate) fn unary_is_packed(query: ConfigurationQuery<'_>) -> bool {
    let signature = query.signature();
    signature.inputs.len() == 1
        && signature.outputs.len() == 1
        && packed_unary(signature.inputs[0].layout, signature.outputs[0].layout)
}

/// The elementwise spec of `query` over `span.0`, whose teams stop at `span.1` workers.
fn binary_spec(
    query: ConfigurationQuery<'_>,
    isa: IsaLane,
    span: (LiveSpan, u32),
) -> ElementwiseSpec {
    let (span, worker_limit) = span;
    let signature = query.signature();
    let (logical_bytes, cache_bytes, issued_bytes) = signature_access(signature);

    ElementwiseSpec {
        isa,
        span,
        numel: signature
            .outputs
            .first()
            .map(|spec| spec.layout.numel())
            .unwrap_or(0),
        worker_limit,
        flops_per_element: 1,
        logical_bytes,
        issued_bytes,
        cache_bytes,
        dtype_bytes: signature
            .outputs
            .first()
            .map(|spec| {
                // Half adapters compute in F32 lanes; traffic above still counts storage bytes.
                if spec.dtype == crate::F16_DTYPE.identity()
                    || spec.dtype == crate::BF16_DTYPE.identity()
                {
                    4
                } else {
                    spec.layout.element_stride().max(1) as u16
                }
            })
            .unwrap_or(4),
        proposal: query.proposal(),
    }
}

pub(crate) fn fill_input_strides(input: &Layout, out_shape: &[usize], dest: &mut [isize]) {
    let in_shape = input.shape();
    let in_strides = input.byte_strides();
    let leading = out_shape.len() - input.rank();

    for (index, slot) in dest.iter_mut().enumerate() {
        if index < leading {
            *slot = 0;
            continue;
        }

        let in_index = index - leading;
        if in_shape[in_index] == 1 && out_shape[index] != 1 {
            *slot = 0;
        } else {
            *slot = in_strides[in_index];
        }
    }
}

pub(crate) fn advance_offsets(offsets: &mut Offsets, walk: &mut StridedAxes<'_>) {
    for dim in (0..walk.shape.len()).rev() {
        if walk.coords[dim] < walk.shape[dim] - 1 {
            walk.coords[dim] += 1;
            offsets.left = offsets.left.wrapping_add_signed(walk.left_strides[dim]);
            offsets.right = offsets.right.wrapping_add_signed(walk.right_strides[dim]);
            offsets.out = offsets.out.wrapping_add_signed(walk.out_strides[dim]);
            return;
        }

        offsets.left = offsets
            .left
            .wrapping_sub((walk.left_strides[dim] as usize).wrapping_mul(walk.coords[dim]));
        offsets.right = offsets
            .right
            .wrapping_sub((walk.right_strides[dim] as usize).wrapping_mul(walk.coords[dim]));
        offsets.out = offsets
            .out
            .wrapping_sub((walk.out_strides[dim] as usize).wrapping_mul(walk.coords[dim]));

        walk.coords[dim] = 0;
    }
}

pub(crate) fn advance_unary_offsets(offsets: &mut UnaryOffsets, walk: &mut UnaryStridedAxes<'_>) {
    for dim in (0..walk.shape.len()).rev() {
        if walk.coords[dim] < walk.shape[dim] - 1 {
            walk.coords[dim] += 1;
            offsets.input = offsets.input.wrapping_add_signed(walk.input_strides[dim]);
            offsets.out = offsets.out.wrapping_add_signed(walk.out_strides[dim]);
            return;
        }

        offsets.input = offsets
            .input
            .wrapping_sub((walk.input_strides[dim] as usize).wrapping_mul(walk.coords[dim]));
        offsets.out = offsets
            .out
            .wrapping_sub((walk.out_strides[dim] as usize).wrapping_mul(walk.coords[dim]));

        walk.coords[dim] = 0;
    }
}

pub(crate) use super::cpu_run::{binary_cpu, unary_cpu};
