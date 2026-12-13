//! Live-span classification, cursors, and kernel identity.

use crate::execution::Value;
use crate::kernel::{DispatchMode, FallbackReason, IsaLane};
use crate::layout::{Layout, SliceRange};
use crate::ops::shared::canonical::logical_offset;
use crate::ops::shared::simd::CpuFeatures;
use crate::ops::shared::span::{LayoutWalk, SpanClass, binary_span_class, unary_span_class};
use crate::runtime::{BuiltinCpuProvider, Runtime};
use crate::tensor::Tensor;

fn axes(shape: &[usize], offset: usize, strides: &[isize]) -> Layout {
    Layout::with_offset_strides(shape, offset, strides, 4).unwrap()
}

fn row_major(shape: &[usize]) -> Layout {
    Layout::from_shape(shape, 4).unwrap()
}

fn assert_class(class: SpanClass, layouts: (&Layout, &Layout, &Layout)) {
    let (left, right, out) = layouts;
    assert_eq!(binary_span_class(left, right, out), class);
}

#[test]
fn classifies_packed_splat_row_inner_and_scalar_fallback() {
    let out8 = row_major(&[8]);
    let left8 = row_major(&[8]);
    assert_class(
        SpanClass::PackedContiguous,
        (&left8, &row_major(&[8]), &out8),
    );
    assert_class(
        SpanClass::ScalarSplat,
        (&left8, &axes(&[1], 0, &[4]), &out8),
    );
    assert_class(
        SpanClass::RowBroadcast,
        (&row_major(&[4, 8]), &row_major(&[8]), &row_major(&[4, 8])),
    );
    assert_class(
        SpanClass::ContiguousInner,
        (
            &row_major(&[4, 8]),
            &axes(&[4, 1], 0, &[4, 4]),
            &row_major(&[4, 8]),
        ),
    );
    assert_class(
        SpanClass::ContiguousInner,
        (
            &row_major(&[2, 1, 4]),
            &row_major(&[1, 3, 1]),
            &row_major(&[2, 3, 4]),
        ),
    );
    assert_class(
        SpanClass::ContiguousInner,
        (
            &axes(&[2, 4, 8], 0, &[32, 128, 4]),
            &row_major(&[2, 4, 8]),
            &row_major(&[2, 4, 8]),
        ),
    );
    assert_class(
        SpanClass::GeneralStrided,
        (&axes(&[8], 28, &[-4]), &row_major(&[8]), &out8),
    );
    assert_class(
        SpanClass::PackedContiguous,
        (&row_major(&[0, 4]), &row_major(&[4]), &row_major(&[0, 4])),
    );
    assert_class(
        SpanClass::ScalarSplat,
        (&axes(&[8], 16, &[4]), &axes(&[1], 4, &[4]), &out8),
    );

    let high_out = row_major(&[2, 2, 1, 1, 1, 1, 1, 1, 4]);
    let high_in = axes(
        &[2, 2, 1, 1, 1, 1, 1, 1, 4],
        0,
        &[48, 16, 16, 16, 16, 16, 16, 16, 4],
    );
    assert_class(SpanClass::ContiguousInner, (&high_in, &high_out, &high_out));
    assert_eq!(
        unary_span_class(&axes(&[4, 8], 4, &[64, 4]), &row_major(&[4, 8])),
        SpanClass::ContiguousInner
    );
}

#[test]
fn cursor_matches_logical_offset_including_edges() {
    let layouts = [
        axes(&[6], 20, &[-4]),
        axes(&[4, 8], 0, &[0, 4]),
        axes(&[3, 5], 8, &[64, 4]),
        axes(
            &[2, 2, 1, 1, 1, 1, 1, 1, 3],
            4,
            &[36, 12, 12, 12, 12, 12, 12, 12, 4],
        ),
        row_major(&[9]),
    ];

    for layout in layouts {
        let mut cursor = LayoutWalk::prepare(&layout);
        let mut previous = None;

        for index in 0..layout.numel() {
            if index == 0 || index == 1024 || index + 1 == layout.numel() || index % 17 == 0 {
                cursor.seek(index);
            }

            assert_eq!(
                cursor.offset(),
                logical_offset(&layout, index),
                "index {index}"
            );

            if let Some(prior) = previous {
                assert_ne!(index, prior);
            }

            previous = Some(index);
            cursor.advance();
        }
    }
}

pub(in super::super) fn runtime_forced(kernel: &str, schedule: &str, workers: u32) -> Runtime {
    let version = "1.0.0";

    let identity = (kernel, version);

    Runtime::builder()
        .dispatch_trace_limit(4)
        .dispatch_mode(DispatchMode::force_schedule(identity, (schedule, workers)))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn host_widest() -> Option<(&'static str, &'static str, usize)> {
    let features = CpuFeatures::detect();
    if features.avx2() {
        Some(("add_cpu_avx2", "serial-row-scalar-cleanup", 8))
    } else if features.sse2() {
        Some(("add_cpu_sse", "serial-row-scalar-cleanup", 4))
    } else {
        None
    }
}

#[test]
fn row_and_splat_match_scalar_reference_around_vector_width() {
    let Some((kernel, schedule, width)) = host_widest() else {
        return;
    };

    for length in [width - 1, width, width + 1] {
        let runtime = runtime_forced(kernel, schedule, 1);
        runtime.enter(|| {
            let left: Vec<f32> = (0..length).map(|index| index as f32 + 1.0).collect();
            let row: Vec<f32> = (0..length)
                .map(|index| (index as f32 + 1.0) * 0.5)
                .collect();

            let matrix = Tensor::from_iter(left.repeat(2), &[2, length]).unwrap();
            let vector = Tensor::from_slice(&row).unwrap();
            let out = matrix.add(&vector).unwrap();
            let got = out.to_vec::<f32>().unwrap();

            let mut expect = Vec::new();
            for _ in 0..2 {
                for (lhs, rhs) in left.iter().zip(&row) {
                    expect.push(lhs + rhs);
                }
            }

            assert_eq!(got, expect);
        });

        let path = runtime.selected_paths()[0];
        assert_eq!(path.configuration().name(), schedule);
        assert_ne!(path.isa(), IsaLane::Scalar);
        assert_eq!(path.workers(), 1);
        assert_eq!(path.fallback(), FallbackReason::Force);
    }

    let runtime = runtime_forced("add_cpu_sse", "serial-row-scalar-cleanup", 1);
    runtime.enter(|| {
        for length in [3usize, 4, 5] {
            let left: Vec<f32> = (0..length).map(|index| index as f32 + 1.0).collect();
            let row: Vec<f32> = (0..length).map(|index| index as f32 + 2.0).collect();
            let out = Tensor::from_iter(left.repeat(2), &[2, length])
                .unwrap()
                .add(&Tensor::from_slice(&row).unwrap())
                .unwrap();

            assert_eq!(out.to_vec::<f32>().unwrap().len(), length * 2);
        }
    });

    assert_eq!(runtime.selected_paths()[0].isa(), IsaLane::Sse);

    if CpuFeatures::detect().avx2() {
        let runtime = runtime_forced("mul_cpu_avx2", "serial-splat-scalar-cleanup", 1);

        runtime.enter(|| {
            let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];

            let out = Tensor::from_slice(&values)
                .unwrap()
                .mul(&Tensor::scalar(3.0f32).unwrap())
                .unwrap();

            assert_eq!(
                out.to_vec::<f32>().unwrap(),
                values.iter().map(|value| value * 3.0).collect::<Vec<_>>()
            );
        });

        assert_eq!(
            runtime.selected_paths()[0].configuration().name(),
            "serial-splat-scalar-cleanup"
        );
        assert_eq!(runtime.selected_paths()[0].isa(), IsaLane::Avx2);
    }
}

#[test]
fn negative_stride_stays_on_the_scalar_kernel() {
    let layout = axes(&[8], 28, &[-4]);

    let runtime = Runtime::builder()
        .dispatch_trace_limit(4)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let storage = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let reversed = Tensor::from_value(Value::alias_layout(storage.value(), layout));
        let out = reversed.add(&Tensor::scalar(1.0f32).unwrap()).unwrap();

        assert_eq!(
            out.to_vec::<f32>().unwrap(),
            vec![9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
        );
    });

    let path = runtime.selected_paths()[0];
    assert_eq!(path.name, "add_cpu_scalar");
    assert_eq!(path.configuration().name(), "strided-direct-serial");
    assert_eq!(path.isa(), IsaLane::Scalar);
}

#[test]
fn signed_div_pilot_requires_forward_inner_inputs_and_packed_output() {
    use crate::ops::shared::span::div_signed_outer_plan;

    let out = row_major(&[3, 17]);
    let reversed = axes(&[3, 17], 148, &[-68, 4]);
    let row = row_major(&[17]);
    let plan = div_signed_outer_plan(&reversed, &row, &out).unwrap();
    assert_eq!(plan.class, SpanClass::RowBroadcast);
    assert_eq!(plan.inner, 17);
    assert_eq!(plan.outer_stride(0, 0), -68);
    assert_class(SpanClass::GeneralStrided, (&reversed, &row, &out));

    let column = axes(&[3, 1], 12, &[-4, 4]);
    let plan = div_signed_outer_plan(&reversed, &column, &out).unwrap();
    assert_eq!(plan.inner_stride, [4, 0, 4]);
    assert!(div_signed_outer_plan(&reversed, &axes(&[17], 64, &[-4]), &out).is_none());
    assert!(div_signed_outer_plan(&axes(&[3, 17], 0, &[136, 8]), &row, &out).is_none());
    assert!(div_signed_outer_plan(&reversed, &row, &reversed).is_none());
    let wide = Layout::from_shape(&[3, 17], 8).unwrap();
    assert!(div_signed_outer_plan(&wide, &wide, &wide).is_none());
    let half = Layout::from_shape(&[3, 17], 2).unwrap();
    assert!(div_signed_outer_plan(&half, &half, &half).is_none());
}

#[test]
fn div_by_zero_is_infinite_in_the_lane_and_the_scalar_tail() {
    let features = CpuFeatures::detect();
    if !features.avx2() {
        return;
    }

    let lane = Tensor::from_slice(&[1.0f32; 8]).unwrap();
    let mut right = [1.0f32; 8];
    right[7] = 0.0;

    // A zero divisor is the IEEE quotient, not a failure.
    let quotient = lane
        .div(&Tensor::from_slice(&right).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(quotient, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f32::INFINITY]);

    let tail = Tensor::from_slice(&[1.0f32; 9]).unwrap();
    let mut right = [1.0f32; 9];
    right[8] = 0.0;

    let quotient = tail
        .div(&Tensor::from_slice(&right).unwrap())
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(quotient[8], f32::INFINITY);
    assert_eq!(quotient[..8], [1.0; 8]);
}

/// `1 / divisors` through the live splat path of the forced kernel.
pub(in super::super) fn splat_div(runtime: &Runtime, divisors: &[f32]) -> Vec<f32> {
    runtime.enter(|| {
        let numerator = Tensor::scalar(1.0f32).unwrap();
        let denominator = Tensor::from_slice(divisors).unwrap();
        numerator
            .div(&denominator)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

pub(in super::super) fn assert_live_div_path(runtime: &Runtime, expected: (IsaLane, &str, u32)) {
    let (isa, schedule, workers) = expected;
    let path = runtime.selected_paths()[0];
    assert_eq!(path.isa(), isa);
    assert_eq!(path.configuration().name(), schedule);
    assert_ne!(schedule, "strided-direct-serial");
    assert_eq!(path.workers(), workers);
}

#[test]
fn live_splat_div_by_zero_is_infinite_in_the_lane_and_the_tail() {
    let features = CpuFeatures::detect();
    let (kernel, width, isa) = if features.avx2() {
        ("div_cpu_avx2", 8usize, IsaLane::Avx2)
    } else if features.sse2() {
        ("div_cpu_sse", 4usize, IsaLane::Sse)
    } else {
        return;
    };

    let lane = width / 2;
    let mut divisors = vec![1.0f32; width];
    divisors[lane] = 0.0;
    let runtime = runtime_forced(kernel, "serial-splat-scalar-cleanup", 1);
    let quotient = splat_div(&runtime, &divisors);

    assert_eq!(quotient[lane], f32::INFINITY);
    assert_eq!(
        quotient.iter().filter(|value| value.is_infinite()).count(),
        1
    );
    assert_live_div_path(&runtime, (isa, "serial-splat-scalar-cleanup", 1));

    let tail = width;
    let mut divisors = vec![1.0f32; width + 1];
    divisors[tail] = 0.0;
    let runtime = runtime_forced(kernel, "serial-splat-scalar-cleanup", 1);
    let quotient = splat_div(&runtime, &divisors);

    assert_eq!(quotient[tail], f32::INFINITY);
    assert_eq!(
        quotient.iter().filter(|value| value.is_infinite()).count(),
        1
    );
    assert_live_div_path(&runtime, (isa, "serial-splat-scalar-cleanup", 1));
}

#[test]
fn live_spans_do_not_checkout_an_expanded_input() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let matrix = Tensor::from_iter((0..32).map(|index| index as f32 + 1.0), &[8, 4]).unwrap();
        let row = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
        let before = runtime.memory_stats().requested_live_bytes();
        let out = matrix.add(&row).unwrap();
        let _ = out.to_vec::<f32>().unwrap();
        let after = runtime.memory_stats().requested_live_bytes();
        let delta = after - before;
        let output_bytes = out.numel() * 4;

        assert_eq!(delta, output_bytes);

        let parent = Tensor::from_iter((0..64).map(|index| index as f32), &[4, 16]).unwrap();
        let sliced = parent.slice(1, SliceRange::new(1, 9)).unwrap();
        let before = runtime.memory_stats().requested_live_bytes();
        let squared = sliced.square().unwrap();
        let _ = squared.to_vec::<f32>().unwrap();
        let after = runtime.memory_stats().requested_live_bytes();

        assert_eq!(after - before, squared.numel() * 4);
    });
}

#[test]
fn strided_sum_bits_match_the_packed_logical_values() {
    let parent = Tensor::from_iter((0..32).map(|index| index as f32 + 0.25), &[4, 8]).unwrap();
    let sliced = parent.slice(1, SliceRange::new(1, 6)).unwrap();
    let logical = sliced.to_vec::<f32>().unwrap();
    let packed = Tensor::from_slice(&logical).unwrap();

    let sliced_bits = sliced.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits();
    let packed_bits = packed.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits();

    assert_eq!(sliced_bits, packed_bits);

    let row = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 4.0]).unwrap();
    let expanded = row.expand(&[5, 4]).unwrap();
    let flat = expanded.to_vec::<f32>().unwrap();
    let expanded_bits = expanded.sum().unwrap().to_vec::<f32>().unwrap()[0].to_bits();
    let flat_bits = Tensor::from_slice(&flat)
        .unwrap()
        .sum()
        .unwrap()
        .to_vec::<f32>()
        .unwrap()[0]
        .to_bits();

    assert_eq!(expanded_bits, flat_bits);
}

#[test]
fn repeated_row_issues_the_unique_span() {
    let repeated = axes(&[4, 8], 0, &[0, 4]);
    let (logical, cache, issued) = crate::kernel::layout_access(&repeated, 32);
    assert_eq!(logical, 128);
    assert_eq!(issued, 32);
    assert!(cache <= issued);
}

#[test]
fn scalar_sse_and_avx2_div_and_exp_bits_match_including_a_tail() {
    use crate::ops::shared::simd::Isa;

    if !Isa::Avx2.host_available() || !Isa::Sse.host_available() {
        return;
    }

    let values = [
        -0.0f32,
        0.0,
        1.0,
        -1.0,
        0.5,
        2.0,
        -4.0,
        1.0e-20,
        1.0e20,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        3.5,
        -8.25,
        64.0,
        0.1,
    ];

    assert_ne!(values.len() % 8, 0);
    let ones = [1.0f32; 15];
    let div_avx2 = forced_div((&values, &ones), ("div_cpu_avx2", "serial-masked-edge"));
    let exp_avx2 = forced_exp(&values, ("exp_cpu_avx2", "serial-masked-edge"));

    assert_eq!(div_avx2[0], (-0.0f32).to_bits());

    for kernel in [
        ("div_cpu_scalar", "serial-scalar-cleanup"),
        ("div_cpu_sse", "serial-scalar-cleanup"),
        ("div_cpu_avx2", "serial-scalar-cleanup"),
    ] {
        assert_eq!(
            forced_div((&values, &ones), kernel),
            div_avx2,
            "{}",
            kernel.0
        );
    }

    for kernel in [
        ("exp_cpu_scalar", "serial-scalar-cleanup"),
        ("exp_cpu_sse", "serial-scalar-cleanup"),
        ("exp_cpu_avx2", "serial-scalar-cleanup"),
    ] {
        assert_eq!(forced_exp(&values, kernel), exp_avx2, "{}", kernel.0);
    }
}

fn forced_div(values: (&[f32], &[f32]), kernel: (&str, &str)) -> Vec<u32> {
    let (left, right) = values;
    forced_bits(("1.0.0", kernel), || {
        Tensor::from_slice(left)
            .unwrap()
            .div(&Tensor::from_slice(right).unwrap())
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

fn forced_exp(values: &[f32], kernel: (&str, &str)) -> Vec<u32> {
    forced_bits(("1.0.0", kernel), || {
        Tensor::from_slice(values)
            .unwrap()
            .exp()
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    })
}

fn forced_bits(kernel: (&str, (&str, &str)), body: impl FnOnce() -> Vec<f32>) -> Vec<u32> {
    let (version, (identity, schedule)) = kernel;

    let runtime = Runtime::builder()
        .dispatch_mode(DispatchMode::force_schedule(
            (identity, version),
            (schedule, 1),
        ))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| body().into_iter().map(|value| value.to_bits()).collect())
}
