use std::cell::Cell;

use crate::dtype::{Bf16, F16, Half};
use crate::kernel::{
    ConfigurationQuery, Kernel, KernelCall, KernelInput, KernelOutput, KernelSignature,
    TailStrategy, Traversal,
};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::div::kernels::cpu::{
    DivCpuAvx2Kernel, DivCpuAvx512Kernel, DivCpuScalarKernel, DivCpuSseKernel,
};
use crate::ops::shared::lane_ops::LaneElement;
use crate::ops::shared::simd::Isa;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, CpuExecutionOptions, CpuThreading, Runtime};
use crate::{DispatchMode, IsaLane, Tensor};

thread_local! {
    static BODY_COUNTS: Cell<Option<[usize; 4]>> = const { Cell::new(None) };
}

pub(in super::super) fn note_body(width: usize) {
    BODY_COUNTS.with(|counts| {
        if let Some(mut active) = counts.get() {
            let slot = match width {
                1 => 0,
                4 => 1,
                8 => 2,
                16 => 3,
                _ => unreachable!("half Div register width"),
            };
            active[slot] += 1;
            counts.set(Some(active));
        }
    });
}

#[test]
fn packed_half_actual_body_and_exact_tail_spans() {
    probe::<F16, _>(DivCpuScalarKernel, None);
    probe::<Bf16, _>(DivCpuScalarKernel, None);

    for isa in [Isa::Sse, Isa::Avx2, Isa::Avx512] {
        if !isa.host_available() {
            continue;
        }
        match isa {
            Isa::Sse => {
                probe::<F16, _>(DivCpuSseKernel, Some(isa));
                probe::<Bf16, _>(DivCpuSseKernel, Some(isa));
            }
            Isa::Avx2 => {
                probe::<F16, _>(DivCpuAvx2Kernel, Some(isa));
                probe::<Bf16, _>(DivCpuAvx2Kernel, Some(isa));
            }
            Isa::Avx512 => {
                probe::<F16, _>(DivCpuAvx512Kernel, Some(isa));
                probe::<Bf16, _>(DivCpuAvx512Kernel, Some(isa));
            }
        }
    }
}

#[test]
fn ineligible_half_broadcast_and_strided_calls_execute_only_scalar_bodies() {
    fallback_probe::<F16>();
    fallback_probe::<Bf16>();
}

#[test]
fn rank_zero_half_div_reports_the_arithmetic_lanes_of_the_executed_body() {
    rank_zero_probe::<F16>(false);
    rank_zero_probe::<Bf16>(false);
}

#[test]
fn rank_zero_half_unary_reports_f32_arithmetic_and_half_storage_traffic() {
    rank_zero_probe::<F16>(true);
    rank_zero_probe::<Bf16>(true);
}

#[test]
fn half_automatic_elementwise_paths_keep_the_scalar_incumbent() {
    automatic_probe::<F16>();
    automatic_probe::<Bf16>();
}

fn automatic_probe<H: Half>() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .dispatch_trace_limit(8)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        for shape in [&[][..], &[1][..], &[0][..]] {
            let count = shape.iter().product::<usize>();
            let left = Tensor::from_iter(vec![H::narrow(6.0); count], shape).unwrap();
            let right = Tensor::from_iter(vec![H::narrow(3.0); count], shape).unwrap();
            runtime.clear_selected_paths();

            assert!(
                left.div(&right)
                    .unwrap()
                    .to_vec::<H>()
                    .unwrap()
                    .iter()
                    .all(|value| value.widen() == 2.0)
            );
            assert!(
                left.square()
                    .unwrap()
                    .to_vec::<H>()
                    .unwrap()
                    .iter()
                    .all(|value| value.widen() == 36.0)
            );

            let paths = runtime.selected_paths();
            assert_eq!(paths.len(), 2);
            for path in paths {
                assert_eq!(path.isa(), IsaLane::Scalar);
                assert_eq!(path.workers(), 1);
                assert!(!path.configuration().name().starts_with("half-packed-"));
            }
        }
    });
}

fn rank_zero_work<H: Half>(unary: bool, lane: IsaLane) {
    let bytes = if unary { 4 } else { 6 };
    let layout = Layout::from_shape(&[], 2).unwrap();
    let spec = TensorSpec::new(H::descriptor().identity(), &layout, CPU_DEVICE);
    let inputs = [spec, spec];
    let outputs = [spec];
    let query = ConfigurationQuery::new(
        KernelSignature {
            inputs: &inputs[..if unary { 1 } else { 2 }],
            outputs: &outputs,
            numerics: Numerics::STRICT,
        },
        None,
        1,
    );

    let configurations = if unary {
        crate::ops::shared::cpu::unary_configs(query, lane)
    } else {
        crate::ops::shared::cpu::elementwise_configs(query, lane)
    };

    assert!(!configurations.as_slice().is_empty());
    for configuration in configurations.as_slice() {
        assert_eq!(configuration.work().dtype_bytes(), 4);
        assert_eq!(configuration.work().lane_width() as usize, lane.width());
        assert_eq!(configuration.work().useful_lanes(), 1);
        assert_eq!(configuration.work().logical_bytes(), bytes);
        assert_eq!(configuration.work().issued_bytes(), bytes);
    }
}

fn rank_zero_probe<H: Half>(unary: bool) {
    for (tier, isa, lane) in [
        ("scalar", None, IsaLane::Scalar),
        ("sse", Some(Isa::Sse), IsaLane::Sse),
        ("avx2", Some(Isa::Avx2), IsaLane::Avx2),
        ("avx512", Some(Isa::Avx512), IsaLane::Avx512),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }

        rank_zero_work::<H>(unary, lane);
        let kernel = format!("{}_cpu_{tier}", if unary { "square" } else { "div" });

        for (schedule, tail) in [
            ("serial-scalar-cleanup", TailStrategy::ScalarCleanup),
            ("serial-masked-edge", TailStrategy::MaskedEdge),
        ] {
            if tail == TailStrategy::MaskedEdge && !matches!(isa, Some(Isa::Avx2 | Isa::Avx512)) {
                continue;
            }

            let runtime = Runtime::builder()
                .cpu_features(crate::runtime::CpuFeatures::ALL)
                .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
                .dispatch_mode(DispatchMode::force_schedule(
                    (&kernel, "1.0.0"),
                    (schedule, 1),
                ))
                .dispatch_trace_limit(8)
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap();

            runtime.enter(|| {
                let left = Tensor::from_iter([H::narrow(6.0)], &[]).unwrap();
                let right = Tensor::from_iter([H::narrow(3.0)], &[]).unwrap();

                BODY_COUNTS.with(|counts| counts.set(Some([0; 4])));
                let output = if unary {
                    left.square().unwrap()
                } else {
                    left.div(&right).unwrap()
                };

                assert!(output.shape().is_empty());
                assert_eq!(
                    output.to_vec::<H>().unwrap()[0].widen().to_bits(),
                    if unary { 36.0_f32 } else { 2.0_f32 }.to_bits()
                );

                let counts = BODY_COUNTS.with(|counts| counts.take().unwrap());
                if !unary {
                    let mut expected = [0; 4];
                    let slot = match (tail, lane) {
                        (TailStrategy::MaskedEdge, IsaLane::Avx2) => 2,
                        (TailStrategy::MaskedEdge, IsaLane::Avx512) => 3,
                        _ => 0,
                    };
                    expected[slot] = 1;
                    assert_eq!(counts, expected, "{kernel}/{schedule}");
                }

                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].name, kernel);
                assert_eq!(paths[0].isa(), lane);
                assert_eq!(paths[0].workers(), 1);
                assert_eq!(paths[0].tail(), tail);
                assert_eq!(paths[0].configuration().name(), schedule);
                assert_eq!(paths[0].logical_bytes(), if unary { 4 } else { 6 });
                assert_eq!(
                    paths[0].tile_n() as usize,
                    lane.width(),
                    "{kernel}/{schedule}"
                );
            });
        }
    }
}

fn fallback_probe<H: Half>() {
    for (kernel, isa) in [
        ("div_cpu_scalar", None),
        ("div_cpu_sse", Some(Isa::Sse)),
        ("div_cpu_avx2", Some(Isa::Avx2)),
        ("div_cpu_avx512", Some(Isa::Avx512)),
    ] {
        if !Isa::optional_available(isa) {
            continue;
        }

        let runtime = Runtime::builder()
            .cpu_features(crate::runtime::CpuFeatures::ALL)
            .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
            .dispatch_mode(DispatchMode::force(kernel, "1.0.0"))
            .dispatch_trace_limit(8)
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();

        runtime.enter(|| {
            let left = Tensor::from_slice(&[H::narrow(6.0); 15])
                .unwrap()
                .reshape(&[3, 5])
                .unwrap();
            let packed = Tensor::from_slice(&[H::narrow(3.0); 15])
                .unwrap()
                .reshape(&[3, 5])
                .unwrap();
            let row = Tensor::from_slice(&[H::narrow(3.0); 5]).unwrap();
            let scalar = Tensor::from_slice(&[H::narrow(3.0)]).unwrap();

            for (left, right) in [
                (left.clone(), packed.clone()),
                (left.clone(), row),
                (left.clone(), scalar),
                (
                    left.transpose(0, 1).unwrap(),
                    packed.transpose(0, 1).unwrap(),
                ),
            ] {
                runtime.clear_selected_paths();
                BODY_COUNTS.with(|counts| counts.set(Some([0; 4])));
                let result = left.div(&right).unwrap().to_vec::<H>().unwrap();

                assert_eq!(
                    BODY_COUNTS.with(|counts| counts.take().unwrap()),
                    [15, 0, 0, 0]
                );
                assert!(result.iter().all(|value| value.widen() == 2.0));

                let paths = runtime.selected_paths();
                assert_eq!(paths.len(), 1);
                assert_eq!(paths[0].isa(), IsaLane::Scalar);
                assert_eq!(paths[0].workers(), 1);
                assert_eq!(paths[0].configuration().name(), "strided-direct-serial");
            }
        });
    }
}

fn probe<H: Half + LaneElement, K: Kernel<Attributes = ()>>(kernel: K, isa: Option<Isa>) {
    let width = isa.map_or(1, Isa::width);

    for count in [0, 1, width - 1, width, width + 1, 2047, 2048, 2049] {
        for offset in [0, 1] {
            let layout = Layout::with_offset_strides(&[count], offset * 2, &[2], 2).unwrap();
            let output_layout = Layout::from_shape(&[count], 2).unwrap();
            let spec = TensorSpec::new(H::descriptor().identity(), &layout, CPU_DEVICE);
            let inputs = [spec, spec];
            let outputs = [TensorSpec::new(
                H::descriptor().identity(),
                &output_layout,
                CPU_DEVICE,
            )];
            let signature = KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            };

            assert!(kernel.supports(&(), signature));
            let configurations =
                kernel.configurations(&(), ConfigurationQuery::new(signature, None, 1));

            let mut executed = 0;
            for &configuration in configurations.as_slice() {
                let packed = configuration.identity().name().starts_with("half-packed-");
                if packed != (count != 0) {
                    continue;
                }
                if count != 0 {
                    assert!(configuration.force_only());
                    assert_eq!(configuration.traversal(), Traversal::PackedElementwise);
                    assert_eq!(configuration.tile_n() as usize, width);
                    assert_eq!(configuration.work().lane_width() as usize, width);
                    assert_eq!(configuration.work().dtype_bytes(), 4);
                    assert_eq!(configuration.work().logical_bytes(), count as u64 * 6);
                }
                exercise::<H, K>(
                    &kernel,
                    (&layout, &output_layout, configuration),
                    (count, offset),
                );
                executed += 1;
            }

            assert!(executed > 0);
        }
    }
}

fn exercise<H: Half + LaneElement, K: Kernel<Attributes = ()>>(
    kernel: &K,
    geometry: (&Layout, &Layout, crate::kernel::KernelConfiguration),
    extent: (usize, usize),
) {
    let (layout, output_layout, configuration) = geometry;
    let (count, offset) = extent;

    let values = [
        1.0,
        -0.0,
        f32::INFINITY,
        f32::NAN,
        0.1,
        -3.0,
        65504.0,
        f32::from_bits(0x10000),
    ];

    // Boxed inputs end at the logical tail: no initialized or padded lanes follow it.
    let left: Box<[H]> = (0..count + offset)
        .map(|index| H::narrow(values[index % values.len()]))
        .collect();
    let right: Box<[H]> = (0..count + offset)
        .map(|index| H::narrow(values[(index + 3) % values.len()]))
        .collect();

    let sentinel = H::narrow(-17.0);
    let mut output = vec![sentinel; count + 2];
    let spec = TensorSpec::new(H::descriptor().identity(), layout, CPU_DEVICE);
    let output_spec = TensorSpec::new(H::descriptor().identity(), output_layout, CPU_DEVICE);

    // SAFETY: boxed native inputs cover exactly the checked span and live through the call.
    let inputs = unsafe {
        [
            KernelInput::new(spec, left.as_ptr().cast(), left.len() * 2),
            KernelInput::new(spec, right.as_ptr().cast(), right.len() * 2),
        ]
    };

    // Fresh output has zero layout offset; the surrounding allocation retains both canaries.
    let output_values = &mut output[1..count + 1];
    // SAFETY: this exclusive native half slice covers the complete zero-offset output layout.
    let mut outputs =
        [unsafe { KernelOutput::new(output_spec, output_values.as_mut_ptr().cast(), count * 2) }];
    let call =
        KernelCall::new(&inputs, &mut outputs, Numerics::STRICT).with_configuration(configuration);

    BODY_COUNTS.with(|counts| counts.set(Some([0; 4])));
    kernel.run(&(), call).unwrap().wait().unwrap();
    let actual_counts = BODY_COUNTS.with(|counts| counts.take().unwrap());

    let width = configuration.isa().width();
    let mut expected_counts = [0; 4];
    let slot = match width {
        1 => 0,
        4 => 1,
        8 => 2,
        16 => 3,
        _ => unreachable!(),
    };
    expected_counts[slot] = count / width;

    if configuration.tail() == TailStrategy::MaskedEdge && width > 1 && !count.is_multiple_of(width)
    {
        expected_counts[slot] += 1;
    } else {
        expected_counts[0] += count % width;
    }

    assert_eq!(
        actual_counts,
        expected_counts,
        "{} count={count} offset={offset}",
        configuration.identity().name()
    );

    for index in 0..count {
        let expected =
            H::narrow(left[index + offset].widen() / right[index + offset].widen()).widen();
        let actual = output[index + 1].widen();
        assert!(actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()));
    }

    assert!(
        output[..1]
            .iter()
            .chain(&output[count + 1..])
            .all(|value| value.widen().to_bits() == sentinel.widen().to_bits())
    );
}
