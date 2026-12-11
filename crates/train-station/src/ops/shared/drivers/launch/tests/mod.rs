use std::sync::atomic::{AtomicUsize, Ordering};

use crate::dtype::F32_DTYPE;
use crate::execution::Value;
use crate::kernel::{
    ConfigurationIdentity, ConfigurationParts, IsaLane, KernelCall, KernelConfiguration,
    KernelInput, KernelOutput, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts, partition_contiguous,
};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::div::DivBody;
use crate::ops::shared::bodies::BinaryBody;
use crate::ops::shared::drivers::launch::run_binary_live;
use crate::ops::shared::drivers::live::LiveDispatch;
use crate::ops::shared::lanes::Lanes;
use crate::ops::shared::simd::Isa;
use crate::ops::shared::span::tests as preparation_probe;
use crate::ops::shared::span::{SpanClass, div_signed_outer_plan};
use crate::ops::shared::tests::span_tests::runtime_forced;
use crate::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuExecutor, CpuThreading};
use crate::tensor::Tensor;

static DIV_ELEMENTS: AtomicUsize = AtomicUsize::new(0);
static DIV_VECTORS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct CountedDiv;

impl BinaryBody for CountedDiv {
    #[inline(always)]
    fn apply<L: Lanes>(self, left: L, right: L) -> L {
        DIV_ELEMENTS.fetch_add(L::WIDTH, Ordering::Relaxed);
        if L::WIDTH > 1 {
            DIV_VECTORS.fetch_add(1, Ordering::Relaxed);
        }
        DivBody.apply(left, right)
    }
}

fn div_signed_outer_configuration(
    isa: Option<Isa>,
    workers: usize,
    class: SpanClass,
) -> KernelConfiguration {
    let lane = crate::ops::shared::drivers::run::isa_lane(isa);
    let width = lane.lanes(4) as u16;

    KernelConfiguration::try_new(ConfigurationParts {
        identity: ConfigurationIdentity::new("div-signed-outer", "1.0.0"),
        resources: ResourceRequirements::new(workers as u32),
        isa: lane,
        tail: TailStrategy::ScalarCleanup,
        packing: PackingChoice::Direct,
        traversal: match class {
            SpanClass::RowBroadcast => Traversal::RowBroadcast,
            SpanClass::ContiguousInner => Traversal::ContiguousInner,
            _ => unreachable!("signed Div fixture requires outer rows"),
        },
        replay: false,
        tiles: (0, width, 0),
        mr: 0,
        nr: 0,
        partition: PartitionMode::Static,
        work: WorkFacts::analytical((0, 0, 0, 0), (4, width, width), false),
    })
    .unwrap()
}

fn eager_div_bits(values: (&[f32], &[f32]), layouts: (&Layout, &Layout)) -> Vec<u32> {
    let (left, right) = values;
    let (left_layout, right_layout) = layouts;

    let incumbent = runtime_forced("div_cpu_scalar", "strided-direct-serial", 1);
    incumbent.enter(|| {
        let left_storage = Tensor::from_slice(left).unwrap();
        let right_storage = Tensor::from_slice(right).unwrap();
        let numerator = Tensor::from_value(Value::alias_layout(
            left_storage.value(),
            left_layout.clone(),
        ));
        let denominator = Tensor::from_value(Value::alias_layout(
            right_storage.value(),
            right_layout.clone(),
        ));

        let before = incumbent.memory_stats().requested_live_bytes();
        let output = numerator.div(&denominator).unwrap();
        let values = output.to_vec::<f32>().unwrap();

        assert_eq!(
            incumbent.memory_stats().requested_live_bytes() - before,
            left_layout.numel() * 4
        );

        values.into_iter().map(f32::to_bits).collect()
    })
}

// This exercises a capability, not an automatic dispatch choice.
// Arithmetic: one division and 12 logical bytes per result, no staging.
// Tiny rows and reduced grants can fail to repay cursor/team setup.
fn check_signed_div_case(executor: &CpuExecutor, isa: Option<Isa>, shape: (usize, usize, bool)) {
    let (rows, columns, column_divisor) = shape;
    let count = rows * columns;

    let mut left = vec![-999.0f32; 3];
    left.extend((0..count).map(|index| match index % columns {
        0 => f32::from_bits(0x7fc0_1234),
        1 => -0.0,
        _ => (index + 1) as f32,
    }));

    let mut right = vec![-999.0f32];
    let divisor_count = if column_divisor { rows } else { columns };
    right.extend((0..divisor_count).map(|column| {
        if column_divisor {
            2.0
        } else {
            match column {
                2 => 0.0,
                3 => -0.0,
                _ => 2.0,
            }
        }
    }));

    let left_layout = Layout::with_offset_strides(
        &[rows, columns],
        (3 + (rows - 1) * columns) * 4,
        &[-(columns as isize * 4), 4],
        4,
    )
    .unwrap();

    let right_layout = if column_divisor {
        Layout::with_offset_strides(&[rows, 1], rows * 4, &[-4, 4], 4).unwrap()
    } else {
        Layout::with_offset_strides(&[columns], 4, &[4], 4).unwrap()
    };

    let output_layout =
        Layout::with_offset_strides(&[rows, columns], 4, &[columns as isize * 4, 4], 4).unwrap();
    let expected = eager_div_bits((&left, &right), (&left_layout, &right_layout));

    assert_eq!(expected[0], 0x7fc0_1234);
    assert_eq!(expected[1], (-0.0f32).to_bits());

    if !column_divisor {
        assert_eq!(expected[2], f32::INFINITY.to_bits());
    }
    if !column_divisor && columns > 3 {
        assert_eq!(expected[3], f32::NEG_INFINITY.to_bits());
    }

    // SAFETY: the initialized vectors cover each validated offset/signed
    // layout and stay alive through the launcher's joined worker accesses.
    let inputs = unsafe {
        [
            KernelInput::new(
                TensorSpec::new(F32_DTYPE.identity(), &left_layout, CPU_DEVICE),
                left.as_ptr().cast(),
                left.len() * 4,
            ),
            KernelInput::new(
                TensorSpec::new(F32_DTYPE.identity(), &right_layout, CPU_DEVICE),
                right.as_ptr().cast(),
                right.len() * 4,
            ),
        ]
    };
    assert_eq!(
        run_signed_div_case_for_isa(executor, isa, (inputs, &output_layout)),
        expected
    );
}

fn run_signed_div_case_for_isa(
    executor: &CpuExecutor,
    isa: Option<Isa>,
    geometry: ([KernelInput<'_>; 2], &Layout),
) -> Vec<u32> {
    let (inputs, output_layout) = geometry;
    let count = output_layout.numel();
    let columns = output_layout.shape()[1];
    let plan = div_signed_outer_plan(
        inputs[0].spec().layout,
        inputs[1].spec().layout,
        output_layout,
    )
    .unwrap();

    executor
        .scoped(4, |grant| {
            let workers = grant.team_size();
            let expected_workers = if executor.options().threading().permits_library_helpers() {
                // The process budget can hold fewer workers than the executor (three cores).
                executor
                    .worker_capacity()
                    .min(CpuExecutor::process_capacity())
                    .min(4)
            } else {
                1
            };

            assert_eq!(workers, expected_workers);
            assert!(workers <= executor.client_worker_limit(crate::runtime::ClientId::HOME));
            if workers > 1 && output_layout.shape()[0] == 7 {
                assert!((1..workers).any(|rank| {
                    !partition_contiguous(count, rank, workers)
                        .0
                        .is_multiple_of(columns)
                }));
            }

            let sentinel = f32::from_bits(0x4f12_3456);
            let mut output = vec![sentinel; count + 2];

            // SAFETY: the fresh vector is exclusive and covers the packed
            // output window, with one untouched canary on either side.
            let mut outputs = unsafe {
                [KernelOutput::new(
                    TensorSpec::new(F32_DTYPE.identity(), output_layout, CPU_DEVICE),
                    output.as_mut_ptr().cast(),
                    output.len() * 4,
                )]
            };

            let mut call = KernelCall::new(&inputs, &mut outputs, Numerics::STRICT)
                .with_grant(grant)
                .with_configuration(div_signed_outer_configuration(isa, workers, plan.class));

            assert!(call.pool().is_none());
            assert_eq!(call.configuration().unwrap().resources().scratch_bytes(), 0);

            DIV_ELEMENTS.store(0, Ordering::Relaxed);
            DIV_VECTORS.store(0, Ordering::Relaxed);

            run_binary_live::<CountedDiv, f32>(
                CountedDiv,
                &mut call,
                LiveDispatch { isa, plan: &plan },
            )
            .unwrap();

            assert_eq!(DIV_ELEMENTS.load(Ordering::Relaxed), count);
            if isa.is_some() && columns >= 17 {
                assert!(DIV_VECTORS.load(Ordering::Relaxed) > 0);
            }

            assert_eq!(output[0].to_bits(), sentinel.to_bits());
            assert_eq!(output[count + 1].to_bits(), sentinel.to_bits());

            output[1..=count]
                .iter()
                .map(|value| value.to_bits())
                .collect()
        })
        .unwrap()
}

#[test]
fn div_reversed_rows_cover_every_granted_range() {
    if crate::runtime::tests::support::isolate_quiet_process(
        "TS_SIGNED_DIV",
        "ops::shared::drivers::launch::tests::div_reversed_rows_cover_every_granted_range",
    ) {
        return;
    }

    for (threading, ceiling) in [
        (CpuThreading::CallerOnly, 8),
        (CpuThreading::HelpersAllowed, 1),
        (CpuThreading::HelpersAllowed, 2),
        (CpuThreading::HelpersAllowed, 4),
    ] {
        let executor = CpuExecutor::try_new(
            CpuExecutionOptions::new()
                .with_threading(threading)
                .with_max_workers(ceiling),
        )
        .unwrap();

        executor
            .scoped(4, |grant| {
                assert!(grant.team_size() <= ceiling as usize);
                if threading == CpuThreading::CallerOnly {
                    assert_eq!(grant.team_size(), 1);
                    assert!(!grant.places_on_worker());
                }
            })
            .unwrap();

        for isa in [None, Some(Isa::Sse), Some(Isa::Avx2), Some(Isa::Avx512)] {
            if !Isa::optional_available(isa) {
                continue;
            }
            for shape in [(3, 3), (7, 17), (4099, 17)] {
                for column_divisor in [false, true] {
                    check_signed_div_case(&executor, isa, (shape.0, shape.1, column_divisor));
                }
            }
        }

        if threading == CpuThreading::CallerOnly || ceiling == 1 || !cfg!(feature = "parallel") {
            assert_eq!(executor.started_worker_count(), 0);
        }
    }
}

fn nine_axis_views(offset: usize) -> (Tensor, Tensor) {
    let shape = [2, 2, 1, 1, 1, 1, 1, 1, 5];
    let packed = Layout::from_shape(&shape, 4).unwrap();
    let mut values = vec![-100.0f32; offset];
    values.extend((1..=20).map(|value| value as f32));
    let storage = Tensor::from_slice(&values).unwrap();
    let matrix_layout =
        Layout::with_offset_strides(&shape, offset * 4, packed.byte_strides(), 4).unwrap();
    let matrix = Tensor::from_value(Value::alias_layout(storage.value(), matrix_layout));

    let mut values = vec![-200.0f32; offset];
    values.extend([1.0, 2.0, 3.0, 4.0, 5.0]);
    let storage = Tensor::from_slice(&values).unwrap();
    let row_layout =
        Layout::with_offset_strides(&shape, offset * 4, &[0, 0, 0, 0, 0, 0, 0, 0, 4], 4).unwrap();
    let row = Tensor::from_value(Value::alias_layout(storage.value(), row_layout));

    (matrix, row)
}

#[test]
fn nine_axis_live_drivers_prepare_once_with_fresh_offsets() {
    let schedule = "serial-row-scalar-cleanup";
    let binary_runtime = runtime_forced("add_cpu_scalar", schedule, 1);
    let unary_runtime = runtime_forced("square_cpu_scalar", schedule, 1);
    let expected_binary: Vec<f32> = (0..20)
        .map(|index| (index + 1 + index % 5 + 1) as f32)
        .collect();
    let expected_unary = [1.0f32, 4.0, 9.0, 16.0, 25.0].repeat(4);

    for offset in [1, 3] {
        binary_runtime.enter(|| {
            let (matrix, row) = nine_axis_views(offset);
            let before = preparation_probe::count();
            let output = matrix.add(&row).unwrap().to_vec::<f32>().unwrap();

            assert_eq!(preparation_probe::count() - before, 1);
            assert_eq!(output, expected_binary);
        });
        unary_runtime.enter(|| {
            let (_, row) = nine_axis_views(offset);
            let before = preparation_probe::count();
            let output = row.square().unwrap().to_vec::<f32>().unwrap();

            assert_eq!(preparation_probe::count() - before, 1);
            assert_eq!(output, expected_unary);
        });
    }

    for runtime in [&binary_runtime, &unary_runtime] {
        let paths = runtime.selected_paths();
        assert_eq!(paths.len(), 2);
        for path in paths {
            assert_eq!(path.configuration().name(), schedule);
            assert_eq!(path.isa(), IsaLane::Scalar);
            assert_eq!(path.workers(), 1);
        }
    }
}
