//! `where_cond` contracts and portable scalar reduction smoke coverage.

pub(super) mod dtype;
pub(super) mod gradient_tests;

use crate::dtype::Bool;
use crate::error::ErrorKind;
use crate::operation::TensorSpec;
use crate::ops::{WhereCond, shared::sum::adjoint::sum_to_neg};
use crate::plan::{Dimension, Fusion, FusionBuilder, FusionLimits};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, CpuExecutionOptions, CpuFeatures, Runtime};
use crate::tensor::{Layout, Tensor};
use crate::{BOOL_DTYPE, F32_DTYPE};

#[test]
fn fixed_dimension_declaration_preserves_error_order() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let spec = TensorSpec::new(
        F32_DTYPE.identity(),
        Layout::from_shape(&[2, 3], F32_DTYPE.element_stride()).unwrap(),
        CPU_DEVICE,
    );
    let mut builder = Fusion::builder(&runtime);
    let invalid: &[&[Dimension]] = &[
        &[],
        &[Dimension::Runtime(0)],
        &[
            Dimension::Runtime(0),
            Dimension::Runtime(1),
            Dimension::Runtime(2),
        ],
        &[Dimension::Fixed(4), Dimension::Runtime(0)],
        &[Dimension::Runtime(0), Dimension::Fixed(4)],
    ];

    for dimensions in invalid {
        let error = builder
            .input_with_dimensions(spec.clone(), dimensions)
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Catalog);
        assert_eq!(error.message(), "invalid fusion dimension declaration");
    }

    let declarations = [
        [Dimension::Fixed(2), Dimension::Fixed(3)],
        [Dimension::Runtime(0), Dimension::Runtime(1)],
        [Dimension::Runtime(0), Dimension::Fixed(3)],
    ];
    let mut slots = Vec::new();
    for (index, dimensions) in declarations.iter().enumerate() {
        let slot = builder
            .input_with_dimensions(spec.clone(), dimensions)
            .unwrap();
        assert_eq!(slot.index(), index);
        slots.push(slot);
    }

    let condition = builder
        .input(TensorSpec::new(
            BOOL_DTYPE.identity(),
            Layout::from_shape(&[2, 3], BOOL_DTYPE.element_stride()).unwrap(),
            CPU_DEVICE,
        ))
        .unwrap();
    let outputs = builder
        .operation(WhereCond, &[slots[0], condition, slots[2]])
        .unwrap();

    // Declaration errors precede the input phase, slot budget and representation checks.
    let error = builder
        .input_with_dimensions(spec.clone(), &[])
        .unwrap_err();
    assert_eq!(error.message(), "invalid fusion dimension declaration");
    let error = builder
        .input_with_dimensions(spec.clone(), &declarations[0])
        .unwrap_err();
    assert_eq!(
        error.message(),
        "declare every fusion input before operations"
    );

    assert_eq!(builder.finish(&outputs).unwrap().input_count(), 4);

    for (limits, expected) in [
        (
            FusionLimits {
                slots: 0,
                ..FusionLimits::DEFAULT
            },
            "fusion slot budget exceeded",
        ),
        (
            FusionLimits::DEFAULT,
            "fusion input representation is not installed",
        ),
    ] {
        let mut builder = FusionBuilder::new(&runtime, limits);
        let mut invalid_spec = spec.clone();
        invalid_spec.layout = Layout::from_shape(&[2, 3], BOOL_DTYPE.element_stride()).unwrap();

        let error = builder
            .input_with_dimensions(invalid_spec.clone(), &[])
            .unwrap_err();
        assert_eq!(error.message(), "invalid fusion dimension declaration");
        let error = builder
            .input_with_dimensions(invalid_spec, &declarations[0])
            .unwrap_err();
        assert_eq!(error.message(), expected);
    }
}

#[test]
fn unselected_nonfinite_does_not_poison_and_condition_must_be_bool() {
    let taken = Tensor::from_slice(&[1.0f32, f32::INFINITY]).unwrap();
    let other = Tensor::from_slice(&[f32::NAN, 4.0]).unwrap();
    let condition = Tensor::from_iter([Bool(1), Bool(0)], &[2]).unwrap();

    let output = taken
        .where_cond(&condition, &other)
        .unwrap()
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(output[0].to_bits(), 1.0f32.to_bits());
    assert_eq!(output[1].to_bits(), 4.0f32.to_bits());

    let bad = Tensor::from_slice(&[1.0f32, 0.0]).unwrap();
    assert_eq!(
        taken
            .where_cond(&bad, &other)
            .map(|_| ())
            .unwrap_err()
            .kind(),
        ErrorKind::Dtype
    );
}

#[test]
fn broadcast_selects_without_expanding_a_size_zero_axis() {
    let taken = Tensor::zeros(&[0, 2]).unwrap();
    let other = Tensor::ones(&[1, 2]).unwrap();
    let condition = Tensor::from_iter([Bool(1)], &[1, 1]).unwrap();

    let output = taken.where_cond(&condition, &other).unwrap();
    assert_eq!(output.shape(), &[0, 2]);
    assert_eq!(output.numel(), 0);
}

#[test]
fn portable_scalar_sum_smoke() {
    let runtime = Runtime::builder()
        .fusion(false)
        .cpu_features(CpuFeatures::NONE)
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(1))
        .dispatch_trace_limit(16)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        // Dyadic inputs and these extents keep every intermediate exact in F32.
        for count in [0, 1, 63, 64, 65, 1023, 1024, 1025, 2049] {
            let values: Vec<f32> = (0..count)
                .map(|index| ((index % 17) as f32 - 8.0) * 0.25)
                .collect();
            let expected = values
                .iter()
                .fold(0.0f64, |sum, &value| sum + f64::from(value));

            let output = Tensor::from_slice(&values).unwrap().sum().unwrap();

            assert!(output.shape().is_empty());
            assert_eq!(
                output.to_vec::<f32>().unwrap()[0].to_bits(),
                (expected as f32).to_bits(),
                "count {count}"
            );
        }

        // On non-x86 hosts these mapped adjoints also use the portable leaf.
        // Leading rows cross both the 64-destination panel and 1024-element block boundaries.
        for (rows, columns, target) in [(1025, 65, [1, 65]), (3, 1025, [3, 1])] {
            let values: Vec<f32> = (0..rows * columns)
                .map(|index| ((index % 17) as f32 - 8.0) * 0.25)
                .collect();
            let source = Tensor::from_iter(values.iter().copied(), &[rows, columns]).unwrap();
            let output = sum_to_neg(&source, &target).unwrap();

            let expected: Vec<f32> = if target[0] == 1 {
                (0..columns)
                    .map(|column| {
                        (0..rows).fold(0.0f64, |sum, row| {
                            sum - f64::from(values[row * columns + column])
                        }) as f32
                    })
                    .collect()
            } else {
                values
                    .chunks_exact(columns)
                    .map(|row| {
                        row.iter()
                            .fold(0.0f64, |sum, &value| sum - f64::from(value))
                            as f32
                    })
                    .collect()
            };

            assert_eq!(output.shape(), target);
            assert_eq!(output.to_vec::<f32>().unwrap(), expected);
        }
    });

    assert!(
        runtime
            .selected_paths()
            .iter()
            .any(|path| path.name == "sum_cpu_scalar")
    );
}
