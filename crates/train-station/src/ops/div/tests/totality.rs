//! Domain-complete content-totality and conservative lowering boundaries.
use crate::operation::{FailureBehavior, TensorSpec};
use crate::ops::{Add, Div, shared::predicate::NUMERIC_DTYPES};
use crate::plan::{Choice, CompileOptions, Fusion};
use crate::{BuiltinCpuProvider, C64, C128, ErrorKind, F64_DTYPE, Runtime, Tensor};

fn spec(tensor: &Tensor) -> TensorSpec {
    TensorSpec::new(
        tensor.dtype().identity(),
        tensor.layout().clone(),
        crate::runtime::CPU_DEVICE,
    )
}

fn assert_zero_quotients(output: &Tensor) {
    match output.dtype().identity().name {
        "c64" => {
            for (index, value) in output.to_vec::<C64>().unwrap().iter().enumerate() {
                assert_eq!(value.re.is_nan(), index % 2 == 0);
                if index % 2 != 0 {
                    assert_eq!(value.re, f32::INFINITY);
                }
                assert!(value.im.is_nan());
            }
        }
        "c128" => {
            for (index, value) in output.to_vec::<C128>().unwrap().iter().enumerate() {
                assert_eq!(value.re.is_nan(), index % 2 == 0);
                if index % 2 != 0 {
                    assert_eq!(value.re, f64::INFINITY);
                }
                assert!(value.im.is_nan());
            }
        }
        _ => {
            let values = output.cast(&F64_DTYPE).unwrap().to_vec::<f64>().unwrap();
            for (index, value) in values.into_iter().enumerate() {
                if index % 2 == 0 {
                    assert!(value.is_nan());
                } else {
                    assert_eq!(value, f64::INFINITY);
                }
            }
        }
    }
}

#[test]
fn every_declared_domain_is_total_and_unsupported_compilation_replays_the_whole_division() {
    let runtime = Runtime::builder()
        .dispatch_trace_limit(32)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let descriptor = runtime.catalog().operation_for::<Div>().unwrap();
        assert_eq!(descriptor.failure(), FailureBehavior::ContentTotal);
        assert_eq!(NUMERIC_DTYPES.len(), 17);

        for identity in NUMERIC_DTYPES {
            let dtype = runtime
                .catalog()
                .dtype(runtime.catalog().lookup_dtype(*identity).unwrap())
                .unwrap();
            let left = Tensor::from_iter((0..1025).map(|index| (index % 2) as f32), &[1025])
                .unwrap()
                .cast(dtype)
                .unwrap();
            let right = Tensor::scalar(0.0f32).unwrap().cast(dtype).unwrap();
            let direct = left.div(&right).unwrap();
            assert_zero_quotients(&direct);

            let mut builder = Fusion::builder(&runtime);
            let first = builder.input(spec(&left)).unwrap();
            let second = builder.input(spec(&right)).unwrap();
            let sum = builder.operation(Add, &[first, first]).unwrap()[0];
            let quotient = builder.operation(Div, &[sum, second]).unwrap()[0];
            let fusion = builder.finish(&[quotient]).unwrap();
            let compiled = runtime.compile(&fusion, CompileOptions::new()).unwrap();

            if identity.name != "f32" {
                assert_eq!(
                    compiled.explain(&[&left, &right]).unwrap().choice(),
                    Choice::Fallback
                );
            }
            assert_zero_quotients(&compiled.apply(&[&left, &right]).unwrap()[0]);

            let empty = left.slice(0, crate::SliceRange::new(0, 0)).unwrap();
            let empty_output = empty.div(&right).unwrap();
            assert_eq!(empty_output.shape(), &[0]);
            assert_eq!(empty_output.numel(), 0);
            empty_output.eval().unwrap();
        }
    });
}

#[test]
fn every_accepted_mixed_pair_and_rank_class_keeps_zero_division_total() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut accepted = 0;
        let mut refused = 0;
        for left_identity in NUMERIC_DTYPES {
            for right_identity in NUMERIC_DTYPES {
                let dtype = |identity| {
                    runtime
                        .catalog()
                        .dtype(runtime.catalog().lookup_dtype(identity).unwrap())
                        .unwrap()
                };
                for scalar_left in [false, true] {
                    for scalar_right in [false, true] {
                        let left = Tensor::from_iter([0.0f32, 1.0], &[2])
                            .unwrap()
                            .cast(dtype(*left_identity))
                            .unwrap();
                        let left = if scalar_left {
                            Tensor::scalar(1.0f32)
                                .unwrap()
                                .cast(dtype(*left_identity))
                                .unwrap()
                        } else {
                            left
                        };
                        let right = Tensor::from_iter([0.0f32, 0.0], &[2])
                            .unwrap()
                            .cast(dtype(*right_identity))
                            .unwrap();
                        let right = if scalar_right {
                            Tensor::scalar(0.0f32)
                                .unwrap()
                                .cast(dtype(*right_identity))
                                .unwrap()
                        } else {
                            right
                        };
                        match left.div(&right) {
                            Ok(output) => {
                                output.eval().unwrap();
                                assert_eq!(
                                    output.numel(),
                                    if scalar_left && scalar_right { 1 } else { 2 }
                                );
                                accepted += 1;
                            }
                            Err(error) => {
                                assert_eq!(error.kind(), ErrorKind::Dtype);
                                refused += 1;
                            }
                        }
                    }
                }
            }
        }

        assert!(accepted > 0);
        assert!(
            refused > 0,
            "unsupported signed/unsigned width pairs stay refused"
        );
        assert_eq!(accepted + refused, 17 * 17 * 4);
    });
}

#[test]
fn true_integer_quotients_never_execute_integer_zero_or_overflow_division() {
    macro_rules! signed {
        ($($integer:ty),+) => {$({
            let left = Tensor::from_slice(&[<$integer>::MIN, 0, 1, <$integer>::MAX]).unwrap();
            let right = Tensor::from_slice(&[-1 as $integer, 0, 0, 0]).unwrap();
            let actual = left.div(&right).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(
                actual[0],
                (<$integer>::MIN as f32) / -1.0,
                "{}: MIN / -1",
                stringify!($integer)
            );
            assert!(actual[1].is_nan(), "{}: 0 / 0", stringify!($integer));
            assert_eq!(
                actual[2..],
                [f32::INFINITY, f32::INFINITY],
                "{}: nonzero / 0",
                stringify!($integer)
            );
        })+};
    }
    signed!(i8, i16, i32, i64, i128);

    macro_rules! unsigned {
        ($($integer:ty),+) => {$({
            let left = Tensor::from_slice(&[0 as $integer, 1, <$integer>::MAX]).unwrap();
            let right = Tensor::from_slice(&[0 as $integer, 0, 1]).unwrap();
            let actual = left.div(&right).unwrap().to_vec::<f32>().unwrap();
            assert!(actual[0].is_nan(), "{}: 0 / 0", stringify!($integer));
            assert_eq!(
                actual[1],
                f32::INFINITY,
                "{}: 1 / 0",
                stringify!($integer)
            );
            assert_eq!(
                actual[2],
                <$integer>::MAX as f32,
                "{}: MAX / 1",
                stringify!($integer)
            );
        })+};
    }
    unsigned!(u8, u16, u32, u64, u128);
}

#[test]
fn content_totality_does_not_accept_invalid_shapes() {
    assert_eq!(
        Tensor::ones(&[2])
            .unwrap()
            .div(&Tensor::ones(&[3]).unwrap())
            .expect_err("invalid broadcast")
            .kind(),
        ErrorKind::Shape
    );
}

#[test]
fn tracked_compilation_preserves_signed_seeded_demands_and_gradient_domains() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        for identity in NUMERIC_DTYPES.iter().filter(|identity| {
            matches!(
                identity.name,
                "f32" | "f64" | "f16" | "bf16" | "c64" | "c128"
            )
        }) {
            let dtype = runtime
                .catalog()
                .dtype(runtime.catalog().lookup_dtype(*identity).unwrap())
                .unwrap();
            for demand in 1..=3 {
                let left = Tensor::from_iter((0..1025).map(|index| (index % 2) as f32), &[1025])
                    .unwrap()
                    .cast(dtype)
                    .unwrap()
                    .requires_grad(demand & 1 != 0)
                    .unwrap();
                let right = Tensor::scalar(2.0f32)
                    .unwrap()
                    .cast(dtype)
                    .unwrap()
                    .requires_grad(demand & 2 != 0)
                    .unwrap();
                let seed_values: Vec<_> = (0..1025)
                    .map(|index| if index % 2 == 0 { 1.0f32 } else { -1.0 })
                    .collect();
                let seed = if identity.name.starts_with('c') {
                    Tensor::from_iter(
                        seed_values
                            .iter()
                            .map(|&value| C128::new(f64::from(value), f64::from(value) * 0.5)),
                        &[1025],
                    )
                    .unwrap()
                } else {
                    Tensor::from_slice(&seed_values).unwrap()
                }
                .cast(dtype)
                .unwrap();

                let mut builder = Fusion::builder(&runtime);
                let first = builder.input(spec(&left)).unwrap();
                let second = builder.input(spec(&right)).unwrap();
                let quotient = builder.operation(Div, &[first, second]).unwrap()[0];
                let fusion = builder.finish(&[quotient]).unwrap();
                let compiled = runtime.compile(&fusion, CompileOptions::new()).unwrap();
                if identity.name != "f32" {
                    assert!(compiled.report().unwrap().variants().is_empty());
                }

                assert_eq!(
                    compiled.explain(&[&left, &right]).unwrap().choice(),
                    Choice::TrackedExpansion
                );

                let output = compiled.apply(&[&left, &right]).unwrap().remove(0);
                assert_eq!(output.dtype().identity(), *identity);
                let values = output
                    .cast(&crate::C128_DTYPE)
                    .unwrap()
                    .to_vec::<C128>()
                    .unwrap();
                for (index, value) in values.iter().enumerate() {
                    assert_eq!(*value, C128::new((index % 2) as f64 * 0.5, 0.0));
                }

                output
                    .backward_with(crate::BackwardOptions {
                        seed: Some(seed),
                        retain: false,
                    })
                    .unwrap();

                for (ordinal, input) in [&left, &right].into_iter().enumerate() {
                    let gradient = input.grad();
                    assert_eq!(gradient.is_some(), demand & (1 << ordinal) != 0);
                    if let Some(gradient) = gradient {
                        assert_eq!(gradient.dtype().identity(), *identity);
                        assert_eq!(gradient.shape(), input.shape());
                        let values = gradient
                            .cast(&crate::C128_DTYPE)
                            .unwrap()
                            .to_vec::<C128>()
                            .unwrap();
                        for (index, value) in values.iter().enumerate() {
                            let real = if ordinal == 0 {
                                f64::from(seed_values[index]) * 0.5
                            } else {
                                128.0
                            };
                            let imaginary = if identity.name.starts_with('c') {
                                real * 0.5
                            } else {
                                0.0
                            };
                            assert_eq!(
                                *value,
                                C128::new(real, imaginary),
                                "{identity:?} demand={demand} ordinal={ordinal}"
                            );
                        }
                    }
                }
            }
        }
    });
}

#[test]
fn total_division_keeps_allocation_failure_and_input_snapshots() {
    let runtime = Runtime::builder()
        .memory_policy(crate::memory::MemoryPolicy::bounded(4096, 0).unwrap())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let left = Tensor::ones(&[257]).unwrap();
        let right = Tensor::scalar(0.0f32).unwrap();
        let before = runtime.memory_stats().requested_live_bytes();

        let output = left.div(&right).unwrap();

        assert_eq!(
            output.eval().expect_err("output budget").kind(),
            ErrorKind::Allocation
        );
        assert_eq!(runtime.memory_stats().requested_live_bytes(), before);
        assert_eq!(left.to_vec::<f32>().unwrap(), vec![1.0; 257]);
        assert_eq!(right.to_vec::<f32>().unwrap(), vec![0.0]);
    });
}

struct FailedDiv;

// SAFETY: the test kernel only writes the first checked nonempty F32 output,
// returns an error, and retains no pointers or accesses beyond the call.
unsafe impl crate::kernel::Kernel for FailedDiv {
    type Attributes = ();

    fn supports(&self, _: &(), signature: crate::kernel::KernelSignature<'_>) -> bool {
        signature.outputs.len() == 1
            && signature.outputs[0].dtype == crate::F32_DTYPE.identity()
            && signature.outputs[0].layout.numel() != 0
    }

    fn run(
        &self,
        _: &(),
        mut call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, crate::TensorError> {
        // SAFETY: supports proved a nonempty F32 output; the lease is exclusive.
        unsafe {
            call.outputs()[0].as_mut_ptr().cast::<f32>().write(123.0);
        }

        Err(crate::TensorError::new(
            ErrorKind::Execution,
            "late division provider failure",
        ))
    }
}

#[test]
fn content_total_division_does_not_hide_provider_errors_or_commit_failed_updates() {
    let mut builder = Runtime::builder()
        .dispatch_mode(crate::kernel::DispatchMode::force("failed_div", "1"))
        .install(BuiltinCpuProvider)
        .unwrap();
    builder
        .register_kernel(
            crate::kernel::KernelSpec {
                operation: super::super::DIV,
                identity: crate::kernel::KernelIdentity {
                    name: "failed_div",
                    version: "1",
                },
                priority: i32::MIN,
                provider: crate::runtime::ProviderIdentity::of::<FailedDiv>("1"),
            },
            FailedDiv,
        )
        .unwrap();
    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let mut target = Tensor::from_slice(&[1.0f32, -2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        target
            .backward_with(crate::BackwardOptions {
                seed: Some(Tensor::from_slice(&[2.0f32, -4.0]).unwrap()),
                retain: false,
            })
            .unwrap();
        let alias = target.clone();
        let before = target.grad().unwrap().to_vec::<f32>().unwrap();
        let generation = |tensor: &Tensor| match tensor.track() {
            Some(crate::gradtrack::TrackRef::Leaf { generation, .. }) => *generation,
            _ => panic!("expected tracked leaf"),
        };

        let before_generation = generation(&target);
        let zeros = Tensor::zeros(&[2]).unwrap();
        let _guard = crate::no_grad();

        let error = target.div_(&zeros).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert_eq!(error.message(), "late division provider failure");
        assert_eq!(generation(&target), before_generation);
        assert_eq!(target.grad().unwrap().to_vec::<f32>().unwrap(), before);
        assert_eq!(target.to_vec::<f32>().unwrap(), [1.0, -2.0]);
        assert_eq!(alias.to_vec::<f32>().unwrap(), [1.0, -2.0]);
    });
}
