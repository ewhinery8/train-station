//! Critical public complex storage, seed and configuration checks.
#![allow(clippy::min_ident_chars)]
use crate::dtype::tests::complex_gradient::tensor;
use crate::{BackwardOptions, C64, C64_DTYPE, C128, C128_DTYPE, ErrorKind, ReduceOptions, Tensor};

#[test]
fn native_pairs_roundtrip_and_promote() {
    assert_eq!((size_of::<C64>(), align_of::<C64>()), (8, 4));
    assert_eq!((size_of::<C128>(), align_of::<C128>()), (16, 8));

    let values = [C64::new(-0.0, f32::INFINITY), C64::new(2.0, -3.0)];
    let tensor = Tensor::from_slice(&values).unwrap();
    let read = tensor.host_read::<C64>().unwrap();
    assert_eq!(read.as_ref()[0].re.to_bits(), (-0.0f32).to_bits());
    assert_eq!(read.as_ref()[0].im, f32::INFINITY);

    // A rank-zero operand does not outrank a dimensioned complex one (ATen `result_type`).
    let result = tensor.add(&Tensor::scalar(1.0f64).unwrap()).unwrap();
    assert_eq!(result.dtype(), &C64_DTYPE);
    assert_eq!(result.to_vec::<C64>().unwrap()[1], C64::new(3.0, -3.0));

    let result = tensor.add(&Tensor::scalar(1i64).unwrap()).unwrap();
    assert_eq!(result.dtype(), &C64_DTYPE);

    // Two dimensioned operands keep the table: C64 with F64 is C128.
    let vector = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    let result = tensor.add(&vector).unwrap();
    assert_eq!(result.dtype(), &C128_DTYPE);
    assert_eq!(result.to_vec::<C128>().unwrap()[1], C128::new(4.0, -3.0));
}

/// The complex rows of the ATen `result_type` table, each observed in LibTorch 2.14 by the
/// validation probe `rank_zero_result_types_match_libtorch`: a complex scalar with a real float
/// vector gives the complex dtype of the vector's precision (`combine_categories`).
#[test]
fn a_rank_zero_complex_operand_promotes_by_the_precision_of_the_real_vector() {
    let f32_vector = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let f64_vector = Tensor::from_slice(&[1.0f64, 2.0]).unwrap();
    let c64_vector = Tensor::from_slice(&[C64::new(1.0, 1.0), C64::new(2.0, 0.0)]).unwrap();
    let c128_vector = Tensor::from_slice(&[C128::new(1.0, 1.0), C128::new(2.0, 0.0)]).unwrap();
    let c64 = Tensor::scalar(C64::new(0.5, -1.0)).unwrap();
    let c128 = Tensor::scalar(C128::new(0.5, -1.0)).unwrap();

    for (vector, scalar, expected) in [
        (&f32_vector, &c128, &C64_DTYPE),
        (&f32_vector, &c64, &C64_DTYPE),
        (&f64_vector, &c64, &C128_DTYPE),
        (&f64_vector, &c128, &C128_DTYPE),
        (&c64_vector, &c128, &C64_DTYPE),
        (&c128_vector, &c64, &C128_DTYPE),
    ] {
        assert_eq!(vector.add(scalar).unwrap().dtype(), expected);
        assert_eq!(scalar.add(vector).unwrap().dtype(), expected);
    }

    // The C128 scalar is rounded into C64 components.
    let wide = Tensor::scalar(C128::new(0.1, 0.2)).unwrap();
    let sum = f32_vector.mul(&wide).unwrap();
    assert_eq!(sum.dtype(), &C64_DTYPE);
    assert_eq!(
        sum.to_vec::<C64>().unwrap()[0],
        C64::new(0.1f64 as f32, 0.2f64 as f32)
    );
}

#[test]
fn complex_backward_seed_failures_are_transactional() {
    let leaf = Tensor::scalar(C64::new(2.0, -1.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let result = leaf.square().unwrap();

    assert_eq!(result.backward().unwrap_err().kind(), ErrorKind::Gradient);
    assert!(leaf.grad().is_none());

    for (seed, kind) in [
        (Tensor::scalar(1.0f32).unwrap(), ErrorKind::Dtype),
        (
            Tensor::from_slice(&[C64::new(1.0, 0.0)]).unwrap(),
            ErrorKind::Shape,
        ),
    ] {
        assert_eq!(
            result
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false
                })
                .unwrap_err()
                .kind(),
            kind
        );
        assert!(leaf.grad().is_none());
    }

    result
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(0.3, -0.7)).unwrap()),
            retain: false,
        })
        .unwrap();

    assert!(leaf.grad().is_some());
}

#[test]
fn complex_sums_and_mean_preserve_dtype_and_ordering_is_rejected() {
    let input = tensor(&[(1.0, 2.0), (-3.0, 4.0), (5.0, -6.0), (7.0, 8.0)], &[2, 2]);
    assert_eq!(
        input.sum().unwrap().to_vec::<C128>().unwrap(),
        vec![C128::new(10.0, 8.0)]
    );
    assert_eq!(
        input
            .sum_dims(&ReduceOptions::new([0], false))
            .unwrap()
            .to_vec::<C128>()
            .unwrap(),
        vec![C128::new(6.0, -4.0), C128::new(4.0, 12.0)]
    );
    assert_eq!(input.gt(&input).err().unwrap().kind(), ErrorKind::Dtype);
    assert_eq!(
        input.mean().unwrap().to_vec::<C128>().unwrap(),
        vec![C128::new(2.5, 2.0)]
    );
}

#[test]
fn complex_seed_other_runtime_is_rejected_without_consuming_history() {
    use crate::{BuiltinCpuProvider, Runtime};

    let local = Tensor::scalar(C64::new(2.0, 3.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let output = local.square().unwrap();

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let seed = runtime.enter(|| Tensor::scalar(C64::new(1.0, 0.0)).unwrap());

    assert_eq!(
        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false
            })
            .unwrap_err()
            .kind(),
        ErrorKind::Execution
    );
    assert!(local.grad().is_none());

    output
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(1.0, 0.0)).unwrap()),
            retain: false,
        })
        .unwrap();
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn complex_scalar_and_avx2_arithmetic_bits_match_at_pair_tails_and_offsets() {
    use crate::kernel::DispatchMode;
    use crate::{BuiltinCpuProvider, Runtime};

    if !std::is_x86_feature_detected!("avx2") {
        return;
    }

    for narrow in [true, false] {
        for operation in ["add", "sub", "mul", "square"] {
            for count in 0..=9 {
                let evaluate = |vector: bool| {
                    let name = format!(
                        "{operation}_complex_{}",
                        if vector { "avx2" } else { "cpu" }
                    );

                    let runtime = Runtime::builder()
                        .dispatch_mode(DispatchMode::force(name, "1.0.0"))
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    runtime.enter(|| {
                        let values: Vec<_> = (0..count + 1)
                            .map(|i| C128::new((i as f64 - 3.0) * 0.125, (i as f64 - 5.0) * 0.25))
                            .collect();

                        let mut input = Tensor::from_slice(&values).unwrap();
                        if narrow {
                            input = input.cast(&C64_DTYPE).unwrap();
                        }

                        let input = input
                            .slice(0, crate::SliceRange::new(1, count + 1))
                            .unwrap();

                        let out = match operation {
                            "add" => input.add(&input),
                            "sub" => input.sub(&input),
                            "mul" => input.mul(&input),
                            _ => input.square(),
                        }
                        .unwrap();

                        let values = out.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap();
                        values
                            .into_iter()
                            .map(|v| (v.re.to_bits(), v.im.to_bits()))
                            .collect::<Vec<_>>()
                    })
                };

                assert_eq!(
                    evaluate(false),
                    evaluate(true),
                    "{operation} narrow={narrow} count={count}"
                );
            }
        }
    }
}

#[test]
fn complex_seed_device_is_checked_before_realizing_the_seed() {
    use crate::operation::{
        Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
        OperationDomain, OperationIdentity, OperationSpec, OutputAlias, RankConstraint, TensorSpec,
    };
    use crate::runtime::{DeviceIdentity, MemoryDomain};
    use crate::tensor::Layout;
    use crate::{BuiltinCpuProvider, Runtime};

    const OTHER: DeviceIdentity = DeviceIdentity::new("seed-test-host", "1.0.0", "other")
        .with_memory_domain(MemoryDomain::Host);
    #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
    struct OtherSeed;
    impl Operation for OtherSeed {
        const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
        fn key(_: &()) -> Option<crate::operation::OperationKey> {
            Some(crate::operation::OperationKey::new([]))
        }

        type Attributes = ();
        type Output = Tensor;
        #[inline]
        fn attributes(&self) -> &() {
            &()
        }

        fn infer(_: &(), _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, crate::TensorError> {
            Ok(InferredOutputs::one(TensorSpec::new(
                C64_DTYPE.identity(),
                Layout::scalar(8)?,
                OTHER,
            )))
        }
    }

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder.register_device(OTHER).unwrap();

    builder
        .register_operation::<OtherSeed>(OperationSpec {
            identity: OperationIdentity {
                name: "complex_seed_device_test",
                version: "1.0.0",
            },
            domain: OperationDomain {
                dtypes: DtypeDomain::Any,
                devices: DeviceDomain::Any,
                ranks: RankConstraint::Any,
            },
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        let leaf = Tensor::scalar(C64::new(2.0, -3.0))
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let output = leaf.square().unwrap();
        let seed = leaf.detach().apply(OtherSeed).unwrap();
        // No kernel exists for this seed; observing Device proves it was rejected before eval.
        assert_eq!(
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false
                })
                .unwrap_err()
                .kind(),
            ErrorKind::Device
        );
        assert!(leaf.grad().is_none());

        output
            .backward_with(BackwardOptions {
                seed: Some(Tensor::scalar(C64::new(1.0, 0.0)).unwrap()),
                retain: false,
            })
            .unwrap();
    });
}

#[test]
fn complex_promotion_covers_every_builtin_partner_and_open_dtypes_stay_open() {
    use crate::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
    use crate::{BuiltinCpuProvider, Dtype, Element, Runtime};

    for complex in [&C64_DTYPE, &C128_DTYPE] {
        for kind in super::super::NumericKind::ALL {
            let left = Tensor::scalar(1.0f64).unwrap().cast(complex).unwrap();
            let right = Tensor::scalar(1.0f64).unwrap().cast(kind.dtype()).unwrap();

            for result in [left.add(&right).unwrap(), right.add(&left).unwrap()] {
                let wide = complex.identity() == C128_DTYPE.identity()
                    || matches!(
                        kind,
                        super::super::NumericKind::F64 | super::super::NumericKind::C128
                    );

                assert_eq!(
                    result.dtype().identity(),
                    if wide {
                        C128_DTYPE.identity()
                    } else {
                        C64_DTYPE.identity()
                    }
                );
                assert_eq!(
                    result.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap(),
                    vec![C128::new(2.0, 0.0)]
                );
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct ExternalPair {
        re: f64,
        im: f64,
    }

    // SAFETY: native repr(C) pair exactly matches this stable open descriptor and zero encoding.
    unsafe impl Element for ExternalPair {
        #[inline]
        fn descriptor() -> &'static Dtype {
            static DTYPE: std::sync::OnceLock<Dtype> = std::sync::OnceLock::new();
            DTYPE.get_or_init(|| {
                Dtype::try_new(DtypeSpec {
                    identity: DtypeIdentity {
                        name: "external-complex-test",
                        version: "1.0.0",
                    },
                    width: 16,
                    alignment: 8,
                    element_stride: 16,
                    zero: &[0; 16],
                    caps: DtypeCaps {
                        host_native: true,
                        complex: true,
                        real_float: false,
                        integer: false,
                        boolean: false,
                    },
                })
                .unwrap()
            })
        }
    }

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    builder.register_dtype(*ExternalPair::descriptor()).unwrap();
    let runtime = builder.build().unwrap();

    runtime.enter(|| {
        let external = Tensor::scalar(ExternalPair { re: 1.0, im: 2.0 }).unwrap();
        assert_eq!(
            external.to_vec::<ExternalPair>().unwrap(),
            vec![ExternalPair { re: 1.0, im: 2.0 }]
        );
        assert_eq!(
            external.add(&external).err().unwrap().kind(),
            ErrorKind::Dtype
        );
        assert_eq!(
            external.cast(&C64_DTYPE).err().unwrap().kind(),
            ErrorKind::Dtype
        );
    });
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn complex_contraction_and_sum_configs_preserve_component_bits() {
    use crate::kernel::DispatchMode;
    use crate::runtime::CpuExecutionOptions;
    use crate::{BuiltinCpuProvider, Runtime};

    if !std::is_x86_feature_detected!("avx2") || !std::is_x86_feature_detected!("fma") {
        return;
    }

    for narrow in [true, false] {
        for operation in ["sum", "matmul"] {
            for edge in [3, 4, 5, 63, 64, 65, 511, 512, 513, 1023, 1024, 1025] {
                if operation == "matmul" && edge > 65 {
                    continue;
                }

                let evaluate = |vector: bool, workers: u32| {
                    let suffix = if vector { "avx2" } else { "cpu" };
                    let kernel = format!("{operation}_complex_{suffix}");

                    let dispatch = if operation == "matmul" {
                        DispatchMode::force_schedule(
                            (kernel, "1.0.0"),
                            (
                                if workers == 1 {
                                    format!(
                                        "serial-complex-{}tile",
                                        if vector { "avx2-" } else { "" }
                                    )
                                } else {
                                    format!(
                                        "team{workers}-complex-{}tile",
                                        if vector { "avx2-" } else { "" }
                                    )
                                },
                                workers,
                            ),
                        )
                    } else {
                        DispatchMode::force(kernel, "1.0.0")
                    };

                    let runtime = Runtime::builder()
                        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
                        .dispatch_trace_limit(8)
                        .dispatch_mode(dispatch)
                        .install(BuiltinCpuProvider)
                        .unwrap()
                        .build()
                        .unwrap();

                    runtime.enter(|| {
                        let shape = if operation == "matmul" {
                            vec![3, edge]
                        } else {
                            vec![edge]
                        };
                        let values = (0..shape.iter().product()).map(|index| {
                            C128::new(
                                (index % 17) as f64 * 0.0625 - 0.5,
                                (index % 11) as f64 * 0.125 - 0.75,
                            )
                        });
                        let mut input = Tensor::from_iter(values, &shape).unwrap();
                        if narrow {
                            input = input.cast(&C64_DTYPE).unwrap();
                        }

                        let out = if operation == "matmul" {
                            let values = (0..edge * 5).map(|index| {
                                C128::new(
                                    (index % 13) as f64 * 0.125 - 0.5,
                                    (index % 7) as f64 * 0.0625 - 0.25,
                                )
                            });
                            let mut right = Tensor::from_iter(values, &[edge, 5]).unwrap();
                            if narrow {
                                right = right.cast(&C64_DTYPE).unwrap();
                            }
                            input.matmul(&right).unwrap()
                        } else {
                            input.sum().unwrap()
                        };
                        let values = out.cast(&C128_DTYPE).unwrap().to_vec::<C128>().unwrap();

                        let path = runtime
                            .selected_paths()
                            .into_iter()
                            .find(|path| path.name.starts_with(&format!("{operation}_complex")))
                            .unwrap();
                        assert_eq!(path.workers(), workers);

                        values
                            .into_iter()
                            .map(|value| (value.re.to_bits(), value.im.to_bits()))
                            .collect::<Vec<_>>()
                    })
                };

                let scalar = evaluate(false, 1);
                assert_eq!(
                    scalar,
                    evaluate(true, 1),
                    "{operation} narrow={narrow} edge={edge}"
                );

                #[cfg(feature = "parallel")]
                if operation == "matmul" && std::thread::available_parallelism().unwrap().get() >= 2
                {
                    assert_eq!(
                        scalar,
                        evaluate(true, 2),
                        "team {operation} narrow={narrow} edge={edge}"
                    );
                }
            }
        }
    }
}
