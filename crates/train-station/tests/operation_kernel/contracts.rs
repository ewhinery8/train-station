use super::*;

#[test]
fn plan_retains_external_kernel_and_attributes_after_original_owner_drop() {
    let original = extension_runtime();
    let runtime = original.fork();
    let artifact = original.enter(|| {
        let input = Tensor::from_slice(&[Sample(2), Sample(4)]).unwrap();
        input
            .apply(Scale {
                attributes: ScaleAttributes { factor: 3.0 },
            })
            .unwrap()
            .executable()
            .unwrap()
    });

    drop(original);

    runtime.enter(|| {
        let input = Tensor::from_slice(&[Sample(5), Sample(7)]).unwrap();
        assert_eq!(
            artifact.run(&runtime, &[&input]).unwrap()[0]
                .to_vec::<Sample>()
                .unwrap(),
            [Sample(15), Sample(21)]
        );

        let opaque = input.apply(Opaque).unwrap();
        assert!(opaque.executable().is_err());
        assert_eq!(opaque.to_vec::<Sample>().unwrap(), [Sample(5), Sample(7)]);
        assert!(artifact.run(&extension_runtime(), &[&input]).is_err());
    });
}

#[test]
fn plan_multioutput_late_failure_publishes_no_fresh_output_and_releases_bindings() {
    let runtime = extension_runtime();
    runtime.enter(|| {
        let input = Tensor::from_slice(&[Sample(2), Sample(4)]).unwrap();
        for tag in [1, 99] {
            let (original, sibling) = input
                .apply(Pair {
                    attributes: PairAttributes { tag },
                })
                .unwrap();
            let artifact = original.executable().unwrap();
            drop(original);
            drop(sibling);

            for _ in 0..2 {
                let outputs = artifact.run(&runtime, &[&input]).unwrap();
                assert_eq!(outputs.len(), 2);
                for output in outputs {
                    if tag == 99 {
                        assert_eq!(output.eval().err().unwrap().kind(), ErrorKind::Execution);
                        assert_eq!(
                            output.to_vec::<Sample>().err().unwrap().kind(),
                            ErrorKind::Execution
                        );
                    } else {
                        assert_eq!(output.to_vec::<Sample>().unwrap(), [Sample(2), Sample(4)]);
                    }
                }
            }
        }

        assert_eq!(input.to_vec::<Sample>().unwrap(), [Sample(2), Sample(4)]);
        let (good, _) = input
            .apply(Pair {
                attributes: PairAttributes { tag: 1 },
            })
            .unwrap();
        assert_eq!(good.to_vec::<Sample>().unwrap(), [Sample(2), Sample(4)]);
    });
}

#[test]
fn custom_element_operation_kernel_provider() {
    let runtime = extension_runtime();
    let catalog = runtime.catalog();
    assert!(
        catalog
            .lookup_dtype(Sample::descriptor().identity())
            .is_some()
    );
    let scale = catalog.lookup_operation(SCALE).expect("scale");
    assert_eq!(scale.operation_type(), TypeId::of::<Scale>());
    assert_eq!(scale.attributes_type(), TypeId::of::<ScaleAttributes>());
    assert_eq!(scale.effects(), EffectSet::PURE);
    assert_eq!(scale.aliases(), &[OutputAlias::Fresh]);
    assert!(Scale::key(&ScaleAttributes { factor: 2.0 }).is_some());
    assert!(Opaque::key(&()).is_none());
    assert!(catalog.lookup_operation(PAIR).is_some());
    assert!(catalog.lookup_operation(OPAQUE).is_some());

    runtime.enter(|| {
        let sample = Tensor::from_slice(&[Sample(1), Sample(2)]).expect("sample tensor");
        let scaled = sample
            .apply(Scale {
                attributes: ScaleAttributes { factor: 3.0 },
            })
            .expect("scale");
        assert_eq!(
            scaled.to_vec::<Sample>().expect("scaled"),
            [Sample(3), Sample(6)]
        );

        let (first, second) = sample
            .apply(Pair {
                attributes: PairAttributes { tag: 1 },
            })
            .expect("pair");
        drop(first);
        assert_eq!(
            second.to_vec::<Sample>().expect("second"),
            [Sample(1), Sample(2)]
        );

        assert_eq!(
            sample
                .apply(Opaque)
                .expect("opaque")
                .to_vec::<Sample>()
                .expect("read"),
            [Sample(1), Sample(2)]
        );

        let left = Tensor::from_slice(&[1.0f32, 2.0]).expect("left");
        let right = Tensor::from_slice(&[3.0f32]).expect("right");
        let pair = <(Tensor, Tensor)>::from_tensors(vec![left, right]).expect("pair arity");
        assert_eq!(pair.0.to_vec::<f32>().expect("left values"), vec![1.0, 2.0]);
        let extra = Tensor::from_slice(&[4.0f32]).expect("extra");

        match <(Tensor, Tensor)>::from_tensors(vec![extra]) {
            Ok(_) => panic!("unary is not a pair"),
            Err(error) => assert_eq!(error.kind(), ErrorKind::Catalog),
        }
    });
}

#[test]
fn lookup_returns_higher_priority_that_supports() {
    let runtime = extension_runtime();
    let catalog = runtime.catalog();
    let scalar = Layout::from_shape(&[], 2).expect("scalar");
    let vector = Layout::from_shape(&[2], 2).expect("vector");
    let sample = Sample::descriptor().identity();
    let scalar_spec = TensorSpec::new(sample, &scalar, CPU_DEVICE);
    let vector_spec = TensorSpec::new(sample, &vector, CPU_DEVICE);

    let rank0 = catalog
        .lookup_kernel(
            &Scale {
                attributes: ScaleAttributes { factor: 2.0 },
            },
            KernelSignature {
                inputs: &[scalar_spec],
                outputs: &[scalar_spec],
                numerics: Numerics::STRICT,
            },
        )
        .expect("rank0 kernel");

    assert_eq!(rank0.identity().name, "scale_rank0");
    assert_eq!(rank0.priority(), 10);

    assert!(
        catalog
            .lookup_kernel(
                &Scale {
                    attributes: ScaleAttributes { factor: 2.0 }
                },
                KernelSignature {
                    inputs: &[vector_spec],
                    outputs: &[scalar_spec],
                    numerics: Numerics::STRICT,
                }
            )
            .is_none()
    );

    let fallback = catalog
        .lookup_kernel(
            &Scale {
                attributes: ScaleAttributes { factor: 2.0 },
            },
            KernelSignature {
                inputs: &[vector_spec],
                outputs: &[vector_spec],
                numerics: Numerics::STRICT,
            },
        )
        .expect("fallback kernel");

    assert_eq!(fallback.identity().name, "scale_any");
    assert_eq!(fallback.priority(), DEFAULT_KERNEL_PRIORITY);
}
