#[test]
fn bool_clamp_probes_the_packed_i64_kernel_after_the_public_cast() {
    let cases = crate::correctness::dtype_int::family_cases("clamp_int").unwrap();
    for name in [
        "bool_transposed",
        "bool_empty",
        "bool_scalar",
        "bool_expanded",
    ] {
        let case = cases.iter().find(|case| case.scenario == name).unwrap();
        let call = super::call_of(case).unwrap();
        let shape = case.fixture.import().unwrap()[0].shape().to_vec();
        let packed = train_station::tensor::Layout::from_shape(
            &shape,
            train_station::I64_DTYPE.element_stride(),
        )
        .unwrap();

        assert_eq!(
            call.inputs,
            [(packed.clone(), train_station::I64_DTYPE.identity())]
        );
        assert_eq!(call.output, (packed, train_station::I64_DTYPE.identity()));
        assert_eq!(super::result_dtype(case), Some("i64"));
        assert!(
            super::force_configs(case)
                .iter()
                .any(|config| { config.available && config.name == "clamp_int_cpu_portable" })
        );
    }
}

#[test]
fn bool_square_probes_the_packed_i64_kernel_after_the_public_cast() {
    let cases: Vec<_> = crate::correctness::dtype_int::family_cases("square_int")
        .unwrap()
        .into_iter()
        .filter(|case| case.scenario.starts_with("bool_"))
        .collect();

    assert!(cases.iter().any(|case| case.scenario == "bool_transposed"));
    assert!(cases.iter().any(|case| case.scenario == "bool_empty"));

    for case in cases {
        let call = super::call_of(&case).unwrap();

        assert_eq!(call.inputs.len(), 1);
        assert_eq!(call.inputs[0].1, train_station::I64_DTYPE.identity());
        assert_eq!(call.output.1, train_station::I64_DTYPE.identity());

        let shape = case.fixture.import().unwrap()[0].shape().to_vec();
        let packed = train_station::tensor::Layout::from_shape(
            &shape,
            train_station::I64_DTYPE.element_stride(),
        )
        .unwrap();

        assert_eq!(call.inputs[0].0, packed);
        assert_eq!(call.output.0, packed);
        assert_eq!(super::result_dtype(&case), Some("i64"));

        let configs = super::force_configs(&case);
        assert!(
            configs
                .iter()
                .any(|config| config.available && config.name == "square_int_cpu_portable"),
            "{}",
            case.case_id
        );
    }
}

#[test]
fn floor_division_broadcast_preserves_zero_with_one_in_both_orders() {
    assert_eq!(super::broadcast(&[0, 3], &[1, 3]), [0, 3]);
    assert_eq!(super::broadcast(&[1, 3], &[0, 3]), [0, 3]);
    assert_eq!(super::broadcast(&[], &[0, 3]), [0, 3]);
}

#[test]
fn cast_signature_uses_the_attribute_target_and_strided_layout() {
    let cases = crate::correctness::dtype_int::family_cases("cast_int").unwrap();
    let case = cases
        .iter()
        .find(|case| case.scenario == "f32_i32_view")
        .unwrap();

    let call = super::call_of(case).unwrap();
    assert_eq!(call.inputs[0].1, train_station::F32_DTYPE.identity());
    assert_eq!(call.output.1, train_station::I32_DTYPE.identity());
    assert!(!call.inputs[0].0.is_contiguous());
    assert!(call.output.0.is_contiguous());

    let configs = super::force_configs(case);
    assert!(
        configs
            .iter()
            .filter_map(|config| config.configuration.as_deref())
            .all(|schedule| schedule == "strided-direct-serial")
    );
}

#[test]
fn integer_vector_candidates_emit_concrete_schedules_and_absent_isa_markers() {
    use crate::correctness::dtype_int::force_probes::Call;

    let host = train_station::runtime::CpuFeatures::detect();
    for dtype in [
        train_station::I8_DTYPE,
        train_station::U8_DTYPE,
        train_station::I16_DTYPE,
        train_station::U16_DTYPE,
        train_station::I32_DTYPE,
        train_station::U32_DTYPE,
        train_station::I64_DTYPE,
        train_station::U64_DTYPE,
    ] {
        let layout =
            train_station::tensor::Layout::from_shape(&[262_147], dtype.element_stride()).unwrap();

        for family in [
            "abs", "neg", "sign", "square", "relu", "clamp", "maximum", "minimum",
        ] {
            let mut inputs = vec![(layout.clone(), dtype.identity())];
            if matches!(family, "maximum" | "minimum") {
                inputs.push((layout.clone(), dtype.identity()));
            }

            let call = Call {
                inputs,
                output: (layout.clone(), dtype.identity()),
            };

            let configs = super::configs_for_call(&format!("{family}_int"), &call, 4);
            assert!(
                configs
                    .iter()
                    .any(|config| config.name == format!("{family}_int_cpu_portable"))
            );

            for (isa, available) in [("sse", host.sse2()), ("avx2", host.avx2() && host.fma())] {
                let name = format!("{family}_int_cpu_{isa}");
                let selected: Vec<_> = configs
                    .iter()
                    .filter(|config| config.name == name)
                    .collect();

                assert!(!selected.is_empty(), "{name} on {}", dtype.name());
                assert!(selected.iter().all(|config| config.available == available));

                if available {
                    assert!(
                        selected.iter().all(|config| config.configuration.is_some()),
                        "{name}"
                    );
                    assert!(
                        selected.iter().any(|config| config.workers == Some(1)),
                        "{name}"
                    );
                } else {
                    assert!(
                        selected.iter().all(|config| config.configuration.is_none()),
                        "{name}"
                    );
                }
            }
        }
    }
}
