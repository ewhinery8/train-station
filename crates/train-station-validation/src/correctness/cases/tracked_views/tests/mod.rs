use crate::correctness::cases::tracked_views::{cases, ledger_rows, scenarios};
use crate::correctness::execute::copy_public::{judge_grads, judge_outputs};
use crate::correctness::oracle::tracked_views::{gradients, output};
use crate::worker::{EncodedTensor, GradSlot};

#[test]
fn sliced_input_fixtures_import_with_the_empty_and_nonempty_offsets() {
    let mut checked = 0;
    for scenario in scenarios("index")
        .into_iter()
        .filter(|scenario| scenario.name.starts_with("tracked_view_slice_"))
    {
        let fixture = scenario.fixture();
        let inputs = fixture.import().unwrap();
        assert_eq!(inputs[0].shape(), scenario.shape);
        assert_eq!(
            inputs[0].layout().byte_offset(),
            if scenario.shape[0] == 0 {
                0
            } else {
                crate::fixture::width_of_name(scenario.dtype)
            }
        );
        checked += 1;
    }

    assert_eq!(checked, 16 * 3);
}

#[test]
fn typed_view_rows_and_independent_checker_reject_shape_value_and_coordinate_faults() {
    // 117 differentiable scenarios carry a forward and a VJP row; the 88 Bool/integer
    // `index` scenarios carry a forward row only.
    assert_eq!(ledger_rows().len(), 117 * 2 + 88);

    for family in ["select", "index", "unfold", "iter_axis"] {
        let cases = cases(family);
        assert_eq!(
            cases.len(),
            scenarios(family)
                .iter()
                .map(|scenario| scenario.orders().len())
                .sum::<usize>()
        );

        for scenario in scenarios(family) {
            let fixture = scenario.fixture();
            fixture.encode().unwrap();
            let attributes = scenario.attributes();
            let expected = output(&fixture, scenario.oracle_family(), &attributes);

            assert_eq!(
                expected.shape(),
                scenario
                    .output_shape
                    .iter()
                    .map(|&extent| extent as u64)
                    .collect::<Vec<_>>()
            );
            assert!(judge_outputs(std::slice::from_ref(&expected), &expected));
            assert!(!judge_outputs(
                &[EncodedTensor::new(vec![1, 2, 3], expected.bytes().to_vec())],
                &expected
            ));

            if !expected.bytes().is_empty() {
                let mut fault = expected.bytes().to_vec();
                fault[0] ^= 1;
                assert!(!judge_outputs(
                    &[EncodedTensor::new(expected.shape().to_vec(), fault)],
                    &expected
                ));
            }

            if !scenario.differentiable() {
                assert_eq!(family, "index");
                assert_eq!(scenario.orders(), [0]);
                continue;
            }

            let expected = gradients(
                &fixture,
                scenario.oracle_family(),
                (&attributes, &scenario.seed()),
            );

            assert!(judge_grads(&expected, &expected));
            assert!(!judge_grads(&[GradSlot::Unused], &expected));
            let GradSlot::Defined(gradient) = &expected[0] else {
                unreachable!()
            };

            if !gradient.bytes().is_empty() {
                let mut fault = gradient.bytes().to_vec();
                fault[0] ^= 1;
                assert!(!judge_grads(
                    &[GradSlot::Defined(EncodedTensor::new(
                        gradient.shape().to_vec(),
                        fault
                    ))],
                    &expected
                ));
                if scenario.output_shape.iter().product::<usize>() > 1 {
                    // Cancellation can produce all zeros, which a coordinate rotation preserves.
                    // Keep that fixture and use its noncancelling seed for the coordinate fault.
                    let mut coordinate_scenario = scenario.clone();
                    coordinate_scenario.cancellation = false;
                    let expected = gradients(
                        &fixture,
                        scenario.oracle_family(),
                        (&attributes, &coordinate_scenario.seed()),
                    );
                    let GradSlot::Defined(gradient) = &expected[0] else {
                        unreachable!()
                    };

                    let mut shifted = gradient
                        .bytes()
                        .chunks_exact(crate::fixture::width_of_name(scenario.dtype))
                        .map(<[u8]>::to_vec)
                        .collect::<Vec<_>>();
                    shifted.rotate_left(1);

                    let fault = GradSlot::Defined(EncodedTensor::new(
                        gradient.shape().to_vec(),
                        shifted.concat(),
                    ));
                    assert!(
                        !judge_grads(&[fault], &expected),
                        "{family} {} shifted-coordinate fault",
                        scenario.name
                    );
                }
            }
        }
    }
}

#[test]
fn half_singleton_copy_keeps_negative_zero_and_overlap_rounds_each_add() {
    for family in ["select", "index", "unfold", "iter_axis"] {
        for scenario in scenarios(family).into_iter().filter(|scenario| {
            matches!(scenario.dtype, "f16" | "bf16") && scenario.name.ends_with("singleton")
        }) {
            let expected = gradients(
                &scenario.fixture(),
                scenario.oracle_family(),
                (&scenario.attributes(), &scenario.seed()),
            );
            let GradSlot::Defined(gradient) = &expected[0] else {
                unreachable!()
            };
            assert_eq!(gradient.bytes(), 0x8000u16.to_le_bytes());
        }
    }

    for scenario in scenarios("unfold")
        .into_iter()
        .filter(|scenario| scenario.cancellation)
    {
        let expected = gradients(
            &scenario.fixture(),
            "unfold",
            (&scenario.attributes(), &scenario.seed()),
        );
        let GradSlot::Defined(gradient) = &expected[0] else {
            unreachable!()
        };

        let one = if scenario.dtype == "f16" {
            0x3c00u16
        } else {
            0x3f80u16
        };
        assert_eq!(&gradient.bytes()[4..6], 0u16.to_le_bytes());

        // ATen v2.14.0 UnfoldBackwardKernel.cpp accumulates scalar_t +=. A
        // single-rounded F32 fold returns one and must fail the staged oracle.
        let mut native_rounding = gradient.bytes().to_vec();
        native_rounding[4..6].copy_from_slice(&one.to_le_bytes());
        assert!(!judge_grads(
            &[GradSlot::Defined(EncodedTensor::new(
                gradient.shape().to_vec(),
                native_rounding
            ))],
            &expected
        ));
    }
}

#[test]
fn f64_primal_markers_keep_bits_beyond_f32_and_complex_seeds_keep_imaginary_parts() {
    for family in ["select", "index", "unfold", "iter_axis"] {
        for scenario in scenarios(family)
            .into_iter()
            .filter(|scenario| scenario.name.ends_with("tail"))
        {
            let seed = scenario.seed();

            if scenario.dtype == "f64" {
                let fixture = scenario.fixture();
                let bytes = &fixture.bases()[0].bytes()[..8];
                let sample = f64::from_le_bytes(bytes.try_into().unwrap());
                assert_ne!(sample, f64::from(sample as f32));
            }
            if scenario.dtype == "c128" {
                assert_eq!(
                    &seed.bytes()[8..16],
                    (-0.25f64 + 2f64.powi(-36)).to_le_bytes()
                );
            }
            if scenario.dtype == "c64" {
                assert_eq!(&seed.bytes()[4..8], (-0.25f32).to_le_bytes());
            }
        }
    }
}

#[test]
fn bool_and_integer_index_views_are_exact_bytes_and_reference_gaps_are_named() {
    use crate::correctness::{CheckKind, ObligationKind};

    let fixed: Vec<_> = scenarios("index")
        .into_iter()
        .filter(|scenario| !scenario.differentiable())
        .collect();
    assert_eq!(fixed.len(), 11 * 8);

    for scenario in &fixed {
        let fixture = scenario.fixture();
        // Bool and integer tensors cannot require a gradient, so no leaf is requested.
        assert_eq!(fixture.tensors()[0].leaf_id(), None, "{}", scenario.name);
        let expected = output(&fixture, "index", &scenario.attributes());
        let width = crate::fixture::width_of_name(scenario.dtype);
        assert_eq!(
            expected.bytes().len(),
            scenario.output_shape.iter().product::<usize>() * width
        );

        let row = scenario.row(0);
        let gap = matches!(scenario.dtype, "i128" | "u128");
        assert_eq!(row.kind() == ObligationKind::ReferenceGap, gap);
        assert_eq!(
            row.checks().contains(&CheckKind::ForwardValues),
            !gap,
            "{}",
            scenario.name
        );
        assert!(!row.checks().contains(&CheckKind::Vjp));
    }

    // Bool alternates and the packed integer ramp is distinct, so a transposed or
    // reversed coordinate changes the selected bytes.
    let strided = fixed
        .iter()
        .find(|scenario| scenario.dtype == "u8" && scenario.name.ends_with("_tail"))
        .expect("u8 tail");
    let expected = output(&strided.fixture(), "index", &strided.attributes());
    assert_eq!(expected.bytes(), [1, 3, 5, 7, 9, 11, 13, 15, 17]);
}
