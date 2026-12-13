//! Catalog, hand-checked oracle values, fault sensitivity and native acceptance of the
//! `dtype=` obligations.

use std::collections::BTreeSet;

use super::{
    DtypeArg, OPERATIONS, cases, close, close_grads, decode, encode, families, family_of,
    ledger_rows, scenarios,
};
use crate::worker::{EncodedTensor, GradSlot};

fn scenario(
    operation: &'static str,
    pair: (&'static str, &'static str),
    layout: &'static str,
) -> DtypeArg {
    DtypeArg {
        operation,
        input: pair.0,
        output: pair.1,
        layout,
        gradient: false,
    }
}

#[test]
fn every_operation_has_pairs_edge_fixtures_vjps_cases_and_unique_rows() {
    let mut ids = BTreeSet::new();
    for (operation, family) in OPERATIONS.into_iter().zip(families()) {
        assert_eq!(family_of(operation), Some(family));
        let all = scenarios(family);
        let pairs: BTreeSet<_> = all.iter().map(|case| (case.input, case.output)).collect();
        assert_eq!(
            pairs.len(),
            if operation == "norm" {
                5
            } else if matches!(operation, "sum_dims" | "mean" | "product") {
                4
            } else {
                3
            }
        );

        // Cover empty, singleton and tail shapes; extreme values; NaN, infinity and overflow.
        for (input, output) in pairs {
            if (input, output) == ("f64", "f64") {
                let shapes: BTreeSet<_> = all
                    .iter()
                    .filter(|case| (case.input, case.output) == (input, output))
                    .map(|case| (case.layout, case.gradient))
                    .collect();
                assert_eq!(shapes.len(), 6);

                for layout in ["n10_scalar", "n10_heap_rank", "n10_large_empty"] {
                    assert!(shapes.contains(&(layout, false)));
                    assert!(shapes.contains(&(layout, true)));
                }

                continue;
            }

            let layouts: BTreeSet<_> = all
                .iter()
                .filter(|case| (case.input, case.output) == (input, output) && !case.gradient)
                .map(|case| case.layout)
                .collect();

            for layout in ["empty", "singleton", "tail", "extreme"] {
                assert!(layouts.contains(layout), "{family} {input} {layout}");
            }

            assert_eq!(layouts.contains("nan"), input != "i64");

            let gradients = all
                .iter()
                .filter(|case| (case.input, case.output) == (input, output) && case.gradient)
                .count();
            assert_eq!(
                gradients,
                if input.starts_with('c') {
                    5
                } else {
                    usize::from(input != "i64")
                }
            );

            if input.starts_with('c') {
                for layout in [
                    "n10_scalar",
                    "n10_heap_rank",
                    "n10_mixed_axes",
                    "n10_large_empty",
                ] {
                    for gradient in [false, true] {
                        assert!(all.iter().any(|case| (
                            case.input,
                            case.output,
                            case.layout,
                            case.gradient
                        ) == (input, output, layout, gradient)));
                    }
                }
            }
        }

        assert_eq!(cases(family).len(), all.len());
        for case in &all {
            case.fixture().encode().unwrap();
            assert_eq!(case.forward().shape(), case.output_shape());
            assert!(ids.insert(case.row_ledger().id().to_string()));
        }
    }

    assert_eq!(ids.len(), ledger_rows().len());
}

#[test]
fn oracle_values_match_hand_computation() {
    let pair = ("f32", "f64");

    // 3e38 + 3e38 overflows F32 but not the requested F64.
    let wide = f64::from(3.0e38f32);
    assert_eq!(
        scenario("sum_dims", pair, "extreme").expected(),
        [2.0 * wide]
    );
    assert_eq!(
        scenario("product", pair, "extreme").expected(),
        [wide * wide]
    );
    assert_eq!(scenario("mean", pair, "extreme").expected(), [wide / 2.0]);
    assert_eq!(
        scenario("cumsum", pair, "extreme").expected(),
        [wide, 2.0 * wide, 2.0 * wide, 2.0 * wide]
    );

    // 3-4-12 triple spread over three tail blocks.
    assert_eq!(scenario("norm", pair, "tail").expected(), [13.0; 3]);
    assert_eq!(scenario("sum_dims", pair, "empty").expected(), [0.0]);
    assert_eq!(scenario("product", pair, "empty").expected(), [1.0]);
    assert!(scenario("mean", pair, "empty").expected()[0].is_nan());
    assert!(scenario("softmax", pair, "empty").expected().is_empty());

    // I64 converts to F32 in the load: i64::MAX is 2^63 and the products overflow to infinity.
    assert_eq!(
        scenario("product", ("i64", "f32"), "extreme").expected(),
        [f64::INFINITY]
    );
    assert_eq!(
        scenario("sum_dims", ("i64", "f32"), "extreme").expected(),
        [0.0]
    );

    // Half sums widen: 2 * 65504 + 2.5 is exact in F32.
    assert_eq!(
        scenario("sum_dims", ("f16", "f32"), "extreme").expected(),
        [131_010.5]
    );

    for operation in ["softmax", "log_softmax"] {
        let row = scenario(operation, pair, "nan").expected();
        assert!(row.iter().all(|value| value.is_nan()), "{operation}");
        let uniform = scenario(operation, pair, "extreme").expected();
        assert_eq!(uniform.len(), 4);
        assert!(uniform.iter().all(|value| value.is_finite()));
    }
}

#[test]
fn judges_reject_one_ulp_shape_and_gradient_faults() {
    for case in scenarios("sum_dims_with_dtype")
        .into_iter()
        .chain(scenarios("softmax_with_dtype"))
        .filter(|case| !case.gradient && case.layout == "tail")
    {
        let expected = case.expected();
        assert!(close(case.output, (&expected, &expected), case.tolerance()));
        let mut bytes = encode(case.output, &expected);
        bytes[0] ^= 0x40;
        let faulty = decode(case.output, &bytes);

        // The exact family rejects a single flipped bit; the toleranced family a gross error.
        if case.tolerance() == 0.0 {
            assert!(!close(case.output, (&faulty, &expected), 0.0));
        } else {
            let mut gross = expected.clone();
            gross[0] += 0.25;
            assert!(!close(case.output, (&gross, &expected), case.tolerance()));
        }

        assert!(!close(
            case.output,
            (&expected[1..], &expected),
            case.tolerance()
        ));
    }
    for case in scenarios("log_softmax_with_dtype")
        .into_iter()
        .filter(|case| case.gradient)
    {
        let expected = case.gradients();
        assert!(close_grads(&case, &expected, &expected));

        let GradSlot::Defined(value) = &expected[0] else {
            unreachable!()
        };
        let mut values = decode(case.input, value.bytes());
        values[0] += 0.5;

        let fault = vec![GradSlot::Defined(EncodedTensor::new(
            value.shape().to_vec(),
            encode(case.input, &values),
        ))];

        assert!(!close_grads(&case, &fault, &expected));
        assert!(!close_grads(&case, &[GradSlot::Unused], &expected));
    }
}

#[cfg(feature = "libtorch-reference")]
#[test]
fn native_dtype_argument_forward_and_seeded_vjps_match_the_oracle() {
    use crate::worker::{CaseRequest, ProtocolLimits, RunKind, WorkerOutcome};

    let mut checked = 0;
    for family in families() {
        for scenario in scenarios(family) {
            let mut request = CaseRequest::new(
                scenario.name(),
                (
                    cases(family)[0].contract.name(),
                    cases(family)[0].contract.semantic_version(),
                ),
                (scenario.attributes(), scenario.fixture().encode().unwrap()),
            );

            if scenario.gradient {
                request = request
                    .with_run_kind(RunKind::Vjp)
                    .with_seed(scenario.seed());
            }

            let native =
                crate::worker::probe_native_case(&request, ProtocolLimits::DEFAULT).unwrap();

            let (outputs, grads) = match native {
                WorkerOutcome::Outputs(outputs) => (outputs, Vec::new()),
                WorkerOutcome::Checked { outputs, grads, .. } => (outputs, grads),
                other => panic!("{}: {other:?}", scenario.name()),
            };

            let [output] = outputs.as_slice() else {
                panic!("{}: one output", scenario.name());
            };

            assert_eq!(output.shape(), scenario.output_shape());
            assert!(
                close(
                    scenario.result_dtype(),
                    (
                        &decode(scenario.result_dtype(), output.bytes()),
                        &scenario.expected()
                    ),
                    scenario.tolerance().max(2.0)
                ),
                "{}",
                scenario.name()
            );

            if scenario.gradient {
                assert!(
                    close_grads(&scenario, &grads, &scenario.gradients()),
                    "{}",
                    scenario.name()
                );
            }

            checked += 1;
        }
    }

    assert_eq!(checked, scenarios_total());
}

#[cfg(feature = "libtorch-reference")]
fn scenarios_total() -> usize {
    families().into_iter().flat_map(scenarios).count()
}
