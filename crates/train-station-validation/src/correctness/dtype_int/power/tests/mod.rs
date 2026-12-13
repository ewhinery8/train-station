use crate::correctness::dtype_int::tests::run;
use crate::correctness::dtype_int::{Expect, result_dtype, seed_case};

#[test]
fn scalar_power_cases_keep_integer_attributes_and_check_float_promotion() {
    let mut integral = 0;
    let mut floating = 0;
    let mut refusals = 0;
    let mut boolean = 0;

    for scenario in super::scenarios("pow_scalar_int") {
        let case = seed_case("pow_scalar_int", &scenario).unwrap();

        match (run(&case), scenario.expect) {
            (Ok(actual), Expect::Value { bytes, .. }) => {
                assert_eq!(actual, bytes, "{}", case.case_id);
                if case.attributes.len() == 8 {
                    assert_eq!(result_dtype(&case), Some("f32"));
                    floating += 1;
                } else if case.attributes.len() == 2 {
                    assert_eq!(result_dtype(&case), Some("bool"));
                    boolean += 1;
                    if !bytes.is_empty() {
                        let mut fault = case.clone();
                        fault.attributes = f64::from(case.attributes[0]).to_le_bytes().to_vec();
                        assert_ne!(run(&fault).unwrap(), bytes, "lost Bool scalar class");
                    }
                } else {
                    assert_eq!(case.attributes.len(), 9);
                    assert_eq!(case.attributes[8], 1);
                    integral += 1;
                }
            }
            (Err(error), Expect::Error { kind, .. }) => {
                assert_eq!(error.operation_kind(), Some(kind), "{}", case.case_id);
                refusals += 1;
            }
            _ => panic!("wrong scalar power outcome: {}", case.case_id),
        }
    }

    assert_eq!((integral, floating, boolean, refusals), (40, 10, 6, 16));
}
