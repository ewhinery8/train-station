use super::{diverges_from_libtorch, scenarios};
use crate::correctness::dtype_complex::{self, FAMILIES};

fn names(family: &str, order: u32) -> Vec<String> {
    dtype_complex::scenarios(family)
        .into_iter()
        .map(|scenario| scenario.name)
        .filter(|name| name.contains("_edge_") && diverges_from_libtorch(family, name, order))
        .collect()
}

#[test]
fn every_family_gets_its_edge_fixtures_and_only_add_sub_and_mul_do() {
    for family in FAMILIES {
        for narrow in [true, false] {
            let count = scenarios(family, narrow).len();
            let expected = match *family {
                "add" | "sub" | "mul" => 10,
                _ => 0,
            };
            assert_eq!(count, expected, "{family} narrow {narrow}");
        }
    }
}

#[test]
fn the_rank_nine_fixture_is_above_the_inline_rank_and_four_shapes_are_empty() {
    let rows = scenarios("mul", false);
    let rank9 = rows
        .iter()
        .find(|row| row.name.ends_with("edge_rank9"))
        .expect("rank9");
    assert!(rank9.seed.shape().len() > 8);

    let empty = rows
        .iter()
        .filter(|row| row.name.contains("edge_empty"))
        .inspect(|row| assert!(row.seed.shape().contains(&0) && row.seed.bytes().is_empty()))
        .count();
    assert_eq!(empty, 4);
}

/// The seven retained rows have exact native position counterexamples in the complex execution
/// tests; the original twelve alpha forward rows now require native parity.
#[test]
fn the_libtorch_divergent_rows_are_the_observed_ones() {
    assert_eq!(names("add", 0).len(), 0);
    assert_eq!(names("sub", 0).len(), 0);
    assert_eq!(names("sub", 1).len(), 4);
    assert_eq!(names("add", 1).len(), 0);
    assert_eq!(names("mul", 1).len(), 0);

    let mul = names("mul", 0);
    assert_eq!(mul.len(), 3);
    assert!(mul.iter().all(|name| {
        name.ends_with("overflow_scaling") || name.ends_with("c128_edge_subnormal")
    }));

    for family in ["div", "square", "sum", "sum_dims", "matmul"] {
        assert!(!diverges_from_libtorch(family, "complex_c64_edge_lanes", 0));
    }
}

#[test]
fn every_original_b01d_row_has_its_specific_disposition() {
    use crate::correctness::{ObligationKind, ReferenceNote};

    let mut corrected = 0;
    let mut retained = 0;

    for family in ["add", "sub", "mul"] {
        for scenario in dtype_complex::scenarios(family) {
            for order in [0, 1] {
                let alpha = matches!(family, "add" | "sub")
                    && order == 0
                    && ["edge_lanes", "edge_grid", "edge_subnormal"]
                        .iter()
                        .any(|suffix| scenario.name.ends_with(suffix));
                let exception = diverges_from_libtorch(family, &scenario.name, order);

                if !alpha && !exception {
                    continue;
                }

                let (kind, reference, checks) = dtype_complex::obligation(family, &scenario, order);
                if alpha {
                    assert_eq!(
                        (kind, reference),
                        (ObligationKind::SupportedDomain, ReferenceNote::Available)
                    );
                    assert!(checks.contains(&crate::correctness::CheckKind::ForwardValues));
                    corrected += 1;
                } else {
                    assert_eq!(
                        (kind, reference),
                        (
                            ObligationKind::WorkspaceDivergence,
                            ReferenceNote::Unavailable
                        )
                    );
                    assert!(!checks.contains(&crate::correctness::CheckKind::ForwardValues));
                    assert!(!checks.contains(&crate::correctness::CheckKind::Vjp));
                    retained += 1;
                }
            }
        }
    }

    assert_eq!((corrected, retained), (12, 7));
}

/// Literal finite and infinite first-operand controls retain their expected coordinates.
#[test]
fn the_expectation_includes_the_complex_alpha_product() {
    let row = scenarios("add", false)
        .into_iter()
        .find(|row| row.name.ends_with("edge_first_lanes"))
        .expect("first lanes");

    let values: Vec<f64> = row
        .output
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect();

    // Lane 0 is (0, 0) + (1, -2); lane 4 is (0, inf) + (1, -2), infinite in the imaginary part.
    assert_eq!((values[0], values[1]), (1.0, -2.0));
    assert_eq!((values[8], values[9]), (1.0, f64::INFINITY));
}

#[test]
fn alpha_special_values_and_legacy_component_faults_are_distinguished() {
    use super::Components;
    for is_narrow in [true, false] {
        let math = Components { is_narrow };
        let scaled = math.product((1.0, 0.0), (5.0, f64::INFINITY));
        let result = math.sum((1.0, 2.0), scaled);

        assert!(result.0.is_nan());
        assert_eq!(result.1, f64::INFINITY);
        assert!(!result.0.eq(&6.0));

        let seed = (0.0f64, -0.0f64);
        let gradient = (-seed.0, -seed.1);
        assert_eq!(gradient.0.to_bits(), (-0.0f64).to_bits());
        assert_eq!(gradient.1.to_bits(), 0.0f64.to_bits());
        assert_ne!(gradient.0.to_bits(), (0.0f64 - seed.0).to_bits());
    }
}
