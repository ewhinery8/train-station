//! S17.81 saved-input F32 slope accuracy, separate from compatibility with native autograd.

use train_station::{BackwardOptions, Tensor};

use crate::correctness::oracle::tests::test_support::{Threading, isas};
use crate::correctness::oracle::{OracleStatus, score_vjp};

fn inputs() -> Vec<f32> {
    let mut values: Vec<_> = (-3328..=3328).map(|index| index as f32 / 32.0).collect();

    // Adjacent inputs straddle the SiLU derivative's zero, where absolute error is
    // inadequate. Tail inputs include normal/subnormal slope transitions for both ops.
    for center in [
        -1.278_464_6f32,
        -104.0,
        -103.0,
        -88.0,
        -87.0,
        16.0,
        17.0,
        88.0,
    ] {
        for displacement in -8i64..=8 {
            values.push(f32::from_bits(
                (i64::from(center.to_bits()) + displacement) as u32,
            ));
        }
    }

    values.extend([
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
    ]);

    values
}

fn sweep(family: &str) {
    let values = inputs();
    let seeds: Vec<_> = (0..values.len())
        .map(|index| (index % 7 + 1) as f32 * if index % 2 == 0 { 0.25 } else { -0.5 })
        .collect();
    let shapes = [vec![values.len()]];
    let mut baseline = None;
    let zero = values.iter().position(|&value| value == 0.0).unwrap();
    assert_eq!(values.len(), 6798);

    for (isa, runtime) in isas(Threading::CallerOnly) {
        let candidate = runtime.enter(|| {
            let input = Tensor::from_slice(&values)
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let output = match family {
                "sigmoid" => input.sigmoid().unwrap(),
                "silu" => input.silu().unwrap(),
                _ => unreachable!(),
            };
            output
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(Tensor::from_slice(&seeds).unwrap())
                        .with_retain(false),
                )
                .unwrap();
            input.grad().unwrap().to_vec::<f32>().unwrap()
        });

        let observed = [Some(candidate.clone())];
        let score = score_vjp(
            family,
            std::slice::from_ref(&values),
            &shapes,
            &[],
            &seeds,
            &observed,
            &[true],
        );

        assert_eq!(
            score.status(),
            OracleStatus::Pass,
            "{family}/{isa}: {score:?}"
        );
        assert!(score.max_ulp().is_some_and(|ulp| ulp <= 2), "{score:?}");
        assert_eq!(score.ulp_histogram().unwrap().total(), values.len() as u64);

        let bits: Vec<_> = candidate.iter().map(|value| value.to_bits()).collect();

        if let Some(expected) = &baseline {
            assert_eq!(&bits, expected, "{family}/{isa}");
        } else {
            baseline = Some(bits);
        }

        // Eight ULP exceed the existing two-ULP cell bound even if the candidate
        // starts at the opposite allowed edge. Never loosen the checker for this sweep.
        let mut fault = candidate;
        fault[zero] = f32::from_bits(fault[zero].to_bits() + 8);
        let score = score_vjp(
            family,
            std::slice::from_ref(&values),
            &shapes,
            &[],
            &seeds,
            &[Some(fault)],
            &[true],
        );
        assert_eq!(
            score.status(),
            OracleStatus::Fail,
            "{family}/{isa}: {score:?}"
        );
    }
}

#[test]
fn sigmoid_seeded_vjp_sweep_meets_the_cell_bound_and_rejects_faults() {
    sweep("sigmoid");
}

#[test]
fn silu_seeded_vjp_sweep_meets_the_cell_bound_and_rejects_faults() {
    sweep("silu");
}
