//! Layouts, forced kernels and worker teams: the classifications over packed, transposed and
//! broadcast operands against the component rule, and the logical operations on mixed dtypes.
use train_station::kernel::DispatchMode;
use train_station::{Bool, C64, F64_DTYPE, Tensor};

use super::{complex_tensor, on_runtimes, tensor};

fn bools(tensor: &Tensor) -> Vec<bool> {
    tensor
        .to_vec::<Bool>()
        .unwrap()
        .into_iter()
        .map(Bool::to_bool)
        .collect()
}

/// `rows * columns` values cycling through special values (NaN, both infinities, zeros, finite).
fn cycle(count: usize) -> Vec<f64> {
    let special = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        1.5,
        -2.0,
    ];
    (0..count).map(|index| special[(index * 3) % 7]).collect()
}

#[test]
fn f64_classes_follow_the_value_over_a_team_and_a_transposed_view() {
    let (rows, columns) = (130, 257);
    let values = cycle(rows * columns);
    on_runtimes(&DispatchMode::automatic(), || {
        let packed = tensor(&values, &[rows, columns], &F64_DTYPE);
        let transposed = packed.transpose(0, 1).unwrap();

        for (class, rule) in [
            ("isnan", f64::is_nan as fn(f64) -> bool),
            ("isinf", f64::is_infinite),
            ("isfinite", f64::is_finite),
        ] {
            let call = |input: &Tensor| {
                match class {
                    "isnan" => input.isnan(),
                    "isinf" => input.isinf(),
                    _ => input.isfinite(),
                }
                .unwrap()
            };

            let want: Vec<bool> = values.iter().map(|&value| rule(value)).collect();
            assert_eq!(bools(&call(&packed)), want, "{class} packed");
            let want_transposed: Vec<bool> = (0..columns)
                .flat_map(|column| (0..rows).map(move |row| (row, column)))
                .map(|(row, column)| rule(values[row * columns + column]))
                .collect();

            let out = call(&transposed);
            assert_eq!(out.shape(), &[columns, rows]);
            assert_eq!(bools(&out), want_transposed, "{class} transposed");
        }
    });
}

#[test]
fn complex_classes_follow_either_component_over_a_team() {
    let count = 130 * 257;
    let real = cycle(count);
    let imaginary: Vec<f64> = (0..count)
        .map(|index| real[(index * 5 + 1) % count])
        .collect();

    on_runtimes(&DispatchMode::automatic(), || {
        let input = complex_tensor(&real, &imaginary, "c64")
            .reshape(&[130, 257])
            .unwrap();
        let pairs = || real.iter().zip(&imaginary);
        let nan: Vec<bool> = pairs().map(|(a, b)| a.is_nan() || b.is_nan()).collect();
        let inf: Vec<bool> = pairs()
            .map(|(a, b)| a.is_infinite() || b.is_infinite())
            .collect();
        let finite: Vec<bool> = pairs()
            .map(|(a, b)| a.is_finite() && b.is_finite())
            .collect();

        assert_eq!(bools(&input.isnan().unwrap()), nan);
        assert_eq!(bools(&input.isinf().unwrap()), inf);
        assert_eq!(bools(&input.isfinite().unwrap()), finite);

        let truthy: Vec<bool> = pairs().map(|(a, b)| *a != 0.0 || *b != 0.0).collect();
        let falsy: Vec<bool> = truthy.iter().map(|&bit| !bit).collect();
        assert_eq!(bools(&input.logical_not().unwrap()), falsy);
    });
}

#[test]
fn forced_wide_kernels_agree_with_the_rule() {
    let values = cycle(1000);
    let zeros = vec![0.0; 1000];
    for (name, class) in [
        ("isnan_wide_cpu", 0),
        ("isinf_wide_cpu", 1),
        ("isfinite_wide_cpu", 2),
    ] {
        on_runtimes(&DispatchMode::force(name, "1.0.0"), || {
            let input = tensor(&values, &[1000], &F64_DTYPE);

            let got = bools(
                &match class {
                    0 => input.isnan(),
                    1 => input.isinf(),
                    _ => input.isfinite(),
                }
                .unwrap(),
            );

            let want: Vec<bool> = values
                .iter()
                .map(|&v| match class {
                    0 => v.is_nan(),
                    1 => v.is_infinite(),
                    _ => v.is_finite(),
                })
                .collect();

            assert_eq!(got, want, "{name}");
        });
    }

    for (name, class) in [
        ("isnan_complex_cpu", 0),
        ("isinf_complex_cpu", 1),
        ("isfinite_complex_cpu", 2),
    ] {
        on_runtimes(&DispatchMode::force(name, "1.0.0"), || {
            let input = complex_tensor(&zeros, &values, "c128");

            let got = bools(
                &match class {
                    0 => input.isnan(),
                    1 => input.isinf(),
                    _ => input.isfinite(),
                }
                .unwrap(),
            );

            let want: Vec<bool> = values
                .iter()
                .map(|&v| match class {
                    0 => v.is_nan(),
                    1 => v.is_infinite(),
                    _ => v.is_finite(),
                })
                .collect();

            assert_eq!(got, want, "{name}");
        });
    }
}

#[test]
fn logical_results_are_detached_and_mixed_dtypes_broadcast() {
    on_runtimes(&DispatchMode::automatic(), || {
        let left = Tensor::from_slice(&[0.0f32, f32::NAN, 2.0])
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter([C64::new(0.0, 0.0), C64::new(0.0, 1.0)], &[2, 1]).unwrap();

        let both = left.logical_and(&right).unwrap();
        assert_eq!(both.shape(), &[2, 3]);
        assert_eq!(bools(&both), [false, false, false, false, true, true]);

        let either = left.logical_or(&right).unwrap();
        assert_eq!(bools(&either), [false, true, true, true, true, true]);

        // A Bool result is not differentiable: it cannot become a leaf either.
        assert!(both.requires_grad(true).is_err());
        assert!(either.requires_grad(true).is_err());
    });
}
