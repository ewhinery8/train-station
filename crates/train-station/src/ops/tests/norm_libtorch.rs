//! `norm` VJP against LibTorch 2.14 `linalg.vector_norm` at finite and nonfinite lanes,
//! orders and seeds. Each row is `lanes order seed gradient-bits`, recorded from the
//! installed LibTorch with the maintainers' `ts32-norm-vjp/norm_probe.cpp` probe (not in the
//! repository).
//! `0` marks the undefined `p = 0` gradient, which accumulates as zero.

use crate::ops::NormOptions;
use crate::tensor::Tensor;

const LIBTORCH: &[&str] = &[
    "1,inf 0 1 0",
    "1,inf 0 inf 0",
    "1,inf 0 nan 0",
    "1,inf 0.5 1 7f800000,ffc00000",
    "1,inf 0.5 inf 7f800000,ffc00000",
    "1,inf 0.5 nan 7fc00000,7fc00000",
    "1,inf 1 1 3f800000,3f800000",
    "1,inf 1 inf 7f800000,7f800000",
    "1,inf 1 nan 7fc00000,7fc00000",
    "1,inf 1.5 1 00000000,ffc00000",
    "1,inf 1.5 inf ffc00000,ffc00000",
    "1,inf 1.5 nan 7fc00000,7fc00000",
    "1,inf 2 1 00000000,ffc00000",
    "1,inf 2 inf ffc00000,ffc00000",
    "1,inf 2 nan 7fc00000,ffc00000",
    "1,inf 3 1 00000000,ffc00000",
    "1,inf 3 inf ffc00000,ffc00000",
    "1,inf 3 nan 7fc00000,7fc00000",
    "1,inf inf 1 00000000,3f800000",
    "1,inf inf inf ffc00000,7f800000",
    "1,inf inf nan 7fc00000,7fc00000",
    "1,inf -inf 1 3f800000,00000000",
    "1,inf -inf inf 7f800000,ffc00000",
    "1,inf -inf nan 7fc00000,7fc00000",
    "1,inf -1 1 3f800000,00000000",
    "1,inf -1 inf 7f800000,ffc00000",
    "1,inf -1 nan 7fc00000,7fc00000",
    "1,nan 0 1 0",
    "1,nan 0 inf 0",
    "1,nan 0.5 1 7fc00000,7fc00000",
    "1,nan 0.5 inf 7fc00000,7fc00000",
    "1,nan 1 1 3f800000,00000000",
    "1,nan 1 inf 7f800000,ffc00000",
    "1,nan 1.5 1 7fc00000,7fc00000",
    "1,nan 1.5 inf 7fc00000,7fc00000",
    "1,nan 2 1 7fc00000,7fc00000",
    "1,nan 2 inf 7fc00000,7fc00000",
    "1,nan 3 1 7fc00000,7fc00000",
    "1,nan 3 inf 7fc00000,7fc00000",
    "1,nan inf 1 00000000,00000000",
    "1,nan inf inf ffc00000,ffc00000",
    "1,nan -inf 1 00000000,00000000",
    "1,nan -inf inf ffc00000,ffc00000",
    "1,nan -1 1 7fc00000,7fc00000",
    "1,nan -1 inf 7fc00000,7fc00000",
    "1e30,1e30 0 1 0",
    "1e30,1e30 0 inf 0",
    "1e30,1e30 0.5 1 40000000,40000000",
    "1e30,1e30 0.5 inf 7f800000,7f800000",
    "1e30,1e30 1 1 3f800000,3f800000",
    "1e30,1e30 1 inf 7f800000,7f800000",
    "1e30,1e30 1.5 1 00000000,00000000",
    "1e30,1e30 1.5 inf ffc00000,ffc00000",
    "1e30,1e30 2 1 00000000,00000000",
    "1e30,1e30 2 inf ffc00000,ffc00000",
    "1e30,1e30 3 1 ffc00000,ffc00000",
    "1e30,1e30 3 inf ffc00000,ffc00000",
    "1e30,1e30 inf 1 3f000000,3f000000",
    "1e30,1e30 inf inf 7f800000,7f800000",
    "1e30,1e30 -inf 1 3f000000,3f000000",
    "1e30,1e30 -inf inf 7f800000,7f800000",
    "1e30,1e30 -1 1 ffc00000,ffc00000",
    "1e30,1e30 -1 inf ffc00000,ffc00000",
    "0,0 0 1 0",
    "0,0 0 inf 0",
    "0,0 0.5 1 00000000,00000000",
    "0,0 0.5 inf ffc00000,ffc00000",
    "0,0 1 1 00000000,00000000",
    "0,0 1 inf ffc00000,ffc00000",
    "0,0 1.5 1 00000000,00000000",
    "0,0 1.5 inf 00000000,00000000",
    "0,0 2 1 00000000,00000000",
    "0,0 2 inf ffc00000,ffc00000",
    "0,0 3 1 00000000,00000000",
    "0,0 3 inf 00000000,00000000",
    "0,0 inf 1 00000000,00000000",
    "0,0 inf inf ffc00000,ffc00000",
    "0,0 -inf 1 00000000,00000000",
    "0,0 -inf inf ffc00000,ffc00000",
    "0,0 -1 1 00000000,00000000",
    "0,0 -1 inf ffc00000,ffc00000",
    "1,-2,0,3 0 1 0",
    "1,-2,0,3 0 inf 0",
    "1,-2,0,3 0.5 1 4084ae33,c03ba375,00000000,401934ca",
    "1,-2,0,3 0.5 inf 7f800000,ff800000,ffc00000,7f800000",
    "1,-2,0,3 1 1 3f800000,bf800000,00000000,3f800000",
    "1,-2,0,3 1 inf 7f800000,ff800000,ffc00000,7f800000",
    "1,-2,0,3 1.5 1 3ef5eb96,bf2de452,00000000,3f54f923",
    "1,-2,0,3 1.5 inf 7f800000,ff800000,ffc00000,7f800000",
    "1,-2,0,3 2 1 3e88d677,bf08d677,00000000,3f4d41b2",
    "1,-2,0,3 2 inf 7f800000,ff800000,ffc00000,7f800000",
    "1,-2,0,3 3 1 3dbbd7cc,bebbd7cc,00000000,3f5352c6",
    "1,-2,0,3 3 inf 7f800000,ff800000,ffc00000,7f800000",
    "1,-2,0,3 inf 1 00000000,80000000,00000000,3f800000",
    "1,-2,0,3 inf inf ffc00000,ffc00000,ffc00000,7f800000",
    "1,-2,0,3 -inf 1 00000000,80000000,00000000,00000000",
    "1,-2,0,3 -inf inf ffc00000,ffc00000,ffc00000,ffc00000",
    "1,-2,0,3 -1 1 00000000,80000000,00000000,00000000",
    "1,-2,0,3 -1 inf ffc00000,ffc00000,ffc00000,ffc00000",
    "3,4 0 1 0",
    "3,4 0 inf 0",
    "3,4 0 nan 0",
    "3,4 0.5 1 4009e69d,3feed9ec",
    "3,4 0.5 inf 7f800000,7f800000",
    "3,4 0.5 nan 7fc00000,7fc00000",
    "3,4 1 1 3f800000,3f800000",
    "3,4 1 inf 7f800000,7f800000",
    "3,4 1 nan 7fc00000,7fc00000",
    "3,4 1.5 1 3f3ba308,3f58aa14",
    "3,4 1.5 inf 7f800000,7f800000",
    "3,4 1.5 nan 7fc00000,7fc00000",
    "3,4 2 1 3f19999a,3f4ccccd",
    "3,4 2 inf 7f800000,7f800000",
    "3,4 2 nan 7fc00000,7fc00000",
    "3,4 3 1 3ee3c38e,3f4a74f0",
    "3,4 3 inf 7f800000,7f800000",
    "3,4 3 nan 7fc00000,7fc00000",
    "3,4 inf 1 00000000,3f800000",
    "3,4 inf inf ffc00000,7f800000",
    "3,4 inf nan 7fc00000,7fc00000",
    "3,4 -inf 1 3f800000,00000000",
    "3,4 -inf inf 7f800000,ffc00000",
    "3,4 -inf nan 7fc00000,7fc00000",
    "3,4 -1 1 3ea72f04,3e3c14e4",
    "3,4 -1 inf 7f800000,7f800000",
    "3,4 -1 nan 7fc00000,7fc00000",
    "inf,inf 0 1 0",
    "inf,inf 0 inf 0",
    "inf,inf 0.5 1 ffc00000,ffc00000",
    "inf,inf 0.5 inf ffc00000,ffc00000",
    "inf,inf 1 1 3f800000,3f800000",
    "inf,inf 1 inf 7f800000,7f800000",
    "inf,inf 1.5 1 ffc00000,ffc00000",
    "inf,inf 1.5 inf ffc00000,ffc00000",
    "inf,inf 2 1 ffc00000,ffc00000",
    "inf,inf 2 inf ffc00000,ffc00000",
    "inf,inf 3 1 ffc00000,ffc00000",
    "inf,inf 3 inf ffc00000,ffc00000",
    "inf,inf inf 1 3f000000,3f000000",
    "inf,inf inf inf 7f800000,7f800000",
    "inf,inf -inf 1 3f000000,3f000000",
    "inf,inf -inf inf 7f800000,7f800000",
    "inf,inf -1 1 ffc00000,ffc00000",
    "inf,inf -1 inf ffc00000,ffc00000",
    "-inf,1 0 1 0",
    "-inf,1 0 inf 0",
    "-inf,1 0.5 1 ffc00000,7f800000",
    "-inf,1 0.5 inf ffc00000,7f800000",
    "-inf,1 1 1 bf800000,3f800000",
    "-inf,1 1 inf ff800000,7f800000",
    "-inf,1 1.5 1 ffc00000,00000000",
    "-inf,1 1.5 inf ffc00000,ffc00000",
    "-inf,1 2 1 ffc00000,00000000",
    "-inf,1 2 inf ffc00000,ffc00000",
    "-inf,1 3 1 ffc00000,00000000",
    "-inf,1 3 inf ffc00000,ffc00000",
    "-inf,1 inf 1 bf800000,00000000",
    "-inf,1 inf inf ff800000,ffc00000",
    "-inf,1 -inf 1 80000000,3f800000",
    "-inf,1 -inf inf ffc00000,7f800000",
    "-inf,1 -1 1 80000000,3f800000",
    "-inf,1 -1 inf ffc00000,7f800000",
    "0,2 0 1 0",
    "0,2 0 inf 0",
    "0,2 0.5 1 00000000,3f7fffff",
    "0,2 0.5 inf ffc00000,7f800000",
    "0,2 1 1 00000000,3f800000",
    "0,2 1 inf ffc00000,7f800000",
    "0,2 1.5 1 00000000,3f7fffff",
    "0,2 1.5 inf ffc00000,7f800000",
    "0,2 2 1 00000000,3f800000",
    "0,2 2 inf ffc00000,7f800000",
    "0,2 3 1 00000000,3f800000",
    "0,2 3 inf ffc00000,7f800000",
    "0,2 inf 1 00000000,3f800000",
    "0,2 inf inf ffc00000,7f800000",
    "0,2 -inf 1 00000000,00000000",
    "0,2 -inf inf ffc00000,ffc00000",
    "0,2 -1 1 00000000,00000000",
    "0,2 -1 inf ffc00000,ffc00000",
];

fn within(actual: f32, expected: f32) -> bool {
    if expected.is_nan() || actual.is_nan() {
        return expected.is_nan() && actual.is_nan();
    }

    if expected.is_infinite() || actual.is_infinite() || expected == 0.0 {
        return actual == expected;
    }

    let distance = (actual.to_bits() as i64 - expected.to_bits() as i64).abs();
    actual.signum() == expected.signum() && distance <= 4
}

#[test]
fn norm_vjp_matches_libtorch_at_nonfinite_lanes_orders_and_seeds() {
    let mut mismatches = Vec::new();
    for row in LIBTORCH {
        let [lanes, order, seed, bits] = row.split(' ').collect::<Vec<_>>()[..] else {
            panic!("malformed row {row}");
        };

        let lanes: Vec<f32> = lanes.split(',').map(|lane| lane.parse().unwrap()).collect();
        let expected: Vec<f32> = bits
            .split(',')
            .map(|bits| f32::from_bits(u32::from_str_radix(bits, 16).unwrap_or(0)))
            .collect();

        let input = Tensor::from_slice(&lanes)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let options = NormOptions::new(order.parse().unwrap(), Some(Box::new([0])), false);
        let norm = input.norm_dims(&options).unwrap();

        norm.backward_with(crate::gradtrack::BackwardOptions {
            seed: Some(Tensor::scalar(seed.parse::<f32>().unwrap()).unwrap()),
            ..crate::gradtrack::BackwardOptions::default()
        })
        .unwrap();

        let actual = input.grad().unwrap().to_vec::<f32>().unwrap();
        let expected = if bits == "0" {
            vec![0.0; lanes.len()]
        } else {
            expected
        };

        if !actual
            .iter()
            .zip(&expected)
            .all(|(ours, theirs)| within(*ours, *theirs))
        {
            mismatches.push(format!("{row}: ours {actual:?} libtorch {expected:?}"));
        }
    }

    assert!(
        mismatches.is_empty(),
        "{} of {}:\n{}",
        mismatches.len(),
        LIBTORCH.len(),
        mismatches.join("\n")
    );
}

/// `FunctionsManual.cpp::norm_backward` returns an undefined tensor at p=0,
/// independently of storage, input values and seed. The existing LibTorch table
/// records that as `0`; leaf accumulation supplies a dense zero gradient.
#[test]
fn zero_order_undefined_derivative_accumulates_zero_for_f64_and_half() {
    fn check<S: crate::dtype::Element + Copy + std::fmt::Debug + PartialEq>(
        values: &[S],
        seeds: &[S],
        zero: S,
    ) {
        for &seed in seeds {
            let tensor = Tensor::from_slice(values)
                .unwrap()
                .requires_grad(true)
                .unwrap();

            let output = tensor
                .norm_dims(&NormOptions::new(0.0, None, false))
                .unwrap();

            output
                .backward_with(crate::gradtrack::BackwardOptions {
                    seed: Some(Tensor::scalar(seed).unwrap()),
                    ..crate::gradtrack::BackwardOptions::default()
                })
                .unwrap();

            assert_eq!(
                tensor.grad().unwrap().to_vec::<S>().unwrap(),
                vec![zero; values.len()]
            );
        }
    }

    check(
        &[0.0f64, -0.0, 1.0, f64::INFINITY, f64::NAN],
        &[1.0, f64::INFINITY, f64::NAN],
        0.0,
    );
    check(
        &[0.0, -0.0, 1.0, f32::INFINITY, f32::NAN].map(crate::dtype::F16::from_f32),
        &[1.0, f32::INFINITY, f32::NAN].map(crate::dtype::F16::from_f32),
        crate::dtype::F16::from_f32(0.0),
    );
    check(
        &[0.0, -0.0, 1.0, f32::INFINITY, f32::NAN].map(crate::dtype::Bf16::from_f32),
        &[1.0, f32::INFINITY, f32::NAN].map(crate::dtype::Bf16::from_f32),
        crate::dtype::Bf16::from_f32(0.0),
    );
}
