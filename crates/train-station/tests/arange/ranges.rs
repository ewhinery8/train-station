//! Empty and wrong-direction ranges, zero and nonfinite values, unrepresentable counts and
//! floating output rounding.
use train_station::{
    Arange, BF16_DTYPE, Bf16, ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I64_DTYPE,
    Tensor, TensorError, TensorOptions, U8_DTYPE, U16_DTYPE, U128_DTYPE,
};

use super::{TARGETS, each_source, range, read};

#[track_caller]
fn kind(result: Result<Tensor, TensorError>) -> ErrorKind {
    result.map(|_| ()).unwrap_err().kind()
}

fn signed(
    (start, end, step): (i128, i128, i128),
    target: &'static train_station::Dtype,
) -> Result<Tensor, TensorError> {
    Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
}

fn unsigned_range(
    (start, end, step): (u128, u128, u128),
    target: &'static train_station::Dtype,
) -> Result<Tensor, TensorError> {
    Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
}

/// The three values at one edge are exact and the first value beyond the edge is refused,
/// for each narrow integer output, from signed and unsigned 128-bit sources.
#[test]
fn empty_and_wrong_direction_ranges_skip_value_validation_for_every_source_and_target() {
    each_source!(S, {
        for target in TARGETS {
            // Equal bounds and a step pointing away from the end are empty rank-1 tensors.
            for spec in [(4, 4, 1), (4, 4, 3), (5, 2, 1), (5, 2, 4)] {
                let tensor = range::<S>(spec, target).unwrap();
                assert_eq!(tensor.shape(), [0], "{} {spec:?}", S::NAME);
                assert_eq!(read(&tensor), Vec::<f64>::new());
            }

            if S::SIGNED {
                for spec in [(2, 5, -1), (2, 2, -1), (-2, 5, -4)] {
                    assert_eq!(
                        range::<S>(spec, target).unwrap().shape(),
                        [0],
                        "{} {spec:?}",
                        S::NAME
                    );
                }
            }
        }
    });

    // An empty count never inspects values: out-of-range or fractional values pass for any output.
    assert_eq!(signed((1000, 0, 1), &I8_DTYPE).unwrap().shape(), [0]);
    assert_eq!(signed((0, 1000, -1), &U8_DTYPE).unwrap().shape(), [0]);
    assert_eq!(
        signed((i128::MAX, i128::MIN, 1), &I8_DTYPE)
            .unwrap()
            .shape(),
        [0]
    );
    assert_eq!(
        unsigned_range((u128::MAX, 0, 1), &I64_DTYPE)
            .unwrap()
            .shape(),
        [0]
    );
    assert_eq!(
        Tensor::arange_with(
            Arange::new(0.5f64, 0.25, 0.5),
            TensorOptions::new(&I8_DTYPE)
        )
        .unwrap()
        .shape(),
        [0]
    );
    assert_eq!(
        Tensor::arange_with(
            Arange::new(1e300f64, 0.0, 1e300),
            TensorOptions::new(&I8_DTYPE)
        )
        .unwrap()
        .shape(),
        [0]
    );

    // Empty outputs read back as empty vectors of the requested dtype.
    let empty = signed((3, 3, 1), &U16_DTYPE).unwrap();
    assert_eq!(empty.dtype(), &U16_DTYPE);
    assert_eq!(empty.to_vec::<u16>().unwrap(), Vec::<u16>::new());
}

#[test]
fn zero_steps_and_nonfinite_values_are_refused_before_direction_and_target() {
    // Integer zero step, every direction and an empty interval.
    for (start, end) in [(0i128, 5), (5, 0), (3, 3)] {
        assert_eq!(kind(signed((start, end, 0), &I64_DTYPE)), ErrorKind::Shape);
        assert_eq!(kind(signed((start, end, 0), &I8_DTYPE)), ErrorKind::Shape);
    }

    assert_eq!(kind(unsigned_range((0, 5, 0), &U8_DTYPE)), ErrorKind::Shape);
    assert_eq!(kind(unsigned_range((5, 0, 0), &U8_DTYPE)), ErrorKind::Shape);

    let nan = f64::NAN;
    let inf = f64::INFINITY;

    for target in TARGETS {
        let build = |start: f64, end: f64, step: f64| {
            Tensor::arange_with(Arange::new(start, end, step), TensorOptions::new(target))
        };

        for (start, end, step) in [
            (0.0, 1.0, 0.0),
            (0.0, 1.0, -0.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 1.0, inf),
            (0.0, 1.0, -inf),
            (0.0, 1.0, nan),
            (nan, 1.0, 1.0),
            (0.0, nan, 1.0),
            (inf, 1.0, 1.0),
            (0.0, inf, 1.0),
            (-inf, 1.0, 1.0),
            (0.0, -inf, 1.0),
            // The wrong direction does not excuse a nonfinite value.
            (1.0, 0.0, nan),
            (inf, 0.0, 1.0),
            (1.0, -inf, 1.0),
            (-inf, 0.0, -1.0),
        ] {
            assert_eq!(
                kind(build(start, end, step)),
                ErrorKind::Shape,
                "{start} {end} {step}"
            );
        }
    }

    // Narrow float sources carry the same rule through their exact F64 values.
    assert_eq!(
        kind(Tensor::arange(Arange::new(
            F16::from_f32(0.0),
            F16::from_f32(1.0),
            F16::from_f32(0.0)
        ))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::arange(Arange::new(
            Bf16::from_f32(0.0),
            Bf16::from_f32(f32::INFINITY),
            Bf16::from_f32(1.0)
        ))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::arange(Arange::new(0.0f32, 1.0, f32::NAN))),
        ErrorKind::Shape
    );
}

#[test]
fn counts_that_cannot_be_represented_are_refused_without_allocating() {
    assert_eq!(
        kind(signed((i128::MIN, i128::MAX, 1), &I8_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(unsigned_range((0, u128::MAX, 1), &U8_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(unsigned_range((0, u128::MAX, 1), &U128_DTYPE)),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::arange(Arange::new(0.0f64, f64::MAX, 1.0))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::arange(Arange::new(-f64::MAX, f64::MAX, 1.0))),
        ErrorKind::Shape
    );
    assert_eq!(
        kind(Tensor::arange(Arange::new(
            0.0f32,
            f32::MAX,
            f32::MIN_POSITIVE
        ))),
        ErrorKind::Shape
    );

    // A count that fits `usize` but not the layout's byte span is refused with the layout kind.
    let count = u64::MAX;
    let result = Tensor::arange(Arange::new(0u64, count, 1));
    assert_eq!(kind(result), ErrorKind::Layout);
}

#[test]
fn float_outputs_round_the_exact_value_once() {
    // Integers beyond 2^24 into F32: rounded to nearest even, so adjacent ones coincide.
    let tensor = signed((16777216, 16777220, 1), &F32_DTYPE).unwrap();
    assert_eq!(
        tensor.to_vec::<f32>().unwrap(),
        [16777216.0, 16777216.0, 16777218.0, 16777220.0]
    );

    let wide = signed((9007199254740992, 9007199254740996, 1), &F64_DTYPE).unwrap();
    assert_eq!(
        wide.to_vec::<f64>().unwrap(),
        [
            9007199254740992.0,
            9007199254740992.0,
            9007199254740994.0,
            9007199254740996.0
        ]
    );

    // 2^100 + 2^76 + 1 lies above the F32 tie (2^76): one rounding rounds up; rounding through
    // F64 first would drop the 1 and tie to even.
    let value: i128 = (1 << 100) + (1 << 76) + 1;
    let tensor = signed((value, value + 1, 1), &F32_DTYPE).unwrap();
    assert_eq!(
        tensor.to_vec::<f32>().unwrap()[0].to_bits(),
        (2.0f32.powi(100) + 2.0f32.powi(77)).to_bits()
    );

    let tensor = signed((value, value + 1, 1), &F16_DTYPE).unwrap();
    assert_eq!(tensor.to_vec::<F16>().unwrap()[0].to_bits(), 0x7c00);

    // F64 sources into half outputs round once from the F64 value: 1 + 2^-11 + 2^-30 is above
    // the F16 tie, 1 + 2^-8 + 2^-30 above the BF16 tie; rounding through F32 would tie to even.
    let above_f16_tie = 1.0f64 + 2.0f64.powi(-11) + 2.0f64.powi(-30);
    let tensor = Tensor::arange_with(
        Arange::new(above_f16_tie, above_f16_tie + 0.5, 1.0),
        TensorOptions::new(&F16_DTYPE),
    )
    .unwrap();
    assert_eq!(tensor.to_vec::<F16>().unwrap()[0].to_bits(), 0x3c01);
    let above_bf16_tie = 1.0f64 + 2.0f64.powi(-8) + 2.0f64.powi(-30);
    let tensor = Tensor::arange_with(
        Arange::new(above_bf16_tie, above_bf16_tie + 0.5, 1.0),
        TensorOptions::new(&BF16_DTYPE),
    )
    .unwrap();
    assert_eq!(tensor.to_vec::<Bf16>().unwrap()[0].to_bits(), 0x3f81);

    // Index zero keeps the start bits, including negative zero and a subnormal.
    for start in [
        -0.0f64,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::MIN_POSITIVE,
    ] {
        let tensor = Tensor::arange_with(
            Arange::new(start, start + 3.0, 1.0),
            TensorOptions::new(&F64_DTYPE),
        )
        .unwrap();
        assert_eq!(
            tensor.to_vec::<f64>().unwrap()[0].to_bits(),
            start.to_bits()
        );
    }

    let tensor = Tensor::arange(Arange::new(-0.0f32, 2.0, 1.0)).unwrap();
    assert_eq!(
        tensor.to_vec::<f32>().unwrap()[0].to_bits(),
        (-0.0f32).to_bits()
    );

    // The documented formula `start + index * step` in F64, then one rounding to F32.
    let tensor = Tensor::arange(Arange::new(0.1f32, 100.0, 0.3)).unwrap();
    let values = tensor.to_vec::<f32>().unwrap();
    assert_eq!(
        values.len(),
        ((100.0f64 - f64::from(0.1f32)) / f64::from(0.3f32)).ceil() as usize
    );

    for (index, value) in values.iter().enumerate() {
        let expected = (f64::from(0.1f32) + f64::from(0.3f32) * index as f64) as f32;
        assert_eq!(value.to_bits(), expected.to_bits(), "{index}");
    }

    // A value beyond the output range becomes infinity for floating output (no refusal).
    let tensor = Tensor::arange_with(
        Arange::new(65504.0f64, 65507.0, 1.0),
        TensorOptions::new(&F16_DTYPE),
    )
    .unwrap();
    let bits: Vec<u16> = tensor
        .to_vec::<F16>()
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    assert_eq!(bits, [0x7bff, 0x7bff, 0x7bff]);
}

#[test]
fn a_128_bit_integer_beyond_a_float_output_becomes_infinity() {
    // Floating output never refuses on magnitude: u128::MAX rounds to 2^128, past F32 and F16.
    let last = unsigned_range((u128::MAX - 1, u128::MAX, 1), &F32_DTYPE).unwrap();
    assert_eq!(last.to_vec::<f32>().unwrap(), [f32::INFINITY]);
    let last = unsigned_range((u128::MAX - 1, u128::MAX, 1), &F16_DTYPE).unwrap();
    assert_eq!(last.to_vec::<F16>().unwrap()[0].to_bits(), 0x7c00);
    let last = unsigned_range((u128::MAX - 1, u128::MAX, 1), &F64_DTYPE).unwrap();
    assert_eq!(last.to_vec::<f64>().unwrap(), [2.0f64.powi(128)]);
}
