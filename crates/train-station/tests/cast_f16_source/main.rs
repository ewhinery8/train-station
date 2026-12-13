//! Forward `cast` from an F16 source to every accepted target (F32, F64, BF16, C64, C128, Bool
//! and the ten integers) in all three modes. Each expectation is written from the binary16 field
//! layout, exact value arithmetic and the documented mode rules (`oracle`, `half`), never by
//! calling `cast`: the conversion rounds once from the exact F16 value, a complex result has a
//! zero imaginary part, and Bool and integer results follow the mode. `layouts` repeats the matrix
//! over scalar, empty, rank-5, offset, expanded and transposed sources and pins the failure state.
#[path = "../cast_gradient/half.rs"]
#[allow(dead_code)]
mod half;
mod layouts;
mod oracle;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions,
    Dtype, Element, ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};

const MODES: [CastMode; 3] = [CastMode::Exact, CastMode::Truncate, CastMode::Saturate];

/// How a target's result is read back and compared.
#[derive(Clone, Copy)]
enum Kind {
    F32,
    F64,
    Bf16,
    C64,
    C128,
    Bool,
    /// An integer range and a reader that widens every lane to `i128` (a `u128` lane above
    /// `i128::MAX` reads as `i128::MAX`, which is the highest bound the oracle uses for it).
    Integer {
        lowest: i128,
        highest: i128,
        read: fn(&Tensor) -> Vec<i128>,
    },
}

/// One conversion under test: a target and the mode.
#[derive(Clone, Copy)]
struct Route {
    target: Target,
    mode: CastMode,
}

/// The expectation of one conversion: the logical source patterns, mode and a failure label.
#[derive(Clone, Copy)]
struct Case<'a> {
    logical: &'a [u16],
    mode: CastMode,
    context: &'a str,
}

#[derive(Clone, Copy)]
struct Target {
    dtype: &'static Dtype,
    kind: Kind,
}

fn integers<Lane: Element + TryInto<i128>>(tensor: &Tensor) -> Vec<i128> {
    tensor
        .to_vec::<Lane>()
        .unwrap()
        .into_iter()
        .map(|lane| lane.try_into().unwrap_or(i128::MAX))
        .collect()
}

fn integer<Lane: Element + TryInto<i128>>(
    dtype: &'static Dtype,
    lowest: i128,
    highest: i128,
) -> Target {
    Target {
        dtype,
        kind: Kind::Integer {
            lowest,
            highest,
            read: integers::<Lane>,
        },
    }
}

fn targets() -> Vec<Target> {
    let plain = |dtype, kind| Target { dtype, kind };
    vec![
        plain(&F32_DTYPE, Kind::F32),
        plain(&F64_DTYPE, Kind::F64),
        plain(&BF16_DTYPE, Kind::Bf16),
        plain(&C64_DTYPE, Kind::C64),
        plain(&C128_DTYPE, Kind::C128),
        plain(&BOOL_DTYPE, Kind::Bool),
        integer::<i8>(&I8_DTYPE, i128::from(i8::MIN), i128::from(i8::MAX)),
        integer::<u8>(&U8_DTYPE, 0, i128::from(u8::MAX)),
        integer::<i16>(&I16_DTYPE, i128::from(i16::MIN), i128::from(i16::MAX)),
        integer::<u16>(&U16_DTYPE, 0, i128::from(u16::MAX)),
        integer::<i32>(&I32_DTYPE, i128::from(i32::MIN), i128::from(i32::MAX)),
        integer::<u32>(&U32_DTYPE, 0, i128::from(u32::MAX)),
        integer::<i64>(&I64_DTYPE, i128::from(i64::MIN), i128::from(i64::MAX)),
        integer::<u64>(&U64_DTYPE, 0, i128::from(u64::MAX)),
        integer::<i128>(&I128_DTYPE, i128::MIN, i128::MAX),
        integer::<u128>(&U128_DTYPE, 0, i128::MAX),
    ]
}

impl Target {
    fn name(self) -> &'static str {
        self.dtype.identity().name
    }

    /// The lowest logical index of `logical` the mode rejects, if any.
    fn lowest_rejected(self, logical: &[u16], mode: CastMode) -> Option<usize> {
        match self.kind {
            Kind::Bool => logical
                .iter()
                .position(|&bits| oracle::to_bool(bits, mode).is_none()),
            Kind::Integer {
                lowest, highest, ..
            } => logical
                .iter()
                .position(|&bits| oracle::to_integer(bits, mode, lowest..=highest).is_none()),
            _ => None,
        }
    }

    /// Compares every lane of a converted `output` with the expectation for `logical`.
    fn assert_converted(self, output: &Tensor, case: &Case) {
        let Case {
            logical,
            mode,
            context,
        } = *case;

        match self.kind {
            Kind::F32 => {
                let actual = output.to_vec::<f32>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (&got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::to_f32(bits);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {lane}: {got} != {want}"
                    );
                }
            }
            Kind::F64 => {
                let actual = output.to_vec::<f64>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (&got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::value(bits);
                    assert!(
                        oracle::same_f64(got, want),
                        "{context} lane {lane}: {got} != {want}"
                    );
                }
            }
            Kind::Bf16 => {
                let actual = output.to_vec::<Bf16>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (&got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let got = oracle::bfloat16_value(got.to_bits());
                    let want = oracle::to_bfloat16(bits);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {lane}: {got} != {want}"
                    );
                }
            }
            Kind::C64 => {
                let actual = output.to_vec::<C64>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::to_f32(bits);
                    assert!(oracle::same_f32(got.re, want), "{context} lane {lane} re");
                    assert_eq!(got.im.to_bits(), 0, "{context} lane {lane} im");
                }
            }
            Kind::C128 => {
                let actual = output.to_vec::<C128>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::value(bits);
                    assert!(oracle::same_f64(got.re, want), "{context} lane {lane} re");
                    assert_eq!(got.im.to_bits(), 0, "{context} lane {lane} im");
                }
            }
            Kind::Bool => {
                let actual: Vec<u8> = output
                    .to_vec::<Bool>()
                    .unwrap()
                    .iter()
                    .map(|lane| lane.0)
                    .collect();
                let want: Vec<u8> = logical
                    .iter()
                    .map(|&bits| u8::from(oracle::to_bool(bits, mode).unwrap()))
                    .collect();
                assert_eq!(actual, want, "{context}");
            }
            Kind::Integer {
                lowest,
                highest,
                read,
            } => {
                let want: Vec<i128> = logical
                    .iter()
                    .map(|&bits| oracle::to_integer(bits, mode, lowest..=highest).unwrap())
                    .collect();
                assert_eq!(read(output), want, "{context}");
            }
        }
    }
}

/// An F16 tensor of `shape` holding the patterns `bits` (row-major).
fn tensor(bits: &[u16], shape: &[usize]) -> Tensor {
    let lanes: Vec<F16> = bits
        .iter()
        .map(|&pattern| F16::from_bits(pattern))
        .collect();

    Tensor::from_slice(&lanes).unwrap().reshape(shape).unwrap()
}

/// The patterns of `source` in logical row-major order, read back as F16.
fn read_bits(source: &Tensor) -> Vec<u16> {
    source
        .to_vec::<F16>()
        .unwrap()
        .iter()
        .map(|lane| lane.to_bits())
        .collect()
}

/// The error of evaluating `output`, which the mode must reject.
fn rejection(output: &Tensor, context: &str) -> TensorError {
    output
        .eval()
        .err()
        .unwrap_or_else(|| panic!("{context}: the conversion must be rejected"))
}

/// Casts `source` (whose logical row-major patterns are `logical`) to `target` under `mode` and
/// compares the result with the expectation: converted lanes, or a rejection naming the lowest
/// failing logical index that publishes nothing.
fn check(source: &Tensor, logical: &[u16], route: Route) {
    let Route { target, mode } = route;
    let context = format!("{} {mode:?}", target.name());

    assert_eq!(source.dtype().identity(), F16_DTYPE.identity());
    let output = source
        .cast_with(target.dtype, CastOptions { mode })
        .unwrap();

    assert_eq!(
        output.dtype().identity(),
        target.dtype.identity(),
        "{context}"
    );
    assert_eq!(output.shape(), source.shape(), "{context}");

    match target.lowest_rejected(logical, mode) {
        None => target.assert_converted(
            &output,
            &Case {
                logical,
                mode,
                context: &context,
            },
        ),
        Some(index) => {
            for attempt in 0..2 {
                let error = rejection(&output, &format!("{context} attempt {attempt}"));
                assert_eq!(error.kind(), ErrorKind::Execution, "{context}: {error}");
                assert!(
                    error.to_string().contains(&format!("index {index}")),
                    "{context}: lowest index {index} not named in `{error}`"
                );
            }
        }
    }
}

/// Binary16 patterns at every boundary of the conversions: signed zeros, the smallest and largest
/// subnormals, the smallest normal, fractions, the 8-bit integer edges, the bfloat16 rounding
/// halfway points and their neighbours, the largest finite values, both infinities and NaNs with
/// different signs, payloads and quiet bits.
fn boundary() -> Vec<u16> {
    let mut patterns: Vec<u16> = [
        0.0,
        -0.0,
        2f64.powi(-24),
        -(2f64.powi(-24)),
        1023.0 * 2f64.powi(-24),
        2f64.powi(-14),
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        2.5,
        -2.5,
        127.0,
        127.5,
        128.0,
        -128.0,
        -128.5,
        255.0,
        255.5,
        256.0,
        32752.0,
        32768.0,
        65504.0,
        65472.0,
        -65504.0,
    ]
    .map(oracle::exact)
    .to_vec();

    // A value below one whose truncation is zero and one just above a negative integer.
    patterns.push(oracle::exact(half::BINARY16.round_f64(-0.9)));
    patterns.push(oracle::exact(half::BINARY16.round_f64(0.9)));
    // The halfway points of F16 to BF16 (the low three fraction bits 100 near 1.0 and 1.0078)
    // and the values one step either side.
    patterns.extend([
        0x3c03, 0x3c04, 0x3c05, 0x3c0b, 0x3c0c, 0x3c0d, 0x03fe, 0x7bfe,
    ]);
    patterns.extend([
        0x7c00, 0xfc00, 0x7e00, 0xfe00, 0x7e01, 0xfe01, 0x7c01, 0xffff,
    ]);

    patterns
}

#[test]
fn the_target_list_is_the_sixteen_accepted_targets() {
    let mut names: Vec<&str> = targets().iter().map(|target| target.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 16);
    assert!(!names.contains(&"f16"));
}

#[test]
fn every_target_and_mode_converts_the_boundary_vector() {
    let vector = boundary();
    for target in targets() {
        for mode in MODES {
            let source = tensor(&vector, &[vector.len()]);
            check(&source, &vector, Route { target, mode });

            // The accepted lanes alone convert, and each rejected lane alone is rejected at 0.
            let (accepted, rejected): (Vec<u16>, Vec<u16>) = vector
                .iter()
                .partition(|&&bits| target.lowest_rejected(&[bits], mode).is_none());
            check(
                &tensor(&accepted, &[accepted.len()]),
                &accepted,
                Route { target, mode },
            );
            for bits in rejected {
                check(&tensor(&[bits], &[1]), &[bits], Route { target, mode });
            }
        }
    }
}

#[test]
fn the_boundary_vector_exercises_every_mode_decision() {
    let vector = boundary();
    let rejecting = |target: Target, mode: CastMode| target.lowest_rejected(&vector, mode);
    let all = targets();
    let find = |name: &str| *all.iter().find(|target| target.name() == name).unwrap();

    // Exact rejects a fraction, an out-of-range value, NaN and infinity; Truncate keeps the
    // fraction's integer part but still rejects NaN and infinity; Saturate never rejects.
    assert!(rejecting(find("u8"), CastMode::Exact).is_some());
    assert!(rejecting(find("u8"), CastMode::Truncate).is_some());
    assert!(rejecting(find("i64"), CastMode::Truncate).is_some());
    assert!(rejecting(find("bool"), CastMode::Exact).is_some());
    assert!(rejecting(find("bool"), CastMode::Truncate).is_none());
    assert!(rejecting(find("f32"), CastMode::Exact).is_none());

    for target in &all {
        assert!(
            rejecting(*target, CastMode::Saturate).is_none(),
            "{}",
            target.name()
        );
    }
}
