//! Forward `cast` from a C128 source to every accepted target (F32, F64, F16, BF16, C64, Bool
//! and the ten integers) in all three modes. A C128 element is two F64 components. Each
//! expectation is written from the binary64 field layout, exact value arithmetic and the
//! documented mode rules (`oracle`, `half`), never by calling `cast`: every real, integer and
//! half target reads the real component only (the imaginary one is never examined, even when it
//! is NaN, infinite or out of range), Bool reads both, F32, F16 and BF16 round once from the F64
//! value (a value just above a half-width tie that an F32 step would turn into an exact tie
//! separates a direct rounding from one through F32), F64 takes the real component exactly, and
//! C64 narrows each component on its own, keeping a NaN's sign and top payload bits. `layouts`
//! repeats the matrix over scalar, empty, rank-5, offset, expanded and transposed sources and
//! pins the failure state. An F64 real part reaches 1.8e308, so values past every integer range
//! (2^63, 2^64, 2^127, 2^128, 1e300) are real-part rows.
mod components;
#[path = "../cast_gradient/half.rs"]
#[allow(dead_code)]
mod half;
mod layouts;
mod oracle;
mod rounding;
mod vector;

use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bf16, Bool, C64, C64_DTYPE, C128, C128_DTYPE, CastMode, CastOptions,
    Dtype, Element, ErrorKind, F16, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE,
    I32_DTYPE, I64_DTYPE, I128_DTYPE, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE,
    U64_DTYPE, U128_DTYPE,
};

use oracle::{Int, Lane};
use vector::cross;

const MODES: [CastMode; 3] = [CastMode::Exact, CastMode::Truncate, CastMode::Saturate];

/// The magnitude of the lowest and the highest value an integer lane holds.
#[derive(Clone, Copy)]
struct Limits {
    below: u128,
    above: u128,
}

/// How a target's result is read back and compared.
#[derive(Clone, Copy)]
enum Kind {
    F32,
    F64,
    F16,
    Bf16,
    C64,
    Bool,
    /// An integer range and a reader that widens every lane to a sign and a magnitude.
    Integer {
        limits: Limits,
        read: fn(&Tensor) -> Vec<Int>,
    },
}

/// One conversion under test: a target and the mode.
#[derive(Clone, Copy)]
struct Route {
    target: Target,
    mode: CastMode,
}

/// The expectation of one conversion: the logical source lanes, mode and a failure label.
#[derive(Clone, Copy)]
struct Case<'a> {
    logical: &'a [Lane],
    mode: CastMode,
    context: &'a str,
}

#[derive(Clone, Copy)]
struct Target {
    dtype: &'static Dtype,
    kind: Kind,
}

fn signed<Lane: Element + Into<i128>>(tensor: &Tensor) -> Vec<Int> {
    tensor
        .to_vec::<Lane>()
        .unwrap()
        .into_iter()
        .map(|lane| {
            let lane: i128 = lane.into();
            Int::of(lane < 0, lane.unsigned_abs())
        })
        .collect()
}

fn unsigned<Lane: Element + Into<u128>>(tensor: &Tensor) -> Vec<Int> {
    tensor
        .to_vec::<Lane>()
        .unwrap()
        .into_iter()
        .map(|lane| Int::of(false, lane.into()))
        .collect()
}

fn signed_target<Lane: Element + Into<i128>>(dtype: &'static Dtype, bits: u32) -> Target {
    Target {
        dtype,
        kind: Kind::Integer {
            limits: Limits {
                below: 1u128 << (bits - 1),
                above: (1u128 << (bits - 1)) - 1,
            },
            read: signed::<Lane>,
        },
    }
}

fn unsigned_target<Lane: Element + Into<u128>>(dtype: &'static Dtype, highest: u128) -> Target {
    Target {
        dtype,
        kind: Kind::Integer {
            limits: Limits {
                below: 0,
                above: highest,
            },
            read: unsigned::<Lane>,
        },
    }
}

fn targets() -> Vec<Target> {
    let plain = |dtype, kind| Target { dtype, kind };
    vec![
        plain(&F32_DTYPE, Kind::F32),
        plain(&F64_DTYPE, Kind::F64),
        plain(&F16_DTYPE, Kind::F16),
        plain(&BF16_DTYPE, Kind::Bf16),
        plain(&C64_DTYPE, Kind::C64),
        plain(&BOOL_DTYPE, Kind::Bool),
        signed_target::<i8>(&I8_DTYPE, 8),
        unsigned_target::<u8>(&U8_DTYPE, u128::from(u8::MAX)),
        signed_target::<i16>(&I16_DTYPE, 16),
        unsigned_target::<u16>(&U16_DTYPE, u128::from(u16::MAX)),
        signed_target::<i32>(&I32_DTYPE, 32),
        unsigned_target::<u32>(&U32_DTYPE, u128::from(u32::MAX)),
        signed_target::<i64>(&I64_DTYPE, 64),
        unsigned_target::<u64>(&U64_DTYPE, u128::from(u64::MAX)),
        signed_target::<i128>(&I128_DTYPE, 128),
        unsigned_target::<u128>(&U128_DTYPE, u128::MAX),
    ]
}

fn find(name: &str) -> Target {
    targets()
        .into_iter()
        .find(|target| target.name() == name)
        .unwrap()
}

impl Target {
    fn name(self) -> &'static str {
        self.dtype.identity().name
    }

    /// The lowest logical index of `logical` the mode rejects, if any.
    fn lowest_rejected(self, logical: &[Lane], mode: CastMode) -> Option<usize> {
        match self.kind {
            Kind::Bool => logical
                .iter()
                .position(|&lane| oracle::to_bool(lane, mode).is_none()),
            Kind::Integer { limits, .. } => logical
                .iter()
                .position(|&lane| oracle::to_integer(lane, mode, limits).is_none()),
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

                for (index, (&got, lane)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::to_f32(lane.re);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {index} ({lane:x?}): {got} != {want}"
                    );
                }
            }
            Kind::F64 => {
                let actual = output.to_vec::<f64>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (index, (&got, lane)) in actual.iter().zip(logical).enumerate() {
                    let want = oracle::value(lane.re);
                    assert!(
                        oracle::same_f64(got, want),
                        "{context} lane {index} ({lane:x?}): {got} != {want}"
                    );
                }
            }
            Kind::F16 => {
                let actual = output.to_vec::<F16>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (index, (&got, lane)) in actual.iter().zip(logical).enumerate() {
                    let got = half::BINARY16.decode(got.to_bits());
                    let want = oracle::to_binary16(lane.re);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {index} ({lane:x?}): {got} != {want}"
                    );
                }
            }
            Kind::Bf16 => {
                let actual = output.to_vec::<Bf16>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (index, (&got, lane)) in actual.iter().zip(logical).enumerate() {
                    let got = half::BFLOAT16.decode(got.to_bits());
                    let want = oracle::to_bfloat16(lane.re);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {index} ({lane:x?}): {got} != {want}"
                    );
                }
            }
            Kind::C64 => {
                let actual = output.to_vec::<C64>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (index, (got, lane)) in actual.iter().zip(logical).enumerate() {
                    for (part, got, bits) in [("re", got.re, lane.re), ("im", got.im, lane.im)] {
                        let want = oracle::narrow(bits);
                        assert_eq!(
                            oracle::quieted(got.to_bits()),
                            oracle::quieted(want),
                            "{context} lane {index} {part} ({lane:x?})"
                        );
                    }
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
                    .map(|&lane| u8::from(oracle::to_bool(lane, mode).unwrap()))
                    .collect();

                assert_eq!(actual, want, "{context}");
            }
            Kind::Integer { limits, read } => {
                let want: Vec<Int> = logical
                    .iter()
                    .map(|&lane| oracle::to_integer(lane, mode, limits).unwrap())
                    .collect();
                assert_eq!(read(output), want, "{context}");
            }
        }
    }
}

/// A C128 tensor of `shape` holding the component patterns `lanes` (row-major).
fn tensor(lanes: &[Lane], shape: &[usize]) -> Tensor {
    let values: Vec<C128> = lanes
        .iter()
        .map(|lane| C128::new(f64::from_bits(lane.re), f64::from_bits(lane.im)))
        .collect();

    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

/// The component patterns of `source` in logical row-major order.
fn read_lanes(source: &Tensor) -> Vec<Lane> {
    source
        .to_vec::<C128>()
        .unwrap()
        .iter()
        .map(|lane| Lane {
            re: lane.re.to_bits(),
            im: lane.im.to_bits(),
        })
        .collect()
}

/// The error of evaluating `output`, which the mode must reject.
fn rejection(output: &Tensor, context: &str) -> TensorError {
    output
        .eval()
        .err()
        .unwrap_or_else(|| panic!("{context}: the conversion must be rejected"))
}

/// Casts `source` (whose logical row-major lanes are `logical`) to `target` under `mode` and
/// compares the result with the expectation: converted lanes, or a rejection naming the lowest
/// failing logical index that publishes nothing.
fn check(source: &Tensor, logical: &[Lane], route: Route) {
    let Route { target, mode } = route;
    let context = format!("{} {mode:?}", target.name());
    assert_eq!(source.dtype().identity(), C128_DTYPE.identity());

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

#[test]
fn the_target_list_is_the_sixteen_accepted_targets() {
    let mut names: Vec<&str> = targets().iter().map(|target| target.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 16);
    assert!(!names.contains(&"c128"));
}

#[test]
fn every_target_and_mode_converts_the_cross_vector() {
    let vector = cross();
    for target in targets() {
        for mode in MODES {
            let source = tensor(&vector, &[vector.len()]);
            check(&source, &vector, Route { target, mode });

            // The accepted lanes alone convert, and each rejected lane alone is rejected at 0.
            let (accepted, rejected): (Vec<Lane>, Vec<Lane>) = vector
                .iter()
                .partition(|&&lane| target.lowest_rejected(&[lane], mode).is_none());

            check(
                &tensor(&accepted, &[accepted.len()]),
                &accepted,
                Route { target, mode },
            );

            for lane in rejected {
                check(&tensor(&[lane], &[1]), &[lane], Route { target, mode });
            }
        }
    }
}

#[test]
fn the_cross_vector_exercises_every_mode_decision() {
    let vector = cross();
    let rejecting = |target: Target, mode: CastMode| target.lowest_rejected(&vector, mode);

    // Exact rejects a fraction, an out-of-range value, NaN and infinity; Truncate keeps the
    // fraction's integer part but still rejects NaN, infinity and an out-of-range value;
    // Saturate never rejects; no mode rejects a float or complex target.
    assert!(rejecting(find("u8"), CastMode::Exact).is_some());
    assert!(rejecting(find("u8"), CastMode::Truncate).is_some());
    assert!(rejecting(find("i64"), CastMode::Truncate).is_some());
    assert!(rejecting(find("u128"), CastMode::Truncate).is_some());
    assert!(rejecting(find("bool"), CastMode::Exact).is_some());
    assert!(rejecting(find("bool"), CastMode::Truncate).is_none());

    for target in targets() {
        assert!(
            rejecting(target, CastMode::Saturate).is_none(),
            "{}",
            target.name()
        );
    }

    for name in ["f32", "f64", "f16", "bf16", "c64"] {
        for mode in MODES {
            assert!(rejecting(find(name), mode).is_none(), "{name} {mode:?}");
        }
    }
}

#[test]
fn the_same_dtype_returns_the_source_in_every_mode() {
    let vector = cross();
    let source = tensor(&vector, &[vector.len()]);
    for mode in MODES {
        let output = source.cast_with(&C128_DTYPE, CastOptions { mode }).unwrap();
        assert_eq!(output.dtype().identity(), C128_DTYPE.identity());
        assert_eq!(read_lanes(&output), vector, "{mode:?}");
    }
}
