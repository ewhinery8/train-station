//! Forward `cast` from a BF16 source to every accepted target (F32, F64, F16, C64, C128, Bool
//! and the ten integers) in all three modes. Each expectation is written from the bfloat16 field
//! layout, exact value arithmetic and the documented mode rules (`oracle`, `half`), never by
//! calling `cast`: the conversion rounds once from the exact BF16 value, a complex result has a
//! zero imaginary part, and Bool and integer results follow the mode. `layouts` repeats the matrix
//! over scalar, empty, rank-5, offset, expanded and transposed sources and pins the failure state.
//! A BF16 value reaches 3.39e38, so F16 overflows far below its maximum and the 128-bit integers
//! have real range edges here that no F16 value reaches.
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

use oracle::Int;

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
    C64,
    C128,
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
        plain(&C64_DTYPE, Kind::C64),
        plain(&C128_DTYPE, Kind::C128),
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
            Kind::Integer { limits, .. } => logical
                .iter()
                .position(|&bits| oracle::to_integer(bits, mode, limits).is_none()),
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
            Kind::F16 => {
                let actual = output.to_vec::<F16>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (lane, (&got, &bits)) in actual.iter().zip(logical).enumerate() {
                    let got = oracle::binary16_value(got.to_bits());
                    let want = oracle::to_binary16(bits);
                    assert!(
                        oracle::same_f32(got, want),
                        "{context} lane {lane} (source {bits:#06x}): {got} != {want}"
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
            Kind::Integer { limits, read } => {
                let want: Vec<Int> = logical
                    .iter()
                    .map(|&bits| oracle::to_integer(bits, mode, limits).unwrap())
                    .collect();
                assert_eq!(read(output), want, "{context}");
            }
        }
    }
}

/// A BF16 tensor of `shape` holding the patterns `bits` (row-major).
fn tensor(bits: &[u16], shape: &[usize]) -> Tensor {
    let lanes: Vec<Bf16> = bits
        .iter()
        .map(|&pattern| Bf16::from_bits(pattern))
        .collect();

    Tensor::from_slice(&lanes).unwrap().reshape(shape).unwrap()
}

/// The patterns of `source` in logical row-major order, read back as BF16.
fn read_bits(source: &Tensor) -> Vec<u16> {
    source
        .to_vec::<Bf16>()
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
    assert_eq!(source.dtype().identity(), BF16_DTYPE.identity());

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

/// Bfloat16 patterns at every boundary of the conversions: signed zeros, the smallest and largest
/// subnormals, the smallest normal, the binary16 subnormal ties and their neighbours, the
/// binary16 overflow edge (the largest BF16 value below 65520 and the next one), fractions, the
/// integer edges of every width including the 128-bit edges, the largest finite values, both
/// infinities and NaNs with different signs, payloads and quiet bits.
fn boundary() -> Vec<u16> {
    let two = |exponent: i32| 2f64.powi(exponent);

    let mut values: Vec<f64> = vec![
        0.0,
        -0.0,
        // The smallest and largest bfloat16 subnormals and the smallest normal.
        two(-133),
        127.0 * two(-133),
        two(-126),
        // Binary16 subnormal ties: 2^-25 is half the smallest subnormal (ties to even: zero),
        // one bfloat16 step above and below it, and 1.5 and 2.5 smallest subnormals (ties to
        // even: two units both times) with a step above 1.5.
        two(-25),
        129.0 * two(-32),
        127.0 * two(-32),
        two(-26),
        1.5 * two(-24),
        193.0 * two(-31),
        2.5 * two(-24),
        two(-24),
        two(-14),
        255.0 * two(-22),
        // Fractions and the 8-bit integer edges.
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
        -129.0,
        255.0,
        256.0,
        // The 16-bit edges.
        255.0 * two(7),
        two(15),
        -two(15),
        -129.0 * two(8),
        255.0 * two(8),
        two(16),
        // The binary16 largest value, 65504, is not a bfloat16 value: 65280 is the largest
        // bfloat16 value below it and 65536 the next one, above the 65520 overflow midpoint.
        two(17),
        // The 32-bit edges.
        255.0 * two(23),
        two(31),
        -two(31),
        255.0 * two(24),
        two(32),
        // The 64-bit edges.
        255.0 * two(55),
        two(63),
        -two(63),
        255.0 * two(56),
        two(64),
        // The 128-bit edges BF16 reaches, and the largest finite values.
        255.0 * two(119),
        two(127),
        -two(127),
        -129.0 * two(120),
        255.0 * two(120),
        -255.0 * two(120),
    ];

    // A value below one whose truncation is zero and one just above a negative integer.
    values.push(half::BFLOAT16.round_f64(-0.9));
    values.push(half::BFLOAT16.round_f64(0.9));

    // The bfloat16 neighbours of one.
    values.extend([1.0 + two(-7), 1.0 - two(-8)]);

    let mut patterns: Vec<u16> = values.into_iter().map(oracle::exact).collect();
    patterns.extend([
        0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x7fc1, 0xffc1, 0x7f81, 0xffff,
    ]);

    patterns
}

#[test]
fn the_target_list_is_the_sixteen_accepted_targets() {
    let mut names: Vec<&str> = targets().iter().map(|target| target.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 16);
    assert!(!names.contains(&"bf16"));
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
    // fraction's integer part but still rejects NaN and infinity and an out-of-range value;
    // Saturate never rejects.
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

#[test]
fn the_128_bit_edges_are_decided_by_the_vector() {
    // 2^127 is the first value past I128 and fits U128; the largest bfloat16 value fits U128 too.
    let all = targets();
    let find = |name: &str| *all.iter().find(|target| target.name() == name).unwrap();
    let past_i128 = oracle::exact(2f64.powi(127));
    let largest = 0x7f7f;
    let edge =
        |name: &str, bits: u16, mode: CastMode| find(name).lowest_rejected(&[bits], mode).is_some();

    assert!(edge("i128", past_i128, CastMode::Exact));
    assert!(!edge("u128", past_i128, CastMode::Exact));
    assert!(edge("i128", largest, CastMode::Truncate));
    assert!(!edge("u128", largest, CastMode::Truncate));
    assert!(!edge(
        "i128",
        oracle::exact(-(2f64.powi(127))),
        CastMode::Exact
    ));
    assert!(edge("u128", oracle::exact(-1.0), CastMode::Exact));
}

#[test]
fn the_binary16_cuts_are_decided_by_the_vector() {
    // Underflow ties go to the even binary16 value and overflow goes to infinity once the value
    // reaches 65520; no bfloat16 value is 65520 or 65504, so 65280 and 65536 straddle the edge.
    let two = |exponent: i32| 2f64.powi(exponent);
    let cut = |value: f64| oracle::to_binary16(oracle::exact(value));

    assert_eq!(cut(two(-25)).to_bits(), 0);
    assert_eq!(cut(two(-26)).to_bits(), 0);
    assert_eq!(cut(129.0 * two(-32)), two(-24) as f32);
    assert_eq!(cut(1.5 * two(-24)), (2.0 * two(-24)) as f32);
    assert_eq!(cut(2.5 * two(-24)), (2.0 * two(-24)) as f32);
    assert_eq!(cut(65280.0), 65280.0);
    assert_eq!(cut(65536.0), f32::INFINITY);
    assert_eq!(cut(-65536.0), f32::NEG_INFINITY);
    assert_eq!(cut(two(127)), f32::INFINITY);
}
