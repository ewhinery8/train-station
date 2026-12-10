//! Forward `cast` from a C64 source to every accepted target (F32, F64, F16, BF16, C128, Bool
//! and the ten integers) in all three modes. A C64 element is two F32 components. Each
//! expectation is written from the binary32 field layout, exact value arithmetic and the
//! documented mode rules (`oracle`, `half`), never by calling `cast`: every real, integer and
//! half target reads the real component only (the imaginary one is never examined, even when it
//! is NaN, infinite or out of range), Bool reads both, F16 and BF16 round once from the F32
//! value, and C128 widens each component keeping a NaN's sign and top payload bits. `layouts`
//! repeats the matrix over scalar, empty, rank-5, offset, expanded and transposed sources and
//! pins the failure state. An F32 real part reaches 2^128, so the 128-bit integers have real
//! range edges here. `decisions` holds the cross-vector tests.
mod decisions;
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

use oracle::{Int, Lane};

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
            Kind::C128 => {
                let actual = output.to_vec::<C128>().unwrap();
                assert_eq!(actual.len(), logical.len(), "{context}");

                for (index, (got, lane)) in actual.iter().zip(logical).enumerate() {
                    for (part, got, bits) in [("re", got.re, lane.re), ("im", got.im, lane.im)] {
                        let want = oracle::widen(bits);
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

/// A C64 tensor of `shape` holding the component patterns `lanes` (row-major).
fn tensor(lanes: &[Lane], shape: &[usize]) -> Tensor {
    let values: Vec<C64> = lanes
        .iter()
        .map(|lane| C64::new(f32::from_bits(lane.re), f32::from_bits(lane.im)))
        .collect();

    Tensor::from_slice(&values).unwrap().reshape(shape).unwrap()
}

/// The component patterns of `source` in logical row-major order.
fn read_lanes(source: &Tensor) -> Vec<Lane> {
    source
        .to_vec::<C64>()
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

    assert_eq!(source.dtype().identity(), C64_DTYPE.identity());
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

fn two(exponent: i32) -> f64 {
    2f64.powi(exponent)
}

/// Real components at every boundary of the conversions: signed zeros, the smallest and largest
/// subnormals, the smallest normal, the binary16 subnormal ties and their neighbours, the
/// binary16 overflow edge (65504, 65520 and the F32 neighbours), the bfloat16 midpoints and
/// overflow edge, fractions, the integer edges of every width including the 128-bit edges an F32
/// reaches, the largest finite values, both infinities and NaNs with different signs, payloads
/// and quiet bits.
fn reals() -> Vec<u32> {
    let values: Vec<f64> = vec![
        0.0,
        -0.0,
        // The smallest and largest binary32 subnormals and the smallest normal.
        two(-149),
        two(-126) - two(-149),
        two(-126),
        // Binary16 subnormal ties: 2^-25 is half the smallest subnormal (ties to even: zero)
        // with a neighbour on each side, 1.5 and 2.5 smallest subnormals (ties to even: two
        // units both times) with a neighbour on each side, and the smallest normal's tie.
        two(-25),
        two(-25) + two(-48),
        two(-25) - two(-49),
        1.5 * two(-24),
        1.5 * two(-24) - two(-47),
        2.5 * two(-24),
        2.5 * two(-24) + two(-46),
        two(-24),
        two(-14) - two(-24),
        two(-14) - two(-25),
        two(-14),
        // The bfloat16 subnormal ties and its smallest subnormal.
        two(-134),
        3.0 * two(-134),
        two(-133),
        // Fractions and the 8-bit integer edges.
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        2.5,
        -2.5,
        1.0 + two(-23),
        1.0 - two(-24),
        // The bfloat16 midpoints around one and the ties to even above one.
        1.0 + two(-8),
        1.0 + two(-8) + two(-23),
        1.0 + 3.0 * two(-8),
        1.0 - two(-9),
        127.0,
        127.5,
        128.0,
        -128.0,
        -129.0,
        255.0,
        255.5,
        256.0,
        // The 16-bit edges and the binary16 overflow edge: 65504 is the largest finite
        // binary16 value, 65520 the midpoint that rounds up to infinity.
        32767.0,
        32767.5,
        32768.0,
        -32768.0,
        -32769.0,
        65504.0,
        65520.0 - two(-8),
        65520.0,
        65520.0 + two(-8),
        65535.0,
        65535.5,
        65536.0,
        // The 32-bit edges.
        two(31) - 128.0,
        two(31),
        -two(31),
        -two(31) - 256.0,
        two(32) - 256.0,
        two(32),
        // The 64-bit edges.
        two(63) - two(39),
        two(63),
        -two(63),
        -two(63) - two(40),
        two(64) - two(40),
        two(64),
        // The 128-bit edges an F32 reaches, the bfloat16 overflow edge (the largest finite
        // bfloat16 value, its midpoint to infinity and the F32 neighbours) and the largest
        // finite values.
        two(127),
        -two(127),
        -two(127) - two(104),
        two(128) - two(121),
        two(128) - two(120),
        two(128) - two(119) - two(104),
        two(128) - two(119),
        two(128) - two(105),
        two(128) - two(104),
        -(two(128) - two(104)),
    ];

    let mut patterns: Vec<u32> = values.into_iter().map(oracle::exact).collect();
    patterns.extend([
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0000,
        0x7fc0_0001,
        0xffc1_2345,
        0x7f80_0001,
        0xffff_ffff,
    ]);

    // 0.9 and -0.9 as F32 values, whose truncation is zero.
    patterns.extend([0.9f32.to_bits(), (-0.9f32).to_bits()]);

    patterns
}

/// Imaginary components: zeros, ones, fractions, the smallest subnormal, NaNs of both signs and
/// payloads, both infinities and huge finite values. None of them may change a real, integer or
/// half result.
fn imaginaries() -> Vec<u32> {
    let mut patterns: Vec<u32> = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        two(-149),
        two(100),
        -two(127),
        two(128) - two(104),
    ]
    .into_iter()
    .map(oracle::exact)
    .collect();
    patterns.extend([0x7fc0_0000, 0xffc0_0abc, 0x7f80_0000, 0xff80_0000]);

    patterns
}

/// Every real component against every imaginary one.
fn cross() -> Vec<Lane> {
    let imaginaries = imaginaries();
    reals()
        .into_iter()
        .flat_map(|re| imaginaries.iter().map(move |&im| Lane { re, im }))
        .collect()
}

#[test]
fn the_target_list_is_the_sixteen_accepted_targets() {
    let mut names: Vec<&str> = targets().iter().map(|target| target.name()).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 16);
    assert!(!names.contains(&"c64"));
}
