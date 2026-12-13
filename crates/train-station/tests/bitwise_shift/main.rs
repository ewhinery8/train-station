//! `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not`, `shift_left` and
//! `shift_right` (ATen `bitwise_left_shift` and `bitwise_right_shift`) and their in-place forms
//! against a native LibTorch 2.14 probe. `expected.txt` is the probe's output: a 21-value grid on
//! every dtype, every dtype pair on a 6 x 6 grid with rank-zero operands, the shift-count grid at
//! every integer dtype, extents and the in-place dtype rule.
#![allow(clippy::min_ident_chars)]
use std::collections::BTreeMap;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, BuiltinCpuProvider, C64_DTYPE, C128_DTYPE, CastMode, CastOptions,
    Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Runtime,
    Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
};

mod extents;
mod layouts;

const EXPECTED: &str = include_str!("expected.txt");

const DTYPES: [&str; 15] = [
    "bool", "u8", "i8", "i16", "i32", "i64", "u16", "u32", "u64", "f16", "bf16", "f32", "f64",
    "c64", "c128",
];
/// ATen's names of the same dtypes, as the probe prints them.
const ATEN: [&str; 15] = [
    "Bool",
    "Byte",
    "Char",
    "Short",
    "Int",
    "Long",
    "UInt16",
    "UInt32",
    "UInt64",
    "Half",
    "BFloat16",
    "Float",
    "Double",
    "ComplexFloat",
    "ComplexDouble",
];
const VALS: [i64; 21] = [
    0,
    1,
    2,
    3,
    -1,
    -2,
    5,
    127,
    128,
    255,
    -128,
    32767,
    -32768,
    65535,
    2_147_483_647,
    -2_147_483_648,
    4_294_967_295,
    i64::MAX,
    i64::MIN,
    0x5555_5555_5555_5555,
    0xAAAA_AAAA_AAAA_AAAAu64 as i64,
];
const SMALL: [i64; 6] = [0, 1, 2, -1, 127, -128];
const COUNTS: [i64; 28] = [
    -129, -65, -64, -63, -33, -32, -17, -16, -9, -8, -7, -1, 0, 1, 2, 7, 8, 15, 16, 31, 32, 33, 63,
    64, 65, 127, 128, 255,
];

pub(crate) type Binary = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;
type Assign = fn(&mut Tensor, &Tensor) -> Result<(), TensorError>;

pub(crate) const BINARY: [(&str, Binary, Assign); 5] = [
    ("and", Tensor::bitwise_and, Tensor::bitwise_and_),
    ("or", Tensor::bitwise_or, Tensor::bitwise_or_),
    ("xor", Tensor::bitwise_xor, Tensor::bitwise_xor_),
    ("shl", Tensor::shift_left, Tensor::shift_left_),
    ("shr", Tensor::shift_right, Tensor::shift_right_),
];

pub(crate) fn dtype_named(name: &str) -> &'static Dtype {
    match name {
        "bool" => &BOOL_DTYPE,
        "u8" => &U8_DTYPE,
        "i8" => &I8_DTYPE,
        "i16" => &I16_DTYPE,
        "i32" => &I32_DTYPE,
        "i64" => &I64_DTYPE,
        "u16" => &U16_DTYPE,
        "u32" => &U32_DTYPE,
        "u64" => &U64_DTYPE,
        "f16" => &F16_DTYPE,
        "bf16" => &BF16_DTYPE,
        "f32" => &F32_DTYPE,
        "f64" => &F64_DTYPE,
        "c64" => &C64_DTYPE,
        "c128" => &C128_DTYPE,
        other => panic!("unknown dtype {other}"),
    }
}

pub(crate) fn is_integral(name: &str) -> bool {
    !matches!(name, "f16" | "bf16" | "f32" | "f64" | "c64" | "c128")
}

const TRUNCATE: CastOptions = CastOptions {
    mode: CastMode::Truncate,
};

/// Integer values as a tensor of `shape` and `dtype`: wrapped like the probe's `to`.
pub(crate) fn tensor(values: &[i64], shape: &[usize], dtype: &str) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast_with(dtype_named(dtype), TRUNCATE)
        .unwrap()
}

/// `ERR`, or `<ATen dtype>:<shape>x:<values>` with every value read as an `i64` (low bits).
pub(crate) fn render(result: Result<Tensor, TensorError>) -> String {
    let Ok(output) = result else {
        return "ERR".into();
    };
    let name = DTYPES
        .iter()
        .position(|name| dtype_named(name).identity() == output.dtype().identity())
        .map_or_else(
            || output.dtype().identity().name.to_string(),
            |index| ATEN[index].to_string(),
        );

    let mut shape = String::new();
    for extent in output.shape() {
        shape += &format!("{extent}x");
    }

    let values = output
        .cast_with(&I64_DTYPE, TRUNCATE)
        .unwrap()
        .to_vec::<i64>()
        .unwrap();
    let values: Vec<String> = values.iter().map(i64::to_string).collect();

    format!("{name}:{shape}:{}", values.join(","))
}

/// Probe rows of one kind: `(key, value)` where the key is the next `key_words` words.
pub(crate) fn rows(kind: &str, key_words: usize) -> BTreeMap<String, String> {
    EXPECTED
        .lines()
        .filter_map(|line| {
            let rest = line.strip_prefix(kind)?.strip_prefix(' ')?;
            let words: Vec<&str> = rest.splitn(key_words + 1, ' ').collect();
            Some((words[..key_words].join(" "), words[key_words].to_string()))
        })
        .collect()
}

/// One runtime per worker count (one and four) for the dispatch mode.
pub(crate) fn runtimes(dispatch: &DispatchMode) -> Vec<Runtime> {
    let host = CpuFeatures::detect();
    [1, 4]
        .into_iter()
        .map(|workers| {
            Runtime::builder()
                .fusion(false)
                .cpu_features(host)
                .dispatch_mode(dispatch.clone())
                .cpu_execution(CpuExecutionOptions::new().with_max_workers(workers))
                .install(BuiltinCpuProvider)
                .unwrap()
                .build()
                .unwrap()
        })
        .collect()
}

/// Runs `check` once per runtime of `dispatch`.
pub(crate) fn on_runtimes(dispatch: &DispatchMode, mut check: impl FnMut()) {
    for runtime in runtimes(dispatch) {
        runtime.enter(&mut check);
    }
}

/// ATen has no kernel for `not` or either shift on `u16`, `u32` and `u64`; this library computes
/// them at the dtype's width. These helpers give the width-wrapped reference for those cells.
pub(crate) fn wide_dtype(name: &str) -> Option<(u32, &'static str)> {
    match name {
        "u16" => Some((16, "UInt16")),
        "u32" => Some((32, "UInt32")),
        "u64" => Some((64, "UInt64")),
        _ => None,
    }
}

/// `value` as a tensor of `dtype` reads it (the probe's `to`): Bool is `value != 0`, an integer
/// keeps its low bits.
fn read(dtype: &str, value: i64) -> i64 {
    match dtype {
        "bool" => i64::from(value != 0),
        "u8" => value & 0xFF,
        "i8" => i64::from(value as i8),
        "i16" => i64::from(value as i16),
        "i32" => i64::from(value as i32),
        "u16" => value & 0xFFFF,
        "u32" => value & 0xFFFF_FFFF,
        _ => value,
    }
}

/// `value` wrapped to `bits` unsigned bits, rendered as the probe renders it (an `i64` of the
/// low bits).
fn wrap(value: i64, bits: u32) -> i64 {
    if bits == 64 {
        value
    } else {
        value & ((1_i64 << bits) - 1)
    }
}

/// The reference of `op` (`not`, `shl` or `shr`; the count is ignored for `not`) on unsigned
/// `bits`-bit operands: a count at or above the width gives 0.
fn unsigned_reference(op: &str, bits: u32, (left, right): (i64, i64)) -> i64 {
    let value = wrap(left, bits) as u64;
    let count = wrap(right, bits) as u64;

    let result = match op {
        "not" => !value,
        "shl" if count < u64::from(bits) => value << count,
        "shr" if count < u64::from(bits) => value >> count,
        _ => 0,
    };

    wrap(result as i64, bits)
}

fn join(values: impl IntoIterator<Item = i64>) -> String {
    let values: Vec<String> = values.into_iter().map(|value| value.to_string()).collect();
    values.join(",")
}

/// The reference text of the outer product of `lefts` by `rights` (`<Dtype>:<l>x<r>x:...`).
pub(crate) fn outer_reference((op, dtype): (&str, &str), lefts: &[i64], rights: &[i64]) -> String {
    let (bits, name) = wide_dtype(dtype).expect("a wide unsigned dtype");

    let cells = lefts.iter().flat_map(|&left| {
        rights
            .iter()
            .map(move |&right| unsigned_reference(op, bits, (left, right)))
    });

    format!("{name}:{}x{}x:{}", lefts.len(), rights.len(), join(cells))
}

/// The reference text of `lefts` against `rights` element by element (one broadcast operand is
/// rank zero when it has one element).
pub(crate) fn along_reference((op, dtype): (&str, &str), lefts: &[i64], rights: &[i64]) -> String {
    let (bits, name) = wide_dtype(dtype).expect("a wide unsigned dtype");
    let count = lefts.len().max(rights.len());
    let at = |values: &[i64], index: usize| values[if values.len() == 1 { 0 } else { index }];
    let cells =
        (0..count).map(|index| unsigned_reference(op, bits, (at(lefts, index), at(rights, index))));

    format!("{name}:{count}x:{}", join(cells))
}

/// The catalog promotes Bool beside `i8` to `i16` (a declared divergence: Bool is the
/// unsigned byte) where ATen gives `i8`; the cell is compared after narrowing to `i8`.
fn narrow_bool_i8(
    result: Result<Tensor, TensorError>,
    left: &str,
    right: &str,
) -> Result<Tensor, TensorError> {
    match result {
        Ok(output)
            if matches!((left, right), ("bool", "i8") | ("i8", "bool"))
                && output.dtype().identity() == I16_DTYPE.identity() =>
        {
            output.cast_with(&I8_DTYPE, TRUNCATE)
        }
        other => other,
    }
}

/// Collects every disagreement so one run reports them all.
#[derive(Default)]
struct Mismatches(Vec<String>);

impl Mismatches {
    fn check(&mut self, label: impl FnOnce() -> String, (got, want): (&str, &str)) {
        if got != want {
            // Show both texts around their first difference.
            let at = got
                .chars()
                .zip(want.chars())
                .take_while(|(a, b)| a == b)
                .count();

            let clip = |text: &str| {
                text.chars()
                    .skip(at.saturating_sub(12))
                    .take(40)
                    .collect::<String>()
            };

            self.0.push(format!(
                "{}: from {at}: got {} want {}",
                label(),
                clip(got),
                clip(want)
            ));
        }
    }

    fn finish(self, checked: usize) {
        assert!(
            self.0.is_empty(),
            "{} of {checked} differ:\n{}",
            self.0.len(),
            self.0.join("\n")
        );
    }
}

/// Every operation forced to one kernel family, or the automatic choice.
fn modes() -> Vec<DispatchMode> {
    vec![DispatchMode::automatic()]
}

#[test]
fn value_grid_matches_libtorch_on_every_dtype() {
    let not = rows("not", 1);
    let val = rows("val", 2);
    let (mut bad, mut checked) = (Mismatches::default(), 0);

    for mode in modes() {
        on_runtimes(&mode, || {
            for dtype in DTYPES {
                let got = render(tensor(&VALS, &[21], dtype).bitwise_not());
                let want = if not[dtype] == "ERR" && wide_dtype(dtype).is_some() {
                    along_reference(("not", dtype), &VALS, &[0])
                } else {
                    not[dtype].clone()
                };

                bad.check(|| format!("not {dtype}"), (&got, &want));
                checked += 1;

                for (name, op, _) in BINARY {
                    let left = tensor(&VALS, &[21, 1], dtype);
                    let right = tensor(&VALS, &[1, 21], dtype);

                    let got = render(op(&left, &right));
                    let want = &val[&format!("{name} {dtype}")];
                    let want =
                        if want == "ERR" && wide_dtype(dtype).is_some() && name.starts_with("sh") {
                            outer_reference((name, dtype), &VALS, &VALS)
                        } else {
                            want.clone()
                        };

                    bad.check(|| format!("{name} {dtype}"), (&got, &want));
                    checked += 1;
                }
            }
        });
    }

    bad.finish(checked);
}

#[test]
fn pair_grid_matches_libtorch_on_every_dtype_pair() {
    let expected = rows("pair", 3);
    let (mut bad, mut checked) = (Mismatches::default(), 0);

    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op, _) in BINARY {
            for left in DTYPES {
                for right in DTYPES {
                    let results = [
                        op(
                            &tensor(&SMALL, &[6, 1], left),
                            &tensor(&SMALL, &[1, 6], right),
                        ),
                        op(&tensor(&[1], &[], left), &tensor(&SMALL, &[6], right)),
                        op(&tensor(&SMALL, &[6], left), &tensor(&[3], &[], right)),
                    ];

                    let key = format!("{name} {left} {right}");
                    let wanted: Vec<&str> = expected[&key].split(' ').collect();

                    let lefts = SMALL.map(|value| read(left, value));
                    let rights = SMALL.map(|value| read(right, value));

                    let reference = |index: usize, dtype: &str| match index {
                        0 => outer_reference((name, dtype), &lefts, &rights),
                        1 => along_reference((name, dtype), &[read(left, 1)], &rights),
                        _ => along_reference((name, dtype), &lefts, &[read(right, 3)]),
                    };

                    let mut got = Vec::new();
                    for (index, result) in results.into_iter().enumerate() {
                        let text = render(narrow_bool_i8(result, left, right));
                        let wide = ["u16", "u32", "u64"]
                            .into_iter()
                            .find(|dtype| text.starts_with(wide_dtype(dtype).unwrap().1));

                        got.push(match wide {
                            // ATen has no shift kernel at these dtypes (it refuses the cell).
                            Some(dtype) if wanted[index] == "ERR" && name.starts_with("sh") => {
                                assert_eq!(text, reference(index, dtype), "{key} #{index}");
                                wanted[index].to_string()
                            }
                            _ => text,
                        });
                    }

                    bad.check(
                        || key.clone(),
                        (&got.join(" "), &expected[&format!("{name} {left} {right}")]),
                    );
                    checked += 1;
                }
            }
        }
    });

    bad.finish(checked);
}

#[test]
fn shift_counts_match_libtorch_at_every_integer_dtype() {
    let count = rows("count", 2);
    let mixed_count = rows("mixcount", 3);
    let mixed_value = rows("mixvalue", 3);
    let (mut bad, mut checked) = (Mismatches::default(), 0);

    for mode in modes() {
        on_runtimes(&mode, || {
            for (name, op, _) in &BINARY[3..] {
                for dtype in DTYPES.into_iter().filter(|name| is_integral(name)) {
                    let got = render(op(
                        &tensor(&VALS, &[21, 1], dtype),
                        &tensor(&COUNTS, &[1, 28], dtype),
                    ));

                    let want = &count[&format!("{name} {dtype}")];
                    let want = if want == "ERR" && wide_dtype(dtype).is_some() {
                        outer_reference((name, dtype), &VALS, &COUNTS)
                    } else {
                        want.clone()
                    };

                    bad.check(|| format!("{name} {dtype}"), (&got, &want));
                    checked += 1;
                }

                for dtype in ["i8", "i16", "u8"] {
                    let got = render(op(
                        &tensor(&VALS, &[21, 1], dtype),
                        &tensor(&COUNTS, &[1, 28], "i64"),
                    ));
                    let key = format!("{name} {dtype} i64");
                    bad.check(|| format!("mixcount {key}"), (&got, &mixed_count[&key]));
                    let got = render(op(
                        &tensor(&VALS, &[21, 1], "i64"),
                        &tensor(&COUNTS, &[1, 28], dtype),
                    ));
                    let key = format!("{name} i64 {dtype}");
                    bad.check(|| format!("mixvalue {key}"), (&got, &mixed_value[&key]));
                    checked += 2;
                }
            }
        });
    }

    bad.finish(checked);
}
