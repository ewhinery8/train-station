//! `logical_and`, `logical_or`, `logical_not`, `isnan`, `isinf` and `isfinite` against a
//! native LibTorch 2.14 probe. `expected.txt` is the probe's output:
//! a 14-value special grid on every dtype, the 36-cell complex component grid, every dtype pair of
//! the two binary logical operations, the 1296-cell complex pair grid and the extents. ATen has no
//! logical kernel for `u16`, `u32` and `u64` (its rows are `ERR`); this library reads them as truth
//! values, so those cells are compared with the truth rule instead.
#![allow(clippy::min_ident_chars)]
use std::collections::BTreeMap;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bool, BuiltinCpuProvider, C64, C64_DTYPE, C128, C128_DTYPE, CastMode,
    CastOptions, Dtype, F16_DTYPE, F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE,
    Runtime, Tensor, TensorError, U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
};

mod layouts;

const EXPECTED: &str = include_str!("expected.txt");

const DTYPES: [&str; 15] = [
    "bool", "u8", "i8", "i16", "i32", "i64", "u16", "u32", "u64", "f16", "bf16", "f32", "f64",
    "c64", "c128",
];

/// The 14 float grid values, exact in F16 and BF16.
const FLOATS: [f64; 14] = [
    f64::NEG_INFINITY,
    -1024.0,
    -2.0,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    2.0,
    1024.0,
    f64::INFINITY,
    f64::NAN,
    6.103515625e-05,
];
/// The integer and Bool grid (unsigned-safe).
const SMALL: [f64; 14] = [
    0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0,
];
const COMPONENTS: [f64; 6] = [f64::NEG_INFINITY, -0.0, 0.0, 1.0, f64::INFINITY, f64::NAN];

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

fn is_complex(name: &str) -> bool {
    matches!(name, "c64" | "c128")
}

fn is_integral(name: &str) -> bool {
    !is_complex(name) && !matches!(name, "f16" | "bf16" | "f32" | "f64")
}

/// Real values as a tensor of `shape` and `dtype`, converted from F64 (as the probe's `to`).
pub(crate) fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
    let options = CastOptions {
        mode: CastMode::Truncate,
    };

    Tensor::from_slice(values)
        .unwrap()
        .reshape(shape)
        .unwrap()
        .cast_with(dtype, options)
        .unwrap()
}

/// A complex tensor of `dtype` from component arrays.
pub(crate) fn complex_tensor(real: &[f64], imaginary: &[f64], dtype: &str) -> Tensor {
    let pairs = real.iter().zip(imaginary);
    if dtype == "c64" {
        Tensor::from_iter(
            pairs.map(|(&re, &im)| C64::new(re as f32, im as f32)),
            &[real.len()],
        )
        .unwrap()
    } else {
        Tensor::from_iter(pairs.map(|(&re, &im)| C128::new(re, im)), &[real.len()]).unwrap()
    }
}

/// `ERR`, or the Bool result as `Bool:<shape>x:<bits>`.
pub(crate) fn render(result: Result<Tensor, TensorError>) -> String {
    let Ok(output) = result else {
        return "ERR".into();
    };

    assert_eq!(output.dtype().identity(), BOOL_DTYPE.identity());
    let bits: String = output
        .to_vec::<Bool>()
        .unwrap()
        .into_iter()
        .map(|bool| if bool.to_bool() { '1' } else { '0' })
        .collect();

    let mut shape = String::new();
    for extent in output.shape() {
        shape += &format!("{extent}x");
    }

    format!("Bool:{shape}:{bits}")
}

/// Probe rows of one kind: `(key, value)` where the key is the next `key_words` words.
fn rows(kind: &str, key_words: usize) -> BTreeMap<String, String> {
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

type Unary = fn(&Tensor) -> Result<Tensor, TensorError>;
type Binary = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

const UNARY: [(&str, Unary); 4] = [
    ("not", Tensor::logical_not),
    ("isnan", Tensor::isnan),
    ("isinf", Tensor::isinf),
    ("isfinite", Tensor::isfinite),
];
const BINARY: [(&str, Binary); 2] = [("and", Tensor::logical_and), ("or", Tensor::logical_or)];

/// The grid of `dtype` as values (integers and Bool use the small grid).
fn grid(dtype: &str) -> &'static [f64; 14] {
    if is_integral(dtype) { &SMALL } else { &FLOATS }
}

/// Bits as `Bool:<n>x:<bits>` for a one-axis result.
fn bits_row(bits: impl IntoIterator<Item = bool>, extent: usize) -> String {
    let bits: String = bits
        .into_iter()
        .map(|bit| if bit { '1' } else { '0' })
        .collect();
    format!("Bool:{extent}x:{bits}")
}

fn truth(value: f64) -> bool {
    value != 0.0
}

#[test]
fn unary_grid_matches_libtorch_on_every_dtype() {
    // Complex rows carry a component word (`re` or `im`) after the dtype.
    let expected: BTreeMap<String, String> = EXPECTED
        .lines()
        .filter_map(|line| {
            let words: Vec<&str> = line.strip_prefix("un ")?.split(' ').collect();
            let key = words.len() - 1;
            Some((words[..key].join(" "), words[key].to_string()))
        })
        .collect();

    let mut checked = 0;
    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op) in UNARY {
            for dtype_name in DTYPES {
                let dtype = dtype_named(dtype_name);
                if is_complex(dtype_name) {
                    let zeros = [0.0; 14];
                    let real = complex_tensor(&FLOATS, &zeros, dtype_name);
                    let imaginary = complex_tensor(&zeros, &FLOATS, dtype_name);

                    assert_eq!(
                        render(op(&real)),
                        expected[&format!("{name} {dtype_name} re")]
                    );
                    assert_eq!(
                        render(op(&imaginary)),
                        expected[&format!("{name} {dtype_name} im")]
                    );
                    checked += 2;
                    continue;
                }

                let got = render(op(&tensor(grid(dtype_name), &[14], dtype)));
                let want = &expected[&format!("{name} {dtype_name}")];

                if want == "ERR" {
                    // ATen's `logical_not` has no u16, u32 or u64 kernel; the truth rule holds.
                    assert_eq!(name, "not");
                    assert_eq!(got, bits_row(SMALL.map(|value| !truth(value)), 14));
                } else {
                    assert_eq!(&got, want, "{name} {dtype_name}");
                }

                checked += 1;
            }
        }
    });

    assert_eq!(checked, 2 * 4 * 17);
}

#[test]
fn complex_component_grid_matches_libtorch() {
    let expected = rows("cun", 2);
    let (mut real, mut imaginary) = (Vec::new(), Vec::new());

    for a in COMPONENTS {
        for b in COMPONENTS {
            real.push(a);
            imaginary.push(b);
        }
    }

    let mut checked = 0;
    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op) in UNARY {
            for dtype in ["c64", "c128"] {
                let input = complex_tensor(&real, &imaginary, dtype);
                assert_eq!(render(op(&input)), expected[&format!("{name} {dtype}")]);
                checked += 1;
            }
        }
    });

    assert_eq!(checked, 2 * 4 * 2);
}

/// The truth values of dtype `name`'s grid along one axis.
fn truths(name: &str) -> Vec<bool> {
    grid(name).iter().map(|&value| truth(value)).collect()
}

/// Rank-zero left (`1`) against `[0, 1, 2, 3]`, and `[0, 1, 2, 3]` against rank-zero `0`.
fn small_pair_bits(and: bool) -> (Vec<bool>, Vec<bool>) {
    let combine = |a: bool, b: bool| if and { a && b } else { a || b };
    let values = [0.0, 1.0, 2.0, 3.0];
    (
        values.iter().map(|&b| combine(true, truth(b))).collect(),
        values.iter().map(|&a| combine(truth(a), false)).collect(),
    )
}

#[test]
fn pair_grid_matches_libtorch_on_every_dtype_pair() {
    let expected = rows("pair", 3);
    let mut checked = 0;
    let mut by_rule = 0;

    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op) in BINARY {
            let and = name == "and";
            let combine = |a: bool, b: bool| if and { a && b } else { a || b };

            for left in DTYPES {
                for right in DTYPES {
                    let (a, b) = (dtype_named(left), dtype_named(right));
                    let grid_left = tensor(grid(left), &[14, 1], a);
                    let grid_right = tensor(grid(right), &[1, 14], b);
                    let four = [0.0, 1.0, 2.0, 3.0];
                    let rank_zero_left = op(&tensor(&[1.0], &[], a), &tensor(&four, &[4], b));
                    let rank_zero_right = op(&tensor(&four, &[4], a), &tensor(&[0.0], &[], b));

                    let got = [
                        render(op(&grid_left, &grid_right)),
                        render(rank_zero_left),
                        render(rank_zero_right),
                    ];

                    let want: Vec<&str> = expected[&format!("{name} {left} {right}")]
                        .split(' ')
                        .collect();

                    if want[0] == "ERR" {
                        // No ATen kernel for a u16, u32 or u64 operand beside a non-float: the truth rule.
                        assert!(
                            matches!(left, "u16" | "u32" | "u64")
                                || matches!(right, "u16" | "u32" | "u64")
                        );

                        let (lt, rt) = (truths(left), truths(right));
                        let cells = lt
                            .iter()
                            .flat_map(|&x| rt.iter().map(move |&y| combine(x, y)))
                            .collect::<Vec<_>>();

                        let mut bits = String::from("Bool:14x14x:");
                        bits.extend(cells.iter().map(|&bit| if bit { '1' } else { '0' }));
                        let (zero_left, zero_right) = small_pair_bits(and);

                        assert_eq!(got[0], bits, "{name} {left} {right}");
                        assert_eq!(got[1], bits_row(zero_left, 4));
                        assert_eq!(got[2], bits_row(zero_right, 4));
                        by_rule += 1;
                    } else {
                        for (index, text) in got.iter().enumerate() {
                            assert_eq!(text, want[index], "{name} {left} {right} #{index}");
                        }
                    }

                    checked += 1;
                }
            }
        }
    });

    assert_eq!(checked, 2 * 2 * 225);

    // 81 pairs hold a u16, u32 or u64; ATen forms the 24 of them beside a float.
    assert_eq!(by_rule, 2 * 2 * (81 - 24));
}

#[test]
fn complex_pair_grid_matches_libtorch() {
    let expected = rows("cpair", 2);
    let mut columns: [Vec<f64>; 4] = Default::default();

    for a in COMPONENTS {
        for b in COMPONENTS {
            for c in COMPONENTS {
                for d in COMPONENTS {
                    for (column, value) in columns.iter_mut().zip([a, b, c, d]) {
                        column.push(value);
                    }
                }
            }
        }
    }

    let mut checked = 0;
    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op) in BINARY {
            for dtype in ["c64", "c128"] {
                let left = complex_tensor(&columns[0], &columns[1], dtype);
                let right = complex_tensor(&columns[2], &columns[3], dtype);

                assert_eq!(
                    render(op(&left, &right)),
                    expected[&format!("{name} {dtype}")]
                );

                checked += 1;
            }
        }
    });

    assert_eq!(checked, 2 * 2 * 2);
}

#[test]
fn extents_match_libtorch() {
    let ext = rows("ext", 1);
    let ones = |shape: &[usize]| tensor(&vec![1.0; shape.iter().product()], shape, &F32_DTYPE);

    on_runtimes(&DispatchMode::automatic(), || {
        let rank_nine =
            ones(&[1, 2, 1, 2, 1, 2, 1, 2, 1]).logical_and(&ones(&[2, 1, 2, 1, 2, 1, 2, 1, 2]));
        assert_eq!(render(rank_nine), ext["rank9"]);
        assert_eq!(render(ones(&[0, 3]).logical_or(&ones(&[1]))), ext["empty"]);
        assert_eq!(render(ones(&[0, 3]).logical_not()), ext["empty_not"]);
        assert_eq!(render(ones(&[2]).logical_and(&ones(&[3]))), ext["invalid"]);
        assert_eq!(render(ones(&[]).logical_and(&ones(&[]))), ext["rank0"]);
        assert_eq!(render(ones(&[0, 3]).isnan()), ext["isnan_empty"]);
        assert_eq!(render(ones(&[]).isfinite()), ext["isfinite_rank0"]);
    });
}
