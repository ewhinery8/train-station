//! The six Tensor-Tensor comparisons (`eq`, `ne`, `lt`, `le`, `gt`, `ge`) against a
//! native LibTorch 2.14 probe. `expected.txt` is the probe's output:
//! the 14 x 14 special-value grid on four float dtypes, every dtype pair over broadcast, rank-zero
//! and signed grids, inexact-promotion cases, integer extremes, rank nine and empty shapes.
//! It also covers complex `eq` and `ne` (the 1296-cell complex grid, every complex pair, strided
//! and multi-worker runs); `lt`, `le`, `gt` and `ge` refuse complex as ATen does.
#![allow(clippy::min_ident_chars)]
use std::collections::BTreeMap;

use train_station::kernel::DispatchMode;
use train_station::runtime::{CpuExecutionOptions, CpuFeatures};
use train_station::{
    BF16_DTYPE, BOOL_DTYPE, Bool, BuiltinCpuProvider, CastMode, CastOptions, Dtype, F16_DTYPE,
    F32_DTYPE, F64_DTYPE, I8_DTYPE, I16_DTYPE, I32_DTYPE, I64_DTYPE, Runtime, Tensor, TensorError,
    U8_DTYPE, U16_DTYPE, U32_DTYPE, U64_DTYPE,
};

mod complex;
mod edges;

const EXPECTED: &str = include_str!("expected.txt");

type Compare = fn(&Tensor, &Tensor) -> Result<Tensor, TensorError>;

const OPS: [(&str, Compare); 6] = [
    ("eq", Tensor::eq),
    ("ne", Tensor::ne),
    ("lt", Tensor::lt),
    ("le", Tensor::le),
    ("gt", Tensor::gt),
    ("ge", Tensor::ge),
];

/// The 14 grid values, exact in F16 and BF16.
const GRID: [f64; 14] = [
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

fn dtype_named(name: &str) -> &'static Dtype {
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
        "c64" => &train_station::C64_DTYPE,
        "c128" => &train_station::C128_DTYPE,
        other => panic!("unknown dtype {other}"),
    }
}

fn op_named(name: &str) -> Compare {
    OPS.iter().find(|(op, _)| *op == name).unwrap().1
}

/// `values` as a tensor of `shape` in `dtype`, converted from F64 (nonzero is true for Bool and
/// an integer keeps its low bits, as the probe's `to(dtype)` does).
fn tensor(values: &[f64], shape: &[usize], dtype: &Dtype) -> Tensor {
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

/// `ERR`, or the Bool result as a hex string of four-lane groups (`hex`) or as `shape:bits`.
fn render(result: Result<Tensor, TensorError>, hex: bool) -> String {
    let Ok(output) = result else {
        return "ERR".into();
    };

    assert_eq!(output.dtype().identity(), BOOL_DTYPE.identity());
    let bits: Vec<u8> = output
        .to_vec::<Bool>()
        .unwrap()
        .into_iter()
        .map(|bool| u8::from(bool.to_bool()))
        .collect();

    if hex {
        return bits
            .chunks(4)
            .map(|chunk| {
                let value = (0..4).fold(0, |acc, k| acc * 2 + chunk.get(k).copied().unwrap_or(0));
                char::from_digit(u32::from(value), 16).unwrap()
            })
            .collect();
    }

    let mut shape = String::new();
    for extent in output.shape() {
        shape += &format!("{extent}x");
    }
    let bits: String = bits.iter().map(|&bit| char::from(b'0' + bit)).collect();

    format!("Bool:{shape}:{bits}")
}

/// Probe rows of one kind: tag-ordered `(key, value)` where the value is the text after the key.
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

/// One runtime per worker count for the dispatch mode.
fn runtimes(dispatch: &DispatchMode) -> Vec<Runtime> {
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

#[test]
fn special_value_grid_matches_libtorch_on_the_four_float_dtypes() {
    let grid = rows("grid", 2);
    let (mut left, mut right) = (Vec::new(), Vec::new());

    for a in GRID {
        for b in GRID {
            left.push(a);
            right.push(b);
        }
    }

    let mut checked = 0;
    for runtime in runtimes(&DispatchMode::automatic()) {
        runtime.enter(|| {
            for (name, op) in OPS {
                for dtype_name in ["f32", "f64", "f16", "bf16"] {
                    let dtype = dtype_named(dtype_name);
                    let got = render(
                        op(
                            &tensor(&left, &[196], dtype),
                            &tensor(&right, &[196], dtype),
                        ),
                        false,
                    );
                    assert_eq!(
                        got,
                        grid[&format!("{name} {dtype_name}")],
                        "{name} {dtype_name}"
                    );
                    checked += 1;
                }
            }
        });
    }

    assert_eq!(checked, 2 * 6 * 4);
}

#[test]
fn forced_scalar_equality_matches_the_f32_grid() {
    let grid = rows("grid", 2);
    let (mut left, mut right) = (Vec::new(), Vec::new());

    for a in GRID {
        for b in GRID {
            left.push(a);
            right.push(b);
        }
    }

    let mut checked = 0;
    for runtime in runtimes(&DispatchMode::force("eq_cpu_scalar", "1.0.0")) {
        runtime.enter(|| {
            let got = render(
                Tensor::eq(
                    &tensor(&left, &[196], &F32_DTYPE),
                    &tensor(&right, &[196], &F32_DTYPE),
                ),
                false,
            );
            assert_eq!(got, grid["eq f32"]);
            checked += 1;
        });
    }

    assert_eq!(checked, 2);
}

/// Whether the dtype is an unsigned 16-, 32- or 64-bit integer, which ATen's CPU ordering
/// comparisons have no kernel for.
fn is_wide_unsigned(name: &str) -> bool {
    matches!(name, "u16" | "u32" | "u64")
}

/// The hex result of probe case `index` computed by value on the small exact grids.
fn by_value(name: &str, index: usize, dtypes: [&str; 2]) -> String {
    // A Bool operand holds `value != 0`.
    let held = |dtype: &str, values: [f64; 4]| {
        values.map(|value| {
            if dtype == "bool" {
                f64::from(value != 0.0)
            } else {
                value
            }
        })
    };

    let g1_left = held(dtypes[0], [0.0, 1.0, 2.0, 3.0]);
    let g1_right = held(dtypes[1], [0.0, 1.0, 2.0, 3.0]);
    let g3 = held(dtypes[1], [1.0, 0.0, 3.0, 2.0]);
    let one = held(dtypes[0], [1.0; 4])[0];
    let two = held(dtypes[1], [2.0; 4])[0];
    let relation = |a: f64, b: f64| match name {
        "eq" => a == b,
        "ne" => a != b,
        "lt" => a < b,
        "le" => a <= b,
        "gt" => a > b,
        _ => a >= b,
    };

    let bits: Vec<bool> = match index {
        0 => (0..16)
            .map(|k| relation(g1_left[k / 4], g3[k % 4]))
            .collect(),
        1 => g1_right.iter().map(|&b| relation(one, b)).collect(),
        _ => g1_left.iter().map(|&a| relation(a, two)).collect(),
    };

    bits.chunks(4)
        .map(|chunk| {
            let value = chunk.iter().fold(0, |acc, &bit| acc * 2 + u32::from(bit));
            char::from_digit(value, 16).unwrap()
        })
        .collect()
}

/// Every dtype pair over a 4 x 4 broadcast grid, a rank-zero left and a rank-zero right operand
/// (complex operands included: `eq` and `ne` compare, the four orderings refuse).
/// ATen's ordering comparisons have no CPU kernel for `u16`, `u32` and `u64`, so a cell where
/// ATen refuses one of them and the promotion forms is compared by value instead: the library
/// supports those integers exactly (recorded, `wider_than_aten`).
#[test]
fn every_dtype_pair_matches_libtorch_or_is_a_declared_refusal() {
    let pairs = rows("pair", 3);
    let g1 = [0.0, 1.0, 2.0, 3.0];
    let g3 = [1.0, 0.0, 3.0, 2.0];
    let g2 = [-2.0, -1.0, 0.0, 1.0];
    let (mut accepted, mut wider_than_aten) = (0, 0);

    for (key, value) in &pairs {
        let words: Vec<&str> = key.split(' ').collect();
        let (name, a_name, b_name) = (words[0], words[1], words[2]);
        let (a, b) = (dtype_named(a_name), dtype_named(b_name));
        let op = op_named(name);
        let cases: Vec<&str> = value.split(' ').collect();
        let run = [
            (tensor(&g1, &[4, 1], a), tensor(&g3, &[1, 4], b)),
            (tensor(&[1.0], &[], a), tensor(&g1, &[4], b)),
            (tensor(&g1, &[4], a), tensor(&[2.0], &[], b)),
        ];

        let ordering = !matches!(name, "eq" | "ne");
        let wide = is_wide_unsigned(a_name) || is_wide_unsigned(b_name);

        for (index, (left, right)) in run.iter().enumerate() {
            let got = render(op(left, right), true);
            if ordering && wide && cases[index] == "ERR" && got != "ERR" {
                assert_eq!(
                    got,
                    by_value(name, index, [a_name, b_name]),
                    "{key} case {index} by value"
                );
                wider_than_aten += 1;
            } else {
                assert_eq!(got, cases[index], "{key} case {index}");
                accepted += 1;
            }
        }

        if cases[3] != "na" {
            let got = render(op(&tensor(&g2, &[4, 1], a), &tensor(&g2, &[1, 4], b)), true);
            assert_eq!(got, cases[3], "{key} signed grid");
            accepted += 1;
        }
    }

    assert_eq!(pairs.len(), 6 * 15 * 15);
    // Every cell of the three layouts, and the signed grid of the ten dtypes that have one.
    assert_eq!(accepted + wider_than_aten, 6 * 225 * 3 + 6 * 10 * 10);
    assert_eq!(wider_than_aten, 228);
}

#[test]
fn inexact_promotion_cases_match_libtorch() {
    let inexact = rows("inexact", 2);
    let big = 9_007_199_254_740_992.0_f64;
    let top = 16_777_216.0_f64;
    let inf = f64::INFINITY;

    #[allow(clippy::type_complexity)]
    let cases: [(&str, &[f64], &[usize], &str, &[f64], &[usize], &str); 20] = [
        (
            "i64_2p53+1_vs_f64",
            &[big + 2.0],
            &[1],
            "i64",
            &[big],
            &[1],
            "f64",
        ),
        (
            "i32_2p24+1_vs_f32",
            &[top + 1.0],
            &[1],
            "i32",
            &[top],
            &[1],
            "f32",
        ),
        (
            "i64_2p24+1_vs_f32",
            &[top + 1.0],
            &[1],
            "i64",
            &[top],
            &[1],
            "f32",
        ),
        (
            "f64_1e300_0d_vs_f32",
            &[1e300],
            &[],
            "f64",
            &[inf],
            &[1],
            "f32",
        ),
        (
            "f64_1e300_1d_vs_f32",
            &[1e300],
            &[1],
            "f64",
            &[inf],
            &[1],
            "f32",
        ),
        ("f64_0d_vs_f16_1d", &[1e10], &[], "f64", &[inf], &[1], "f16"),
        (
            "i64_0d_70000_vs_f16_1d",
            &[70000.0],
            &[],
            "i64",
            &[inf],
            &[1],
            "f16",
        ),
        (
            "i64_1d_2049_vs_f16_1d",
            &[2049.0],
            &[1],
            "i64",
            &[2048.0],
            &[1],
            "f16",
        ),
        (
            "i64_1d_257_vs_bf16_1d",
            &[257.0],
            &[1],
            "i64",
            &[256.0],
            &[1],
            "bf16",
        ),
        ("u8_300_0d_i8_1d", &[255.0], &[], "u8", &[-1.0], &[1], "i8"),
        (
            "u8_1d_255_i8_1d_neg1",
            &[255.0],
            &[1],
            "u8",
            &[-1.0],
            &[1],
            "i8",
        ),
        ("u8_1d_vs_i8_0d", &[200.0], &[1], "u8", &[-56.0], &[], "i8"),
        (
            "i64_min_vs_u64_max",
            &[-9.223_372_036_854_776e18],
            &[1],
            "i64",
            &[9.223_372_036_854_776e18],
            &[1],
            "u64",
        ),
        (
            "f32_0d_vs_f16_1d",
            &[65520.0],
            &[],
            "f32",
            &[inf],
            &[1],
            "f16",
        ),
        (
            "f16_1d_vs_f32_0d",
            &[65504.0],
            &[1],
            "f16",
            &[65520.0],
            &[],
            "f32",
        ),
        (
            "f16_vs_bf16",
            &[1.00390625],
            &[1],
            "f16",
            &[1.0],
            &[1],
            "bf16",
        ),
        ("f64_1d_vs_f32_0d", &[0.1], &[1], "f64", &[0.1], &[], "f32"),
        ("f32_1d_vs_f64_0d", &[0.1], &[1], "f32", &[0.1], &[], "f64"),
        ("f32_1d_vs_f64_1d", &[0.1], &[1], "f32", &[0.1], &[1], "f64"),
        ("bool_vs_i8_neg", &[1.0], &[1], "bool", &[-1.0], &[1], "i8"),
    ];

    for (name, op) in OPS {
        for (tag, l, ls, lt, r, rs, rt) in cases {
            let left = tensor(l, ls, dtype_named(lt));
            let right = tensor(r, rs, dtype_named(rt));
            let got = render(op(&left, &right), false);
            assert_eq!(got, inexact[&format!("{name} {tag}")], "{name} {tag}");
        }
    }
}
