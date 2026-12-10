//! Rows of the division, fmod, shift and bitwise-not families beyond the shared binary
//! grid: the pairs an operation rejects (an integer quotient or fmod by zero, `MIN / -1`) at
//! the first element, the last element of every vector tail and in a later worker's partition
//! (true division by zero is a value row: `+-inf` or NaN); the sign cases of a
//! truncating quotient; shift counts below zero, at and beyond the width for every count dtype
//! (ATen defines their results, so they are value rows); and the unary rows of `bitwise_not`.
//!
//! A rejection hides every later one (the error names the lowest logical index), so each way
//! of rejecting also has a row of its own, and the value rows use operands the operation
//! accepts (`safe_operand`; a shift accepts every count, so only its valid-count rows are
//! reduced into `0..bits`).

use super::{Expect, Operand, Scenario};
use crate::contract::libtorch_gaps::libtorch_answers;
use crate::correctness::dtype_int::binary::{Op, scenario, value_of};
use crate::correctness::dtype_int::grid::Elements;
use crate::correctness::dtype_int::values::pattern;
use crate::correctness::oracle::int_cast::{Class, Numeric, numeric};
use crate::correctness::oracle::int_exact::{IntSpec, Wide};
use crate::correctness::oracle::int_logic;

/// The element bytes of the exact value `value` in `dtype`.
fn element(dtype: &str, value: i128) -> Vec<u8> {
    let spec = numeric(dtype).int_spec().expect("an integer dtype");
    Wide::from_i128(value).to_bytes(spec)
}

fn spec_of(dtype: &str) -> IntSpec {
    numeric(dtype).int_spec().expect("an integer dtype")
}

fn operand(name: &str, dtype: &str, values: &[Vec<u8>]) -> Operand {
    Operand::new(name, dtype, &[values.len()], values)
}

/// Elements the operation accepts as its second operand: a divisor that is neither zero nor
/// (for the quotient, whose `MIN / -1` is rejected) minus one; a shift count reduced into
/// `0..bits`. Bool and the operations that take any value are returned unchanged.
pub(super) fn safe_operand(op: Op, dtype: &str, elements: &[Vec<u8>]) -> Elements {
    let entry = numeric(dtype);
    if entry.class == Class::Bool && !op.shifts() {
        return elements
            .iter()
            .map(|bytes| if op.divides() { vec![1] } else { bytes.clone() })
            .collect();
    }

    let spec = spec_of(dtype);
    elements
        .iter()
        .map(|bytes| {
            let value = value_of(entry, bytes);
            let safe = if op.shifts() {
                // |value| mod bits, in the count's own dtype.
                value
                    .magnitude()
                    .divmod(Wide::from_u128(u128::from(bits_for(op, dtype))))
                    .1
            } else if value.is_zero()
                || (matches!(op, Op::DivTrunc | Op::DivFloor) && value == Wide::from_i128(-1))
            {
                Wide::from_u128(1)
            } else {
                value
            };
            safe.to_bytes(spec)
        })
        .collect()
}

/// The bit width a shift count is checked against: the first operand's. The generated rows use
/// one dtype for both operands, so it is the dtype's own width.
fn bits_for(_op: Op, dtype: &str) -> u32 {
    spec_of(dtype).bits
}

pub(super) fn lengths(width: usize) -> Vec<usize> {
    let mut all = vec![1, 3];

    for bytes in [16, 32, 64, 128] {
        let edge = (bytes / width).max(1);
        all.extend([edge.saturating_sub(1), edge, edge + 1]);
    }

    all.retain(|length| *length > 0);
    all.sort_unstable();
    all.dedup();
    all
}

/// A divisor operand of `len` ones with `bad` replacing the elements at `at`.
#[allow(clippy::too_many_arguments)]
fn plant(dtype: &str, len: usize, base: i128, at: &[(usize, Vec<u8>)]) -> Vec<Vec<u8>> {
    let mut values = vec![element(dtype, base); len];

    for (index, bad) in at {
        values[*index] = bad.clone();
    }

    values
}

/// A dividend/shifted operand: a fixed non-extreme value of the dtype.
fn subject(dtype: &str, len: usize) -> Vec<Vec<u8>> {
    pattern(dtype, len, 11)
}

#[allow(clippy::too_many_arguments)]
fn row(op: Op, name: &str, dtype: &str, pair: (Vec<Vec<u8>>, Vec<Vec<u8>>)) -> Scenario {
    scenario(
        op,
        name,
        operand("left", dtype, &pair.0),
        operand("right", dtype, &pair.1),
    )
}

/// Rows with a zero divisor, for a dividing operation on `dtype`: rejections for the integer
/// quotient and fmod, IEEE values for true division.
fn zero_divisor_rows(op: Op, dtype: &str, width: usize) -> Vec<Scenario> {
    let zero = element(dtype, 0);
    // A Bool divisor of one is its only nonzero value.
    let base = if dtype == "bool" { 1 } else { 3 };
    let plant = |len: usize, at: &[(usize, Vec<u8>)]| plant(dtype, len, base, at);

    let mut out = Vec::new();
    for length in lengths(width) {
        out.push(row(
            op,
            &format!("zero_last_{length}"),
            dtype,
            (
                subject(dtype, length),
                plant(length, &[(length - 1, zero.clone())]),
            ),
        ));
    }

    out.push(row(
        op,
        "zero_first_33",
        dtype,
        (subject(dtype, 33), plant(33, &[(0, zero.clone())])),
    ));
    out.push(row(
        op,
        "zero_lowest_of_two_33",
        dtype,
        (
            subject(dtype, 33),
            plant(33, &[(17, zero.clone()), (32, zero.clone())]),
        ),
    ));

    let long = 100_003;
    for (name, at) in [
        ("large_zero_first", vec![0]),
        ("large_zero_worker2", vec![60_000, 99_000]),
        ("large_zero_last", vec![long - 1]),
    ] {
        let planted: Vec<_> = at.iter().map(|index| (*index, zero.clone())).collect();
        out.push(
            row(
                op,
                name,
                dtype,
                (subject(dtype, long), plant(long, &planted)),
            )
            .invariant(),
        );
    }

    out
}

/// `MIN / -1` and the sign cases of a rounded integer quotient, at each signed or unsigned dtype.
fn quotient_rows(op: Op, dtype: &str) -> Vec<Scenario> {
    let spec = spec_of(dtype);
    let mut out = Vec::new();
    let value = |number: i128| element(dtype, number);

    if spec.signed {
        let minimum = Wide::min_of(spec).to_bytes(spec);

        for (name, left, right) in [
            (
                "min_over_minus_one_first",
                vec![minimum.clone(), value(5), value(7)],
                vec![value(-1), value(-1), value(-1)],
            ),
            (
                "min_over_minus_one_mixed",
                vec![value(7), minimum.clone(), minimum.clone(), value(-3)],
                vec![value(1), value(1), value(-1), value(-1)],
            ),
            (
                "min_over_one_and_minus_one_alone",
                vec![minimum.clone(), value(-1), value(5)],
                vec![value(1), value(1), value(-1)],
            ),
        ] {
            out.push(row(op, name, dtype, (left, right)));
        }

        let mut left = subject(dtype, 33);
        let mut right = plant(dtype, 33, 3, &[]);
        left[32] = minimum;
        right[32] = value(-1);
        out.push(row(op, "min_over_minus_one_last_33", dtype, (left, right)));
    }

    // Signs of the dividend and the divisor in all four combinations, and a zero dividend.
    let (dividends, divisors): (Vec<i128>, Vec<i128>) = if spec.signed {
        (
            vec![7, -7, 7, -7, 6, -6, 0, -1, 100, -100],
            vec![2, 2, -2, -2, 3, 3, 5, 5, -7, 7],
        )
    } else {
        (vec![7, 8, 6, 0, 1, 100], vec![2, 3, 3, 5, 5, 7])
    };

    out.push(row(
        op,
        "sign_cases",
        dtype,
        (
            dividends.iter().map(|number| value(*number)).collect(),
            divisors.iter().map(|number| value(*number)).collect(),
        ),
    ));

    out
}

/// Shift counts at and beyond the width, one rejection per row, for each count dtype.
fn shift_rows(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let spec = spec_of(dtype);
    let bits = i128::from(spec.bits);
    let subject = |len: usize| pattern(dtype, len, 5);
    let counts = [0, 1, bits / 2, bits - 1];

    let mut out = vec![row(
        op,
        "valid_counts",
        dtype,
        (
            subject(counts.len()),
            counts.iter().map(|count| element(dtype, *count)).collect(),
        ),
    )];

    // Edge values shifted by every valid count class (a [k,1] by [1,n] grid).
    let edges = super::values::boundary(dtype);
    out.push(scenario(
        op,
        "edges_by_counts",
        Operand::new("left", dtype, &[edges.len(), 1], &edges),
        Operand::new(
            "right",
            dtype,
            &[1, counts.len()],
            &counts
                .iter()
                .map(|count| element(dtype, *count))
                .collect::<Vec<_>>(),
        ),
    ));

    // Edge values shifted by every count outside the width: below zero, at it, beyond it, and
    // the largest count of the dtype (a grid of both signs for the sign fill of a right shift).
    let mut outside: Vec<Wide> = [bits, bits + 1, 2 * bits].map(Wide::from_i128).to_vec();
    if spec.signed {
        outside.extend([-1, -bits].map(Wide::from_i128));
        outside.push(Wide::min_of(spec));
    }
    outside.push(Wide::max_of(spec));
    outside.retain(|count| count.fits(spec));
    let outside: Vec<Vec<u8>> = outside.iter().map(|count| count.to_bytes(spec)).collect();

    out.push(scenario(
        op,
        "edges_by_outside_counts",
        Operand::new("left", dtype, &[edges.len(), 1], &edges),
        Operand::new("right", dtype, &[1, outside.len()], &outside),
    ));
    out.extend(count_variants(op, dtype));

    // Counts outside the width in the same dtype: at the first element, in a tail, in a later
    // partition. The result is the defined one everywhere.
    let invalid: Vec<(&str, i128)> = if spec.signed {
        vec![
            ("minus_one", -1),
            ("bits", bits),
            ("bits_plus_one", bits + 1),
        ]
    } else {
        vec![("bits", bits), ("bits_plus_one", bits + 1)]
    };

    for (name, count) in invalid {
        let bad = element(dtype, count);
        out.push(row(
            op,
            &format!("count_{name}_first"),
            dtype,
            (subject(33), plant(dtype, 33, 1, &[(0, bad.clone())])),
        ));
        out.push(row(
            op,
            &format!("count_{name}_last_33"),
            dtype,
            (subject(33), plant(dtype, 33, 1, &[(32, bad.clone())])),
        ));
    }

    let long = 100_003;
    for (name, at) in [
        ("large_count_worker2", 70_000usize),
        ("large_count_last", long - 1),
    ] {
        let bad = element(dtype, bits);
        out.push(
            row(
                op,
                name,
                dtype,
                (subject(long), plant(dtype, long, 1, &[(at, bad)])),
            )
            .invariant(),
        );
    }

    out
}

/// Count dtypes other than the shifted dtype. Both shifts promote the pair by the catalog table (a
/// pair without a table dtype, or one ATen cannot promote, is a `Dtype` error). A
/// valid count of any dtype works and an invalid one (negative, beyond the width of the result,
/// above the signed range of a 64-bit count) gives the defined result of ATen at its logical
/// index.
fn count_variants(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let spec = spec_of(dtype);
    let bits = i128::from(spec.bits);

    let mut out = Vec::new();
    for count_dtype in [
        "bool", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64", "i128", "u128",
    ] {
        if count_dtype == dtype {
            continue;
        }

        let count_spec = spec_of(count_dtype);
        let is_bool = count_dtype == "bool";
        let valid: Vec<i128> = if is_bool {
            vec![0, 1, 1, 0]
        } else {
            vec![0, 1, bits / 2, bits - 1]
        };
        let to_count = |number: i128| element(count_dtype, number);

        out.push(row_mixed(
            op,
            &format!("count_{count_dtype}_valid"),
            (dtype, count_dtype),
            (
                subject(dtype, valid.len()),
                valid.iter().map(|number| to_count(*number)).collect(),
            ),
        ));

        if is_bool {
            continue;
        }

        let mut invalid: Vec<(&str, Wide)> = vec![
            ("bits", Wide::from_i128(bits)),
            ("max", Wide::max_of(count_spec)),
        ];
        if count_spec.signed {
            invalid.push(("min", Wide::min_of(count_spec)));
            invalid.push(("minus_one", Wide::from_i128(-1)));
        }

        for (name, count) in invalid {
            if !count.fits(count_spec) {
                continue;
            }

            let bad = count.to_bytes(count_spec);
            let mut counts = vec![to_count(1); 5];
            counts[3] = bad;

            out.push(row_mixed(
                op,
                &format!("count_{count_dtype}_{name}"),
                (dtype, count_dtype),
                (subject(dtype, 5), counts),
            ));
        }
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn row_mixed(
    op: Op,
    name: &str,
    dtypes: (&'static str, &'static str),
    pair: (Vec<Vec<u8>>, Vec<Vec<u8>>),
) -> Scenario {
    scenario(
        op,
        name,
        operand("left", dtypes.0, &pair.0),
        operand("right", dtypes.1, &pair.1),
    )
}

/// The extra rows of one dividing, quotient or shifting operation on one dtype.
pub(super) fn rows(op: Op, dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    if entry.class == Class::Bool && !(op == Op::Div) {
        return Vec::new();
    }

    let mut out = Vec::new();
    if op.divides() || op == Op::Div {
        // A zero divisor is a rejection of the integer quotient and fmod, and the `+-inf` or
        // NaN of true division (IEEE).
        out.extend(zero_divisor_rows(op, dtype, entry.width()));
        if op.divides() && entry.class != Class::Bool {
            out.extend(quotient_rows(op, dtype));
        }
    }
    if op.shifts() && entry.class != Class::Bool {
        out.extend(shift_rows(op, dtype));
    }

    out
}

// ---- bitwise_not ---------------------------------------------------------------------------

/// One `bitwise_not` row on `input`.
fn not_scenario(name: &str, input: Operand) -> Scenario {
    let entry: &Numeric = numeric(input.dtype());
    let spec = entry.int_spec().expect("an integer dtype");
    let is_bool = entry.class == Class::Bool;
    let shape = input.view_shape();

    let bytes: Vec<u8> = input
        .logical()
        .iter()
        .flat_map(|element| int_logic::not(spec, is_bool, value_of(entry, element)).to_bytes(spec))
        .collect();
    let agrees = libtorch_answers("bitwise_not", entry.name);

    Scenario::new(
        (format!("{}_{name}", entry.name), entry.name),
        (vec![input], Vec::new()),
        (Expect::Value { shape, bytes }, agrees),
    )
}

fn not_rows(dtype: &'static str) -> Vec<Scenario> {
    let entry = numeric(dtype);
    let edges = super::values::boundary(dtype);
    let shaped = |count: usize, shape: &[usize]| {
        Operand::new("input", dtype, shape, &pattern(dtype, count, 21))
    };
    let mut out = vec![not_scenario(
        "boundary",
        Operand::new("input", dtype, &[edges.len()], &edges),
    )];

    for length in lengths(entry.width()) {
        out.push(not_scenario(
            &format!("tail_{length}"),
            shaped(length, &[length]),
        ));
    }

    out.extend([
        not_scenario("transposed", shaped(35, &[5, 7]).transposed()),
        not_scenario("offset", shaped(17, &[17]).offset(3)),
        not_scenario("expanded", shaped(5, &[1, 5]).expanded(&[6, 5])),
        not_scenario("scalar", shaped(1, &[])),
        not_scenario("empty", Operand::new("input", dtype, &[0, 3], &[])),
        not_scenario("large", shaped(100_003, &[100_003])).invariant(),
    ]);

    out
}

/// Every row of `bitwise_not_int`.
pub(super) fn not_family() -> Vec<Scenario> {
    super::structural::HOST_DTYPES
        .into_iter()
        .flat_map(not_rows)
        .collect()
}
