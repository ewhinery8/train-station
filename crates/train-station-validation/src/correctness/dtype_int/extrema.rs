//! Exact integer and Bool extrema: value, index, paired and full forms judged by ordered `Wide`
//! comparison, never by a float conversion, a sentinel or a sum. No production extrema helper.

use train_station::{ErrorKind, ReduceOptions};

use super::grid;
use super::{Expect, ObligationKind, Operand, Scenario};
use crate::contract::libtorch_refusals::libtorch_refuses;
use crate::correctness::cases::SeedCase;
use crate::correctness::dtype_int::structural::HOST_DTYPES;
use crate::correctness::dtype_int::values::{boundary, pattern};
use crate::correctness::gradient_leaf::shape_numel;
use crate::correctness::oracle::int_cast::numeric;
use crate::correctness::oracle::int_exact::Wide;
use crate::correctness::oracle::{ForceConfig, enumerate_force_configs_with};

/// What a family publishes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Form {
    /// The extremal value (`amin`/`amax`), in the input dtype.
    Value,
    /// The first winning index as I64; no axis flattens the input (`argmin`/`argmax`).
    Index,
    /// Values, then detached first-winner I64 indices (`min(dim)`/`max(dim)`).
    Pair,
    /// The extremal value of the whole input (`min()`/`max()`), no attributes.
    Full,
}

#[derive(Clone, Copy, Debug)]
struct Extremum {
    form: Form,
    minimum: bool,
    /// The catalog operation the family exercises.
    operation: &'static str,
}

const FAMILIES: [(&str, Extremum); 8] = [
    ("min_int", Extremum::new(Form::Value, true, "min")),
    ("max_int", Extremum::new(Form::Value, false, "max")),
    ("argmin_int", Extremum::new(Form::Index, true, "argmin")),
    ("argmax_int", Extremum::new(Form::Index, false, "argmax")),
    ("min_dim_int", Extremum::new(Form::Pair, true, "min_dim")),
    ("max_dim_int", Extremum::new(Form::Pair, false, "max_dim")),
    ("min_all_int", Extremum::new(Form::Full, true, "min_all")),
    ("max_all_int", Extremum::new(Form::Full, false, "max_all")),
];

impl Extremum {
    const fn new(form: Form, minimum: bool, operation: &'static str) -> Self {
        Self {
            form,
            minimum,
            operation,
        }
    }
}

fn extremum(family: &str) -> Option<Extremum> {
    FAMILIES
        .iter()
        .find(|(name, _)| *name == family)
        .map(|(_, extremum)| *extremum)
}

pub(super) fn is_family(family: &str) -> bool {
    extremum(family).is_some()
}

/// The reduced groups of one call: each lane lists the logical positions it reduces, in order.
struct Plan {
    shape: Vec<usize>,
    lanes: Vec<Vec<usize>>,
    extent: usize,
}

fn plan(shape: &[usize], options: &ReduceOptions) -> Plan {
    let rank = shape.len();
    let axes: Vec<usize> = if options.dims().is_empty() {
        (0..rank).collect()
    } else {
        options
            .dims()
            .iter()
            .map(|&axis| {
                if axis < 0 {
                    (rank as isize + axis).max(0) as usize
                } else {
                    axis as usize
                }
            })
            .collect()
    };

    let keep = options.keepdim();
    let output_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter_map(|(axis, &size)| {
            if axes.contains(&axis) {
                keep.then_some(1)
            } else {
                Some(size)
            }
        })
        .collect();

    let mut lanes = vec![Vec::new(); shape_numel(&output_shape)];

    for position in 0..shape_numel(shape) {
        let output: Vec<usize> = grid::unravel(position, shape)
            .iter()
            .enumerate()
            .filter_map(|(axis, &coordinate)| {
                if axes.contains(&axis) {
                    keep.then_some(0)
                } else {
                    Some(coordinate)
                }
            })
            .collect();
        lanes[grid::ravel(&output, &output_shape)].push(position);
    }

    let extent = if shape.is_empty() {
        1
    } else {
        axes.iter().map(|&axis| shape[axis]).product()
    };

    Plan {
        shape: output_shape,
        lanes,
        extent,
    }
}

/// The first position holding the extreme value: only a strictly better value replaces it.
fn winner(values: &[Wide], minimum: bool) -> usize {
    let mut best = 0;

    for (index, value) in values.iter().enumerate().skip(1) {
        let better = if minimum {
            *value < values[best]
        } else {
            *value > values[best]
        };
        if better {
            best = index;
        }
    }

    best
}

/// The oracle's answer: output shape, value bytes and I64 index bytes, or `None` when a lane
/// has no element to select.
fn answer(
    extremum: Extremum,
    input: &Operand,
    options: &ReduceOptions,
) -> Option<(Vec<usize>, Vec<u8>, Vec<u8>)> {
    let signed = numeric(input.dtype())
        .int_spec()
        .expect("integer dtype")
        .signed;
    let elements = input.logical();
    let ordered: Vec<Wide> = elements
        .iter()
        .map(|element| Wide::from_bytes(element, signed))
        .collect();

    let plan = plan(&input.view_shape(), options);
    if plan.extent == 0 && !plan.lanes.is_empty() {
        return None;
    }

    let (mut values, mut indices) = (Vec::new(), Vec::new());
    for lane in &plan.lanes {
        let lane_values: Vec<Wide> = lane.iter().map(|&position| ordered[position]).collect();
        let at = winner(&lane_values, extremum.minimum);
        values.extend_from_slice(&elements[lane[at]]);
        indices.extend_from_slice(&(at as i64).to_le_bytes());
    }

    Some((plan.shape, values, indices))
}

fn scenario(
    extremum: Extremum,
    (name, input): (&str, Operand),
    options: &ReduceOptions,
) -> Scenario {
    let dtype = input.dtype();
    let identity = (format!("{dtype}_{name}"), dtype);
    let reference = !libtorch_refuses(extremum.operation, dtype, false);

    let attributes = if extremum.form == Form::Full {
        Vec::new()
    } else {
        options.encode()
    };
    let call = (vec![input.clone()], attributes);

    let row = match answer(extremum, &input, options) {
        Some((shape, values, indices)) => {
            let bytes = if extremum.form == Form::Index {
                indices.clone()
            } else {
                values
            };
            let row = Scenario::new(identity, call, (Expect::Value { shape, bytes }, reference));
            if extremum.form == Form::Pair {
                row.with_indices(indices)
            } else {
                row
            }
        }
        None => {
            let expected = Expect::Error {
                kind: ErrorKind::Execution,
                index: None,
            };
            let row = Scenario::new(identity, call, (expected, false));
            if reference {
                row.torch_error()
            } else {
                row.agrees()
            }
        }
    };

    if reference {
        row
    } else {
        // LibTorch refuses this dtype (or answers it by an unsupported rule): the exact oracle
        // alone judges the workspace's superset.
        Scenario {
            kind: ObligationKind::ReferenceGap,
            ..row
        }
    }
}

/// A call that must fail with a typed error; LibTorch shares the failure where it answers.
fn failing(
    extremum: Extremum,
    (name, kind): (&str, ErrorKind),
    (input, options): (Operand, &ReduceOptions),
) -> Scenario {
    let dtype = input.dtype();
    let reference = !libtorch_refuses(extremum.operation, dtype, false);
    let row = Scenario::new(
        (format!("{dtype}_{name}"), dtype),
        (vec![input], options.encode()),
        (Expect::Error { kind, index: None }, false),
    );

    if reference {
        row.torch_error()
    } else {
        Scenario {
            kind: ObligationKind::ReferenceGap,
            ..row.agrees()
        }
    }
}

/// Values around 2^53 (and 2^100) that a float round trip merges, in the dtype's width.
fn adjacent(dtype: &str) -> Option<Vec<Vec<u8>>> {
    let entry = numeric(dtype);
    let spec = entry.int_spec()?;

    if entry.width() < 8 {
        return None;
    }

    let mut values: Vec<i128> = [1_i128 << 53, 1 << 53, 1 << 53]
        .into_iter()
        .zip([1, 0, -1])
        .map(|(base, step)| base + step)
        .collect();
    values.push(values[0]);

    if entry.width() == 16 {
        values.extend([(1_i128 << 100) + 1, 1 << 100, (1_i128 << 100) - 1]);
    }

    if spec.signed {
        values.extend(values.clone().into_iter().map(|value| -value));
    }

    Some(
        values
            .into_iter()
            .map(|value| Wide::from_i128(value).to_bytes(spec)[..entry.width()].to_vec())
            .collect(),
    )
}

/// The tie fixture: the greatest and least element each repeat, so the first index matters.
fn ties(dtype: &str) -> Vec<Vec<u8>> {
    let signed = numeric(dtype).int_spec().expect("integer dtype").signed;
    let edges = boundary(dtype);
    let order = |element: &&Vec<u8>| Wide::from_bytes(element, signed);
    let least = edges
        .iter()
        .min_by_key(order)
        .expect("boundary values")
        .clone();
    let greatest = edges
        .iter()
        .max_by_key(order)
        .expect("boundary values")
        .clone();

    vec![
        greatest.clone(),
        least.clone(),
        greatest.clone(),
        least.clone(),
        least,
        greatest,
    ]
}

fn rows(extremum: Extremum, dtype: &'static str) -> Vec<Scenario> {
    let shaped = |shape: &[usize], seed| {
        Operand::new(
            "input",
            dtype,
            shape,
            &pattern(dtype, shape_numel(shape), seed),
        )
    };
    let from = |elements: &[Vec<u8>]| Operand::new("input", dtype, &[elements.len()], elements);

    // The default reduction of a family: every axis, or the last axis of a paired call.
    let default = if extremum.form == Form::Pair {
        ReduceOptions::new([-1isize], false)
    } else {
        ReduceOptions::all()
    };
    let make = |name: &str, input: Operand| scenario(extremum, (name, input), &default);

    let mut out = Vec::new();
    for length in [1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        out.push(make(&format!("tail_{length}"), shaped(&[length], 3)));
    }

    out.push(make("limits", from(&boundary(dtype))));
    if let Some(values) = adjacent(dtype) {
        out.push(make("adjacent", from(&values)));
    }
    out.push(make("ties", from(&ties(dtype))));
    out.push(make(
        "all_equal",
        from(&vec![pattern(dtype, 1, 5)[0].clone(); 7]),
    ));
    out.push(make("offset", shaped(&[17], 4).offset(3)));
    out.push(make("transposed", shaped(&[5, 7], 5).transposed()));
    out.push(make(
        "n10_heap_rank",
        shaped(&[2, 1, 1, 1, 1, 1, 1, 1, 2], 16),
    ));
    out.push(make(
        "expanded",
        Operand::new("input", dtype, &[1, 5], &pattern(dtype, 5, 6)).expanded(&[4, 5]),
    ));

    let scalar_options = if extremum.form == Form::Pair {
        ReduceOptions::new([0isize], false)
    } else {
        ReduceOptions::all()
    };
    out.push(scenario(
        extremum,
        ("scalar", shaped(&[], 8)),
        &scalar_options,
    ));
    out.push(make("large", shaped(&[100_003], 7)).invariant());
    out.push(make("empty", Operand::new("input", dtype, &[0], &[])));

    if extremum.form == Form::Full {
        return out;
    }
    out.extend(axis_rows(extremum, dtype));

    out
}

/// Rows that name an axis: every axis with and without keepdim, an empty domain, a zero-output
/// reduction, many independent rows, and the errors of a bad axis list.
fn axis_rows(extremum: Extremum, dtype: &'static str) -> Vec<Scenario> {
    let shaped = |shape: &[usize], seed| {
        Operand::new(
            "input",
            dtype,
            shape,
            &pattern(dtype, shape_numel(shape), seed),
        )
    };
    let one_axis = |axis: isize, keep: bool| ReduceOptions::new([axis], keep);

    let mut out = Vec::new();
    for axis in [0isize, 1, -1] {
        for keep in [false, true] {
            out.push(scenario(
                extremum,
                (
                    &format!("axis_{axis}_keep_{keep}"),
                    shaped(&[5, 7], 9).transposed(),
                ),
                &one_axis(axis, keep),
            ));
        }
    }

    for keep in [false, true] {
        out.push(scenario(
            extremum,
            (
                &format!("n10_heap_rank_keepdim{keep}"),
                shaped(&[2, 1, 1, 1, 1, 1, 1, 1, 2], 16),
            ),
            &one_axis(-1, keep),
        ));
    }

    out.push(scenario(
        extremum,
        (
            "n10_large_empty",
            Operand::new("input", dtype, &[1 << 30, 1 << 30, 0], &[]),
        ),
        &one_axis(0, false),
    ));

    let empty = Operand::new("input", dtype, &[3, 0], &[]);
    out.push(scenario(
        extremum,
        ("empty_domain", empty.clone()),
        &one_axis(1, false),
    ));
    out.push(scenario(
        extremum,
        ("zero_output", empty),
        &one_axis(0, false),
    ));
    out.push(
        scenario(
            extremum,
            ("many_rows", shaped(&[256, 1024], 13)),
            &one_axis(1, false),
        )
        .invariant(),
    );
    out.push(failing(
        extremum,
        ("outside", ErrorKind::Index),
        (shaped(&[3, 5], 14), &one_axis(2, false)),
    ));

    match extremum.form {
        Form::Value => {
            out.push(scenario(
                extremum,
                ("multi_axis", shaped(&[3, 2, 5], 10)),
                &ReduceOptions::new([0isize, 2], true),
            ));
            out.push(failing(
                extremum,
                ("duplicate", ErrorKind::Shape),
                (shaped(&[3, 5], 14), &ReduceOptions::new([0isize, 0], false)),
            ));
        }
        Form::Index => {
            out.push(scenario(
                extremum,
                ("none_keepdim", shaped(&[4, 5], 11)),
                &ReduceOptions::new(Vec::<isize>::new(), true),
            ));
            out.push(failing(
                extremum,
                ("two_axes", ErrorKind::Shape),
                (shaped(&[3, 5], 14), &ReduceOptions::new([0isize, 1], false)),
            ));
        }
        Form::Pair | Form::Full => {}
    }

    out
}

/// The forced kernels and schedules of a case, read from the registered kernels of its
/// operation: the integer bodies run behind the same four ISA names as the float kernels.
pub(super) fn force_configs(case: &SeedCase) -> Vec<ForceConfig> {
    let Some(extremum) = extremum(&case.family) else {
        return Vec::new();
    };
    let limit = if cfg!(feature = "parallel") { 4 } else { 1 };

    enumerate_force_configs_with(extremum.operation, limit, &case.fixture, &case.attributes)
        .unwrap_or_default()
}

/// Every row of an extrema family, one dtype after another.
pub(super) fn family(family: &str) -> Vec<Scenario> {
    let extremum = extremum(family).expect("an extrema family");

    HOST_DTYPES
        .into_iter()
        .flat_map(|dtype| rows(extremum, dtype))
        .collect()
}
