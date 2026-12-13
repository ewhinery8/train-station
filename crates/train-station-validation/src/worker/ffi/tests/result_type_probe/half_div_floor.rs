//! Direct native observations of F16/BF16 `div_floor` (`at::div(..., "floor")`, recipe 121) per
//! divisor class and CPU lane, before any independent model of the quotient exists.
//!
//! PyTorch v2.14.0 `cpu/BinaryOpsKernel.cpp::div_floor_kernel` runs a half quotient through one of
//! two bodies: a single-element divisor takes the F32 `div_floor_floating` once and narrows
//! (`original_scalar_value<float>`), every other divisor runs `div_floor_floating` in the half type
//! per tail element and `div_floor_floating_vec<Vectorized<Half>>` per full vector pair. The probe
//! records, for each element, which lane produced it (full `2 * Vectorized<half>::size()` chunks or
//! the remainder tail) and which of three rounding hypotheses its native bits equal. The
//! hypotheses classify observations; they are not an oracle, and no candidate or ledger claim is
//! made. The lane width (16 half lanes per vector, 32 per loop iteration) is the AVX2 width of the
//! recorded host; the table does not depend on it, because no element distinguishes the two lanes.

use std::collections::BTreeMap;

use super::half_div_floor_hypotheses::{FORMATS, Format, MODELS};
use super::shaped;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{code_of, run_typed_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

/// Half lanes per vectorized loop iteration (two AVX2 `Vectorized<half>` of 16).
pub(super) const CHUNK: usize = 32;

/// Dividend period: prime, so a cycle of dividends meets every divisor-list length.
pub(super) const DIVIDEND_PERIOD: usize = 97;

/// One divisor of a row: its dtype, shape, layout and element values.
#[derive(Clone, Debug)]
struct Divisor {
    label: String,
    dtype: &'static str,
    shape: Vec<i64>,
    /// Elements stored (one for a rank-zero or expanded divisor).
    values: Vec<f64>,
}

impl Divisor {
    fn new(dtype: &'static str, shape: &[i64], values: &[f64]) -> Self {
        Self {
            label: format!("{dtype}{shape:?}{values:?}"),
            dtype,
            shape: shape.to_vec(),
            values: values.to_vec(),
        }
    }

    /// The divisor class ATen sees: one element (or every stride zero) is single-element.
    fn is_single_element(&self) -> bool {
        self.shape.iter().product::<i64>() <= 1
    }
}

/// The divisor class under which a row is recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Class {
    General,
    SingleElement,
}

/// Which of the two lane kinds produced an element.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Lane {
    Vector,
    Tail,
}

/// Dividends: nine IEEE specials and the half bit patterns spread over the finite range, signs
/// alternating, so a cycle meets tie, subnormal, large and overflowing quotients.
fn dividends(format: Format) -> Vec<f32> {
    let tiny = format.widen(1);
    let maximum = format.widen(format.maximum());
    let mut values = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        tiny,
        1.0,
        7.5,
        -7.5,
        maximum,
    ];

    let stride = u32::from(format.maximum()) / (DIVIDEND_PERIOD - values.len()) as u32;
    for index in 0..(DIVIDEND_PERIOD - values.len()) as u32 {
        let value = format.widen((1 + index * stride) as u16);
        values.push(if index % 2 == 0 { value } else { -value });
    }

    values
}

/// General-divisor values: IEEE specials, rounding-contrast divisors and sign changes.
pub(super) fn general_divisors(format: Format) -> Vec<f32> {
    vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        format.widen(1),
        1.0,
        3.0,
        0.1,
        0.7,
        5.5,
        -3.0,
    ]
}

/// The half dividends `offset..offset + count` of the cycle.
pub(super) fn dividend_row(format: Format, (count, offset): (usize, usize)) -> Vec<f32> {
    let cycle = dividends(format);

    (0..count)
        .map(|index| cycle[(index + offset) % cycle.len()])
        .collect()
}

/// The dtype's bytes for each of `values`; a half narrows once, an integer takes the truncated
/// value and F32/F64 keep the value.
fn dtype_bytes(dtype: &str, values: &[f64]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            "f32" => (value as f32).to_le_bytes().to_vec(),
            "f64" => value.to_le_bytes().to_vec(),
            "f16" => FORMATS[0].bytes(&[value as f32]),
            "bf16" => FORMATS[1].bytes(&[value as f32]),
            "bool" | "u8" | "i8" => (value as i8).to_le_bytes().to_vec(),
            "i32" => (value as i32).to_le_bytes().to_vec(),
            "u64" => (value as u64).to_le_bytes().to_vec(),
            other => unreachable!("{other} is not a probed divisor dtype"),
        })
        .collect()
}

/// One native observation: the half result bits, element by element, with the operand values the
/// hypotheses need.
pub(super) struct Observation {
    pub(super) class: Class,
    pub(super) format: Format,
    pub(super) dividends: Vec<f32>,
    /// The divisor of each element as the general body sees it (converted to the half first).
    pub(super) converted_divisors: Vec<f32>,
    /// The divisor of each element as the single-element body sees it (the original value in F32).
    pub(super) original_divisors: Vec<f32>,
    pub(super) native: Vec<u16>,
}

/// Runs `dividends / divisor` natively and decodes the half result.
fn observe(
    context: &NativeContext,
    (format, dividends): (Format, Vec<f32>),
    divisor: &Divisor,
) -> Observation {
    let count = dividends.len();
    let left = shaped(format.name, &[count as i64], format.bytes(&dividends));
    let right = shaped(
        divisor.dtype,
        &divisor.shape,
        dtype_bytes(divisor.dtype, &divisor.values),
    );

    let class = if divisor.is_single_element() {
        Class::SingleElement
    } else {
        Class::General
    };

    let (code, bytes) = run_typed_in(context, (RecipeId::DivFloor, &[left, right], &[]))
        .unwrap_or_else(|error| panic!("{}: {error}", divisor.label));
    assert_eq!(code, code_of(format.name), "{} result dtype", divisor.label);
    let (pairs, _) = bytes.as_chunks::<2>();
    assert_eq!(pairs.len(), count, "{} result length", divisor.label);

    // The divisor value of element `index` as stored: a rank-zero, one-element or expanded
    // divisor repeats its single value.
    let stored = |index: usize| divisor.values[index % divisor.values.len()];
    let converted = |value: f64| {
        let bytes = dtype_bytes(divisor.dtype, &[value]);
        let integer = |bytes: &[u8]| match divisor.dtype {
            "bool" | "u8" | "i8" => f32::from(bytes[0] as i8),
            "i32" => i32::from_le_bytes(bytes.try_into().unwrap()) as f32,
            _ => u64::from_le_bytes(bytes.try_into().unwrap()) as f32,
        };
        match divisor.dtype {
            "f16" => FORMATS[0].widen(u16::from_le_bytes(bytes.try_into().unwrap())),
            "bf16" => FORMATS[1].widen(u16::from_le_bytes(bytes.try_into().unwrap())),
            "f32" => f32::from_le_bytes(bytes.try_into().unwrap()),
            "f64" => f64::from_le_bytes(bytes.try_into().unwrap()) as f32,
            _ => integer(&bytes),
        }
    };
    let original: Vec<f32> = (0..count).map(|index| converted(stored(index))).collect();
    let general = original
        .iter()
        .map(|&value| format.widen(format.narrow(value)))
        .collect();

    Observation {
        class,
        format,
        dividends,
        converted_divisors: general,
        original_divisors: original,
        native: pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect(),
    }
}

impl Observation {
    /// Whether two half bit patterns are equal, any NaN equal to any NaN.
    pub(super) fn same(&self, left: u16, right: u16) -> bool {
        left == right || (self.format.widen(left).is_nan() && self.format.widen(right).is_nan())
    }

    /// The lane of element `index` in a result of this length.
    fn lane(&self, index: usize) -> Lane {
        if index < self.native.len() / CHUNK * CHUNK {
            Lane::Vector
        } else {
            Lane::Tail
        }
    }

    /// The bit mask of hypotheses S, T and V (bits 0, 1, 2) that equal native element `index`.
    fn mask(&self, index: usize) -> usize {
        MODELS
            .iter()
            .enumerate()
            .filter(|(_, model)| {
                let divisor = match self.class {
                    Class::SingleElement => self.original_divisors[index],
                    Class::General => self.converted_divisors[index],
                };
                let bits = model(self.format, self.dividends[index], divisor);

                self.same(bits, self.native[index])
            })
            .fold(0, |mask, (bit, _)| mask | 1 << bit)
    }
}

/// Elements per hypothesis mask, per half, divisor class and lane.
type Table = BTreeMap<(&'static str, Class, Lane), [usize; 8]>;

fn record(table: &mut Table, observation: &Observation) {
    for index in 0..observation.native.len() {
        let key = (
            observation.format.name,
            observation.class,
            observation.lane(index),
        );
        table.entry(key).or_default()[observation.mask(index)] += 1;
    }
}

/// The single-element divisors (dtype, shape, values): same-half and one-element shapes,
/// original-dtype values that are not halves, wide-quotient and zero/infinite F32 values.
fn single_element_divisors(format: Format) -> Vec<Divisor> {
    let maximum = f64::from(format.widen(format.maximum()));
    let tiny = f64::from(format.widen(1));
    let threshold = if format.brain { 257.0 } else { 2049.0 };
    let half = format.name;
    let mut divisors = Vec::new();

    for value in [
        0.1,
        0.7,
        3.0,
        -3.0,
        5.5,
        0.0,
        -0.0,
        tiny,
        maximum,
        f64::INFINITY,
        f64::NAN,
    ] {
        divisors.push(Divisor::new(half, &[], &[value]));
    }

    for value in [3.0, 0.7] {
        divisors.push(Divisor::new(half, &[1], &[value]));
        divisors.push(Divisor::new(half, &[1, 1], &[value]));
    }

    for value in [0.1, 3.3333333, -0.3, 1.0e-40, 1.0e-30, 3.0e38] {
        divisors.push(Divisor::new("f32", &[], &[value]));
    }

    for value in [0.7, 1.0e-300, 1.0e300] {
        divisors.push(Divisor::new("f64", &[], &[value]));
    }

    for value in [threshold, 3.0, -3.0, 0.0] {
        divisors.push(Divisor::new("i32", &[], &[value]));
    }

    divisors.push(Divisor::new("u64", &[], &[threshold + 2.0]));
    divisors.push(Divisor::new("bool", &[], &[1.0]));
    divisors.push(Divisor::new("bool", &[], &[0.0]));

    divisors
}

/// Every row of one half: the general divisor vector (a mixed chunk-and-tail result, then
/// tail-only slices of the same pair cycle), integer divisor vectors, every single-element
/// divisor over mixed and tail-only dividends. A stride-zero expanded divisor is not a row: the native
/// harness materializes it into a vector, so a `[1]` divisor observes the single-element class.
pub(super) fn observations(context: &NativeContext, format: Format) -> Vec<Observation> {
    let mut rows = Vec::new();
    let divisors = general_divisors(format);
    let cycle = DIVIDEND_PERIOD * divisors.len();

    let general = |count: usize, offset: usize| {
        let values: Vec<f64> = (0..count)
            .map(|index| f64::from(divisors[(index + offset) % divisors.len()]))
            .collect();

        (
            dividend_row(format, (count, offset)),
            Divisor::new(format.name, &[count as i64], &values),
        )
    };

    let (dividend, divisor) = general(cycle, 0);
    rows.push(observe(context, (format, dividend), &divisor));

    for offset in (0..cycle).step_by(CHUNK - 1) {
        let (dividend, divisor) = general(CHUNK - 1, offset);
        rows.push(observe(context, (format, dividend), &divisor));
    }

    for (offset, count) in [(0, CHUNK), (5, 2 * CHUNK), (11, 3 * CHUNK + 5)] {
        let (dividend, divisor) = general(count, offset);
        rows.push(observe(context, (format, dividend), &divisor));
    }

    let threshold = if format.brain { 257.0 } else { 2049.0 };
    for (integer, values) in [
        ("i32", vec![threshold, 3.0, -3.0, 7.0, 0.0]),
        ("u64", vec![threshold + 2.0, 3.0, 5.0]),
    ] {
        for (count, offset) in [(CHUNK + 5, 0), (CHUNK - 1, 3)] {
            let repeated: Vec<f64> = (0..count).map(|i| values[i % values.len()]).collect();
            let divisor = Divisor::new(integer, &[count as i64], &repeated);
            rows.push(observe(
                context,
                (format, dividend_row(format, (count, offset))),
                &divisor,
            ));
        }
    }

    for divisor in single_element_divisors(format) {
        let layouts = [(DIVIDEND_PERIOD, 0), (CHUNK - 1, 0), (CHUNK - 1, 31)]
            .into_iter()
            .chain([(CHUNK - 1, 62), (CHUNK - 1, 93)]);
        for layout in layouts {
            rows.push(observe(
                context,
                (format, dividend_row(format, layout)),
                &divisor,
            ));
        }
    }

    rows
}

/// The observation table: per worker budget it is identical, every element is classified, and the
/// counts are the pinned facts f02 models.
#[test]
#[allow(clippy::print_stdout)]
fn half_div_floor_native_per_class_and_lane_observations() {
    let mut tables = Vec::new();
    for workers in [1, 4] {
        let context =
            NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers)).unwrap();

        let mut table = Table::new();
        let mut all = Vec::new();

        for format in FORMATS {
            all.extend(observations(&context, format));
        }
        all.iter().for_each(|row| record(&mut table, row));
        let rows = all.len();
        println!("half div_floor native workers={workers}: rows={rows}");

        if workers == 1 {
            print_distinguishing_elements(&all);
        }

        for ((half, class, lane), counts) in &table {
            println!(
                "half div_floor native workers={workers} {half} {class:?} {lane:?} by S/T/V mask 0..7 {counts:?}"
            );
        }
        tables.push(table);
    }

    assert_eq!(tables[0], tables[1]);
    let observed: Vec<_> = tables[0]
        .iter()
        .map(|(&(half, class, lane), &counts)| (half, class, lane, counts))
        .collect();
    assert_eq!(observed, EXPECTED_TABLE);

    // Every native element equals at least one hypothesis, the single-element class always equals
    // the F32 body S (bit 0) and the general class always equals the per-step half body V (bit 2).
    for (_, class, _, counts) in &observed {
        assert_eq!(counts[0], 0);
        let required = if *class == Class::SingleElement { 1 } else { 4 };
        assert!(
            (0..8)
                .filter(|mask| mask & required == 0)
                .all(|mask| counts[mask] == 0)
        );
    }
}

/// Elements per mask 0..7 (S = F32 body, T = half-typed scalar body, V = per-step half vector
/// body): the general divisor class is V in both lanes, including its tail, and the
/// single-element class is S in both lanes; T is never required and rejected where it differs.
const EXPECTED_TABLE: [(&str, Class, Lane, [usize; 8]); 8] = [
    (
        "bf16",
        Class::General,
        Lane::Vector,
        [0, 0, 0, 0, 2, 0, 0, 1406],
    ),
    (
        "bf16",
        Class::General,
        Lane::Tail,
        [0, 0, 0, 0, 2, 0, 0, 1265],
    ),
    (
        "bf16",
        Class::SingleElement,
        Lane::Vector,
        [0, 0, 0, 5, 0, 0, 0, 2971],
    ),
    (
        "bf16",
        Class::SingleElement,
        Lane::Tail,
        [0, 0, 0, 5, 0, 0, 0, 3870],
    ),
    (
        "f16",
        Class::General,
        Lane::Vector,
        [0, 0, 0, 0, 10, 0, 0, 1398],
    ),
    (
        "f16",
        Class::General,
        Lane::Tail,
        [0, 0, 0, 0, 10, 0, 0, 1257],
    ),
    (
        "f16",
        Class::SingleElement,
        Lane::Vector,
        [0, 0, 0, 27, 0, 1, 0, 2948],
    ),
    (
        "f16",
        Class::SingleElement,
        Lane::Tail,
        [0, 0, 0, 27, 0, 1, 0, 3847],
    ),
];

/// Prints every element whose native bits some hypothesis rejects: the evidence behind the table.
#[allow(clippy::print_stdout)]
fn print_distinguishing_elements(rows: &[Observation]) {
    for row in rows {
        for index in (0..row.native.len()).filter(|&index| row.mask(index) != 7) {
            let divisor = match row.class {
                Class::SingleElement => row.original_divisors[index],
                Class::General => row.converted_divisors[index],
            };
            println!(
                "half div_floor distinguishing {} {:?} {:?} dividend={:?} divisor={divisor:?} native={:#06x} mask={}",
                row.format.name,
                row.class,
                row.lane(index),
                row.dividends[index],
                row.native[index],
                row.mask(index)
            );
        }
    }
}
