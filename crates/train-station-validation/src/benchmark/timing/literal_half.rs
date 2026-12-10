//! Independent census of the finite F16/BF16 `div_floor` requests.
//!
//! The census reads only a request's fixture and ticket and re-derives every fact from first
//! principles: each operand element from the frozen varied panel narrowed to the operand dtype,
//! the promoted result dtype from PyTorch's category and rank rule, the divisor class from the
//! divisor's element count, and the output, seed and gradient bytes from the broadcast shape and
//! the dtypes (a seed has the result's dtype, a gradient its operand's). A half result is also
//! evaluated element by element through the independent `div_floor` oracle, so the
//! frozen output hash binds the rows to f's exact rounding rule, including the original-scalar
//! divisor that a single-element divisor reads.

#[cfg(test)]
use std::collections::HashMap;

use train_station::{Bf16, F16};

#[cfg(test)]
use crate::Fixture;
#[cfg(test)]
use crate::correctness::half_div_floor::element;
#[cfg(test)]
use crate::correctness::half_quotient::{Rounding, rounding_of};
#[cfg(test)]
use crate::worker::{CaseRequest, TimingScope};
use crate::{FixtureTensor, StorageBase};

/// The frozen varied panel's dividend and divisor lanes, as F32 leaves.
#[cfg(test)]
const DIVIDENDS: [f32; 8] = [-31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75];
#[cfg(test)]
const DIVISORS: [f32; 8] = [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3];

/// The divisor cycle element a `[1]` divisor reads.
#[cfg(test)]
const SINGLE_DIVISOR_PHASE: usize = 3;

/// A deliberately wrong derivation, which the frozen census must reject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::benchmark) enum Fault {
    None,
    /// A seed and output counted at half width even when the result is wider.
    #[cfg_attr(not(test), allow(dead_code))]
    HalfWidthSeed,
    /// A gradient counted at the result's dtype instead of its operand's.
    ResultWidthGradient,
    /// Every backward row also counted as forward (no seed, no gradient).
    ForwardOnly,
    /// An offset operand counted without its padding element.
    UnpaddedOffset,
    /// A rank-zero wider operand read at its original value instead of narrowed to the half first
    /// (the `div_floor` divisor rule, which `remainder` does not have).
    #[cfg_attr(not(test), allow(dead_code))]
    OriginalScalarDivisor,
}

/// The facts of one request, frozen by the census.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg(test)]
pub(in crate::benchmark) struct Census {
    pub id: String,
    pub dtypes: [String; 2],
    pub result: &'static str,
    pub rounding: Rounding,
    pub workers: u32,
    pub tracking: u8,
    pub fixture_bytes: u64,
    pub output_bytes: u64,
    pub seed_bytes: u64,
    pub gradient_bytes: u64,
    /// FNV-1a of the oracle's half output; absent when the promoted result is not a half.
    pub output_hash: Option<u64>,
}

#[cfg(test)]
impl Census {
    /// The canonical line the manifest hash covers.
    #[cfg(test)]
    pub(in crate::benchmark) fn line(&self) -> String {
        format!(
            "{} {} {} {:?} w{} t{} f{} o{} s{} g{} h{:?}",
            self.id,
            self.dtypes[0],
            self.dtypes[1],
            self.rounding,
            self.workers,
            self.tracking,
            self.fixture_bytes,
            self.output_bytes,
            self.seed_bytes,
            self.gradient_bytes,
            self.output_hash
        )
    }
}

pub(in crate::benchmark) fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

pub(super) fn width(dtype: &str) -> usize {
    match dtype {
        "bool" => 1,
        "f16" | "bf16" => 2,
        "f64" => 8,
        _ => 4,
    }
}

pub(super) fn category(dtype: &str) -> u8 {
    match dtype {
        "bool" => 0,
        "i32" => 1,
        _ => 2,
    }
}

/// `torch.promote_types` over the dtypes of these rows.
fn promote(left: &'static str, right: &'static str) -> &'static str {
    if left == right {
        return left;
    }

    let rank = |dtype: &str| match dtype {
        "bool" => 0,
        "i32" => 1,
        "f16" | "bf16" => 2,
        "f32" => 3,
        _ => 4,
    };

    match (left, right) {
        ("f16", "bf16") | ("bf16", "f16") => "f32",
        _ if rank(left) >= rank(right) => left,
        _ => right,
    }
}

/// The promoted result: a zero-dimensional operand yields to the dimensioned one unless its
/// category is higher.
pub(super) fn result_dtype(operands: [(&'static str, bool); 2]) -> &'static str {
    let [(left, left_zero), (right, right_zero)] = operands;
    match (left_zero, right_zero) {
        (true, false) if category(left) <= category(right) => right,
        (false, true) if category(right) <= category(left) => left,
        _ => promote(left, right),
    }
}

pub(super) fn static_dtype(dtype: &str) -> &'static str {
    ["bool", "i32", "f16", "bf16", "f32", "f64"]
        .into_iter()
        .find(|name| *name == dtype)
        .unwrap_or_else(|| unreachable!("no half floor row uses {dtype}"))
}

/// One panel leaf narrowed to `dtype` the way the literal generator specifies.
pub(super) fn narrowed(dtype: &str, role: usize, leaf: f32) -> Vec<u8> {
    match dtype {
        "f16" => F16::from_f64(f64::from(leaf)).0.to_le_bytes().to_vec(),
        "bf16" => Bf16::from_f64(f64::from(leaf)).0.to_le_bytes().to_vec(),
        "f32" => leaf.to_le_bytes().to_vec(),
        "f64" => f64::from(leaf).to_le_bytes().to_vec(),
        "i32" => {
            // Truncation toward zero; a divisor keeps its sign and has magnitude at least two.
            let magnitude = leaf.abs() as i32;
            let magnitude = if role == 1 {
                magnitude.max(2)
            } else {
                magnitude
            };

            let value = if leaf.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            };

            value.to_le_bytes().to_vec()
        }
        "bool" => vec![u8::from(role == 1 || leaf != 0.0)],
        other => unreachable!("no half floor row uses {other}"),
    }
}

pub(super) fn decoded(dtype: &str, bytes: &[u8]) -> f64 {
    match dtype {
        "f16" => f64::from(F16(u16::from_le_bytes([bytes[0], bytes[1]]))),
        "bf16" => f64::from(Bf16(u16::from_le_bytes([bytes[0], bytes[1]]))),
        "f32" => f64::from(f32::from_le_bytes(bytes[..4].try_into().unwrap())),
        "f64" => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
        "i32" => f64::from(i32::from_le_bytes(bytes[..4].try_into().unwrap())),
        _ => f64::from(bytes[0]),
    }
}

/// One operand's logical elements, read through its view (offset and strides), as raw bytes.
pub(super) fn logical_elements(
    base: &StorageBase,
    tensor: &FixtureTensor,
    dtype: &str,
) -> Result<Vec<Vec<u8>>, String> {
    let shape = tensor.shape();
    let count = shape.iter().product::<usize>();
    let element_width = width(dtype);
    let mut elements = Vec::with_capacity(count);

    for flat in 0..count {
        let mut remainder = flat;
        let mut position = tensor.byte_offset() as isize;

        for axis in (0..shape.len()).rev() {
            position += (remainder % shape[axis]) as isize * tensor.byte_strides()[axis];
            remainder /= shape[axis];
        }

        let start = usize::try_from(position).map_err(|_| "negative view offset")?;
        let bytes = base
            .bytes()
            .get(start..start + element_width)
            .ok_or("view reads outside its storage")?;
        elements.push(bytes.to_vec());
    }

    Ok(elements)
}

/// The flat operand indices of every output element of the broadcast of `shapes`.
pub(super) fn broadcast_indices(shapes: [&[usize]; 2]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let rank = shapes[0].len().max(shapes[1].len());
    let extent = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |index| shape[index])
    };

    let output: Vec<usize> = (0..rank)
        .map(|axis| extent(shapes[0], axis).max(extent(shapes[1], axis)))
        .collect();
    let count = output.iter().product::<usize>();
    let mut pairs = Vec::with_capacity(count);

    for flat in 0..count {
        let mut remainder = flat;
        let mut coordinates = vec![0; rank];

        for axis in (0..rank).rev() {
            coordinates[axis] = remainder % output[axis];
            remainder /= output[axis];
        }

        let operand = |shape: &[usize]| {
            (0..rank).fold(0, |index, axis| {
                let size = extent(shape, axis);
                index * size + if size == 1 { 0 } else { coordinates[axis] }
            })
        };
        pairs.push((operand(shapes[0]), operand(shapes[1])));
    }

    (output, pairs)
}

/// Re-derives every fact of one request from its fixture and ticket.
///
/// # Errors
/// Names the first operand byte, layout, tracking or ticket fact that disagrees with the rules.
#[cfg(test)]
pub(in crate::benchmark) fn census(
    request: &CaseRequest,
    fault: Fault,
    memo: &mut HashMap<u64, u64>,
) -> Result<Census, String> {
    let ticket = request.timing().ok_or("no timing ticket")?;

    if request.operation_name() != "div_floor" {
        return Err("not a div_floor request".into());
    }

    let expected_scope = if ticket.tracking() == 0 {
        TimingScope::ForwardWarm
    } else {
        TimingScope::ForwardBackward
    };
    if ticket.scope() != expected_scope {
        return Err("tracking and scope disagree".into());
    }

    let fixture = Fixture::decode_with(
        request.fixture(),
        crate::worker::LITERAL_BINARY_TIMING_LIMITS,
    )
    .map_err(|error| format!("fixture does not decode: {error:?}"))?;
    let bases = fixture.bases();
    let tensors = fixture.tensors();
    let dtypes = [
        static_dtype(bases[0].dtype()),
        static_dtype(bases[1].dtype()),
    ];

    // The id names the operand identities, so a converted original scalar cannot pass as its row.
    let named: Vec<_> = request.case_id().split('-').skip(2).take(2).collect();
    if named != dtypes {
        return Err(format!(
            "the id names {named:?} but the fixture holds {dtypes:?}"
        ));
    }

    let shapes = [tensors[0].shape(), tensors[1].shape()];
    let ticket_shapes = [
        &ticket.dims_a()[..usize::from(ticket.rank_a())],
        &ticket.dims_b()[..usize::from(ticket.rank_b())],
    ];

    for role in 0..2 {
        let ticket_shape: Vec<usize> = ticket_shapes[role]
            .iter()
            .map(|&dimension| dimension as usize)
            .collect();
        if shapes[role] != ticket_shape.as_slice() {
            return Err(format!("operand {role} shape differs from its ticket"));
        }
    }

    // Only a `[1]` divisor selects its element by phase; a rank-zero divisor and every other
    // operand start at panel element zero, though both one-element divisors are the original scalar.
    let single = shapes[1].iter().product::<usize>() == 1;
    let phased = shapes[1] == [1];
    let rounding = if single {
        Rounding::SingleElement
    } else {
        Rounding::General
    };

    if rounding != rounding_of(&fixture) {
        return Err("the divisor class differs from the pinned class".into());
    }

    let mut values = [Vec::new(), Vec::new()];

    for role in 0..2 {
        let phase = if role == 1 && phased {
            SINGLE_DIVISOR_PHASE
        } else {
            0
        };
        let panel = if role == 0 { &DIVIDENDS } else { &DIVISORS };
        let stored = logical_elements(&bases[role], &tensors[role], dtypes[role])?;

        for (index, bytes) in stored.iter().enumerate() {
            let leaf = panel[(index + phase) % 8];

            if *bytes != narrowed(dtypes[role], role, leaf) {
                return Err(format!(
                    "operand {role} element {index} is not the panel value"
                ));
            }

            let value = decoded(dtypes[role], bytes);
            if !value.is_finite() || (role == 1 && value == 0.0) {
                return Err(format!(
                    "operand {role} element {index} is not finite supported"
                ));
            }

            values[role].push(value);
        }
    }

    let floating = [category(dtypes[0]) == 2, category(dtypes[1]) == 2];
    let mask = ticket.tracking();
    if mask > 3 || (0..2).any(|role| mask >> role & 1 == 1 && !floating[role]) {
        return Err("a backward mask tracks a non-floating operand".into());
    }

    let result = result_dtype([
        (dtypes[0], shapes[0].is_empty()),
        (dtypes[1], shapes[1].is_empty()),
    ]);
    let (output_shape, pairs) = broadcast_indices(shapes);
    let outputs = output_shape.iter().product::<usize>() as u64;

    let result_width = match fault {
        Fault::HalfWidthSeed => 2,
        _ => width(result),
    } as u64;
    let output_bytes = outputs * result_width;

    let backward = mask != 0 && fault != Fault::ForwardOnly;
    let seed_bytes = if backward { output_bytes } else { 0 };
    let gradient_bytes = (0..2)
        .filter(|&role| backward && mask >> role & 1 == 1)
        .map(|role| {
            let own = width(if fault == Fault::ResultWidthGradient {
                result
            } else {
                dtypes[role]
            });
            (values[role].len() * own) as u64
        })
        .sum();

    // The padding element of an offset operand is storage too; the fault forgets it.
    let fixture_bytes = (0..2)
        .map(|role| {
            let padding = if fault == Fault::UnpaddedOffset {
                tensors[role].byte_offset()
            } else {
                0
            };
            (bases[role].bytes().len() - padding) as u64
        })
        .sum();

    let output_hash = matches!(result, "f16" | "bf16").then(|| {
        let key = fnv(request.fixture().iter().copied());
        *memo
            .entry(key)
            .or_insert_with(|| oracle_hash((result, rounding), &values, &pairs))
    });

    Ok(Census {
        id: request.case_id().to_string(),
        dtypes: dtypes.map(str::to_string),
        result,
        rounding,
        workers: ticket.workers(),
        tracking: mask,
        fixture_bytes,
        output_bytes,
        seed_bytes,
        gradient_bytes,
        output_hash,
    })
}

/// FNV-1a of the half bits the independent oracle returns for every output element.
#[cfg(test)]
fn oracle_hash(
    (half, rounding): (&str, Rounding),
    values: &[Vec<f64>; 2],
    pairs: &[(usize, usize)],
) -> u64 {
    let convert = |value: f64| {
        if half == "bf16" {
            f64::from(Bf16::from_f64(value))
        } else {
            f64::from(F16::from_f64(value))
        }
    };

    let bytes = pairs.iter().flat_map(|&(first, second)| {
        let dividend = convert(values[0][first]);
        let divisor = match rounding {
            Rounding::General => convert(values[1][second]),
            Rounding::SingleElement => values[1][second],
        };
        element(rounding, half, dividend, divisor).to_le_bytes()
    });

    fnv(bytes)
}
