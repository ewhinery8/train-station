//! Independent census of the finite F16/BF16 floor `remainder` requests.
//!
//! The census reads only a request's fixture and ticket and re-derives every fact from first
//! principles, sharing the operand-value, promotion, view and broadcast derivations of the half
//! `div_floor` census (`literal_half`) and replacing its divisor rules with `remainder`'s: there is
//! no single-element-divisor lane, so every operand starts at panel element zero and a `[1]` divisor
//! is an ordinary broadcast operand, and the iterator narrows a rank-zero wider operand to the
//! common half before the body runs, so the fixture holds the operand's original dtype while the
//! expectation reads its half conversion. Every row is evaluated element by element through the
//! independent floor-remainder oracle: the half body for a half result and the single
//! rounding in the result float for an F32 or F64 result, so the frozen output hash binds the
//! rows to its exact rule. The candidate state of a row is the pin: produced at the result dtype
//! (a half result was refused with `Dtype` before the candidate computed it).

use std::collections::HashMap;

use train_station::{Bf16, F16};

use super::literal_half::{
    Fault, broadcast_indices, category, decoded, fnv, logical_elements, narrowed, result_dtype,
    static_dtype, width,
};
use crate::correctness::half_floor_remainder::pin::{Candidate, pinned};
use crate::correctness::half_floor_remainder::{element, wider_element};
use crate::worker::{CaseRequest, TimingScope};
use crate::{Fixture, FixtureTensor, StorageBase};

/// The frozen varied panel's dividend and divisor lanes, as F32 leaves.
const DIVIDENDS: [f32; 8] = [-31.75, -5.25, -0.5, -0.0, 0.0, 0.5, 5.25, 31.75];
const DIVISORS: [f32; 8] = [0.3, -2.0, 3.0, -5.0, 5.0, 3.0, -2.0, 0.3];

/// The divisor's layout class. `remainder` has no single-element lane, so a one-element divisor of
/// rank one is `General`; only a rank-zero operand is converted to the half first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::benchmark) enum Divisor {
    General,
    RankZero,
}

/// The facts of one request, frozen by the census.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::benchmark) struct Census {
    pub id: String,
    pub dtypes: [String; 2],
    pub result: &'static str,
    pub divisor: Divisor,
    /// Whether each operand is a rank-zero wider operand converted to the half result first.
    pub narrowed_first: [bool; 2],
    pub workers: u32,
    pub tracking: u8,
    pub fixture_bytes: u64,
    pub output_bytes: u64,
    pub seed_bytes: u64,
    pub gradient_bytes: u64,
    pub candidate: Candidate,
    /// FNV-1a of the independent expectation's output bytes at the result width.
    pub output_hash: u64,
}

impl Census {
    /// The canonical line the manifest hash covers.
    #[cfg(test)]
    pub(in crate::benchmark) fn line(&self) -> String {
        format!(
            "{} {} {} {:?} {:?} w{} t{} f{} o{} s{} g{} {:?} h{:016x}",
            self.id,
            self.dtypes[0],
            self.dtypes[1],
            self.divisor,
            self.narrowed_first,
            self.workers,
            self.tracking,
            self.fixture_bytes,
            self.output_bytes,
            self.seed_bytes,
            self.gradient_bytes,
            self.candidate,
            self.output_hash
        )
    }
}

/// The frozen census facts of one half `remainder` request, for process gates outside the crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HalfRemainderFacts {
    result: &'static str,
    output_bytes: u64,
    seed_bytes: u64,
    gradient_bytes: u64,
    candidate: Candidate,
    output_hash: u64,
}

impl HalfRemainderFacts {
    /// The promoted result dtype name.
    #[inline]
    #[must_use]
    pub const fn result_dtype(&self) -> &'static str {
        self.result
    }

    /// The promoted-dtype output bytes.
    #[inline]
    #[must_use]
    pub const fn output_bytes(&self) -> u64 {
        self.output_bytes
    }

    /// The requested gradient bytes, each at its operand's own width.
    #[inline]
    #[must_use]
    pub const fn gradient_bytes(&self) -> u64 {
        self.gradient_bytes
    }

    /// What the candidate does with the row: produces the result dtype.
    #[inline]
    #[must_use]
    pub const fn candidate(&self) -> &Candidate {
        &self.candidate
    }

    /// Whether `output` has the census width and the independent expectation's hash.
    #[must_use]
    pub fn output_matches(&self, output: &[u8]) -> bool {
        output.len() as u64 == self.output_bytes && self.output_hash == fnv(output.iter().copied())
    }
}

/// Re-derives the frozen census facts of every request, sharing the expectation between rows that
/// read the same fixture.
///
/// # Errors
/// Names the first census fact a request itself breaks.
pub fn floor_remainder_half_facts(
    requests: &[CaseRequest],
) -> Result<Vec<HalfRemainderFacts>, String> {
    let mut memo = HashMap::new();
    requests
        .iter()
        .map(|request| {
            let census = census(request, Fault::None, &mut memo)?;
            Ok(HalfRemainderFacts {
                result: census.result,
                output_bytes: census.output_bytes,
                seed_bytes: census.seed_bytes,
                gradient_bytes: census.gradient_bytes,
                candidate: census.candidate,
                output_hash: census.output_hash,
            })
        })
        .collect()
}

/// Re-derives every fact of one request from its fixture and ticket.
///
/// # Errors
/// Names the first operand byte, layout, tracking or ticket fact that disagrees with the rules.
pub(in crate::benchmark) fn census(
    request: &CaseRequest,
    fault: Fault,
    memo: &mut HashMap<u64, u64>,
) -> Result<Census, String> {
    let ticket = request.timing().ok_or("no timing ticket")?;

    if request.operation_name() != "remainder" {
        return Err("not a remainder request".into());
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

    let values = operand_values(bases, tensors, dtypes)?;
    let floating = [category(dtypes[0]) == 2, category(dtypes[1]) == 2];
    let mask = ticket.tracking();
    if mask > 3 || (0..2).any(|role| mask >> role & 1 == 1 && !floating[role]) {
        return Err("a backward mask tracks a non-floating operand".into());
    }

    let result = result_dtype([
        (dtypes[0], shapes[0].is_empty()),
        (dtypes[1], shapes[1].is_empty()),
    ]);

    let is_half = matches!(result, "f16" | "bf16");
    let narrowed_first =
        [0, 1].map(|role| is_half && shapes[role].is_empty() && dtypes[role] != result);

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

    let operands = (0..2).map(|role| {
        // The fault reads a rank-zero operand at its original value, as `div_floor` does.
        let keep_original = fault == Fault::OriginalScalarDivisor && shapes[role].is_empty();
        values[role]
            .iter()
            .map(|&value| {
                if is_half && !keep_original {
                    to_half(result, value)
                } else {
                    value
                }
            })
            .collect::<Vec<_>>()
    });
    let operands: [Vec<f64>; 2] = operands.collect::<Vec<_>>().try_into().unwrap();

    let key = fnv(request.fixture().iter().copied())
        ^ fnv(result.bytes())
        ^ u64::from(fault == Fault::OriginalScalarDivisor);

    let output_hash = *memo
        .entry(key)
        .or_insert_with(|| expectation_hash(result, &operands, &pairs));

    Ok(Census {
        id: request.case_id().to_string(),
        dtypes: dtypes.map(str::to_string),
        result,
        divisor: if shapes[1].is_empty() {
            Divisor::RankZero
        } else {
            Divisor::General
        },
        narrowed_first,
        workers: ticket.workers(),
        tracking: mask,
        fixture_bytes,
        output_bytes,
        seed_bytes,
        gradient_bytes,
        candidate: pinned(result),
        output_hash,
    })
}

/// Every operand's logical values, each checked against the frozen panel narrowed to its dtype:
/// finite, and a divisor never zero. Every operand starts at panel element zero.
fn operand_values(
    bases: &[StorageBase],
    tensors: &[FixtureTensor],
    dtypes: [&str; 2],
) -> Result<[Vec<f64>; 2], String> {
    let mut values = [Vec::new(), Vec::new()];
    for role in 0..2 {
        let panel = if role == 0 { &DIVIDENDS } else { &DIVISORS };
        let stored = logical_elements(&bases[role], &tensors[role], dtypes[role])?;

        for (index, bytes) in stored.iter().enumerate() {
            let leaf = panel[index % 8];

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

    Ok(values)
}

/// `value` rounded once to the half `half`, widened again.
fn to_half(half: &str, value: f64) -> f64 {
    if half == "bf16" {
        f64::from(Bf16::from_f64(value))
    } else {
        f64::from(F16::from_f64(value))
    }
}

/// FNV-1a of the result bytes the independent oracle returns for every output element.
fn expectation_hash(result: &str, operands: &[Vec<f64>; 2], pairs: &[(usize, usize)]) -> u64 {
    let bytes = pairs.iter().flat_map(|&(first, second)| {
        let (dividend, divisor) = (operands[0][first], operands[1][second]);
        match result {
            "f16" | "bf16" => element(result, dividend, divisor).to_le_bytes().to_vec(),
            "f32" => (wider_element(result, dividend, divisor) as f32)
                .to_le_bytes()
                .to_vec(),
            _ => wider_element(result, dividend, divisor)
                .to_le_bytes()
                .to_vec(),
        }
    });

    fnv(bytes)
}
