//! Independently enumerated request/output/seed/slot census and sensitive build/refusal checks.

use std::collections::BTreeSet;

use train_station::{Bf16, F16};
use train_station_validation::Fixture;
use train_station_validation::worker::{
    CaseRequest, EncodedTensor, RunKind, TimingScope, TimingTicket,
};

use super::{Backward, half_rows, plain_rows};

fn expected_ids() -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for half in ["f16", "bf16"] {
        let other = if half == "f16" { "bf16" } else { "f16" };
        let pairs = [
            (format!("{half}v"), format!("{half}v")),
            (format!("{half}v"), format!("{half}1")),
            (format!("{half}1"), format!("{half}v")),
            (format!("{half}v"), format!("{half}z")),
            (format!("{half}z"), format!("{half}v")),
            (format!("{half}v"), format!("{other}z")),
            (format!("{other}z"), format!("{half}v")),
            (format!("{half}v"), "f32z".into()),
            ("f32z".into(), format!("{half}v")),
            (format!("{half}v"), "f64z".into()),
            ("f64z".into(), format!("{half}v")),
            (format!("{half}v"), "i32z".into()),
            ("i32z".into(), format!("{half}v")),
            (format!("{half}v"), "boolz".into()),
            ("boolz".into(), format!("{half}v")),
            ("i32v".into(), format!("{half}z")),
            (format!("{half}z"), "i32v".into()),
            ("boolv".into(), format!("{half}z")),
            (format!("{half}z"), "boolv".into()),
        ];
        for (left, right) in pairs {
            let float = |label: &str| !label.starts_with("i32") && !label.starts_with("bool");
            let allowed = u8::from(float(&left)) | (u8::from(float(&right)) << 1);
            for pattern in ["Varied", "Mixed"] {
                for count in [17, 65537] {
                    for tracking in (1..=3).filter(|mask| mask & !allowed == 0) {
                        for workers in [1, 4] {
                            ids.insert(format!("div_trunc-bwd-{half}-{left}-{right}-{pattern}-n{count}-t{tracking}-w{workers}"));
                        }
                    }
                }
            }
        }
    }
    ids
}

fn width(dtype: &str) -> usize {
    match dtype {
        "f16" | "bf16" => 2,
        "f64" => 8,
        "bool" => 1,
        _ => 4,
    }
}

fn encode(dtype: &str, value: f64) -> Vec<u8> {
    match dtype {
        "f16" => F16::from_f64(value).0.to_le_bytes().to_vec(),
        "bf16" => Bf16::from_f64(value).0.to_le_bytes().to_vec(),
        "f32" => (value as f32).to_le_bytes().to_vec(),
        "f64" => value.to_le_bytes().to_vec(),
        "i32" => (value.round() as i32).to_le_bytes().to_vec(),
        "bool" => vec![u8::from(value != 0.0)],
        _ => panic!("unknown frozen dtype"),
    }
}

fn read(dtype: &str, bytes: &[u8]) -> f64 {
    match dtype {
        "f16" => f64::from(F16(u16::from_le_bytes(bytes[..2].try_into().unwrap()))),
        "bf16" => f64::from(Bf16(u16::from_le_bytes(bytes[..2].try_into().unwrap()))),
        "f32" => f64::from(f32::from_le_bytes(bytes[..4].try_into().unwrap())),
        "f64" => f64::from_le_bytes(bytes[..8].try_into().unwrap()),
        "i32" => f64::from(i32::from_le_bytes(bytes[..4].try_into().unwrap())),
        "bool" => f64::from(bytes[0]),
        _ => panic!("unknown frozen dtype"),
    }
}

/// Independent encoded operand, including the two repaired zero domains and original scalar.
fn operand_bytes(label: &str, pattern: &str, (slot, count): (usize, usize)) -> Vec<u8> {
    let (dtype, suffix) = label.split_at(label.len() - 1);
    let elements = if suffix == "v" { count } else { 1 };
    let mut bytes = Vec::new();
    for position in 0..elements {
        let at = if suffix == "v" {
            position
        } else if slot == 0 {
            7
        } else {
            3
        };
        let value = if dtype == "bool" {
            1.0
        } else if slot == 1 && suffix != "v" && dtype != "i32" {
            if pattern == "Varied" { 0.7 } else { -0.1 }
        } else {
            match (pattern, slot) {
                ("Varied", 0) => (((at * 37 + 11) % 201) as i32 - 100) as f64 * 0.5,
                ("Varied", _) => 1.0 + ((at * 13 + 5) % 61) as f64 * 0.25,
                ("Mixed", 0) => {
                    let value = (((at * 29 + 7) % 997) + 1) as f64 * 0.25;
                    if at / 3 % 2 == 0 { value } else { -value }
                }
                ("Mixed", _) => {
                    let value = [0.5, 1.0, 1.5, 3.0, 7.25, 100.0][at % 6];
                    if at % 2 == 0 { value } else { -value }
                }
                _ => panic!("unknown frozen pattern"),
            }
        };
        let word = encode(dtype, value);
        let word = if read(dtype, &word) != 0.0 {
            word
        } else {
            encode(dtype, if dtype == "i32" { 1.0 } else { 0.25 })
        };
        bytes.extend(word);
    }
    bytes
}

fn zero_gradient(fixture: &Fixture, slot: usize) -> EncodedTensor {
    let shape = fixture.tensors()[slot].shape();
    EncodedTensor::new(
        shape.iter().map(|&dim| dim as u64).collect(),
        vec![0; shape.iter().product::<usize>() * width(fixture.bases()[slot].dtype())],
    )
}

/// The independent seeded/publication census. No missing slot can stand for a zero gradient.
pub(super) fn agrees(row: &Backward) -> bool {
    let fixture = Fixture::decode(row.request.fixture()).unwrap();
    let seeded = Fixture::decode(row.seeded.fixture()).unwrap();
    let ticket = row.request.timing().unwrap();
    let parts: Vec<_> = row.request.case_id().split('-').collect();
    let mask_index = if parts.len() == 9 {
        7
    } else if parts.len() == 8 {
        6
    } else {
        return false;
    };
    let Some(tracking) = parts[mask_index]
        .strip_prefix('t')
        .and_then(|value| value.parse::<u8>().ok())
    else {
        return false;
    };
    let Some(workers) = parts[mask_index + 1]
        .strip_prefix('w')
        .and_then(|value| value.parse::<u32>().ok())
    else {
        return false;
    };
    let shapes = [0, 1].map(|slot| {
        let shape = fixture.tensors()[slot].shape();
        let mut dimensions = [1; 3];
        for (axis, &dim) in shape.iter().enumerate() {
            dimensions[axis] = dim as u32;
        }
        (shape.len() as u8, dimensions)
    });
    let expected = CaseRequest::new(
        row.request.case_id(),
        ("div_trunc", "1.0.0"),
        (vec![], row.request.fixture().to_vec()),
    )
    .with_timing(
        TimingTicket::new(TimingScope::ForwardBackward, 128, workers)
            .with_tracking(tracking)
            .with_warmup(8)
            .with_shape(shapes[0], shapes[1]),
    );
    if row.request != expected
        || row.seeded.case_id() != format!("{}-seeded", row.request.case_id())
    {
        return false;
    }
    let shape = row.output.shape();
    let elements = shape.iter().product::<u64>() as usize;
    let wire_seed = if row.output_dtype == "f64" {
        1.0f64.to_le_bytes().repeat(elements)
    } else {
        1.0f32.to_le_bytes().repeat(elements)
    };
    if ticket.scope() != TimingScope::ForwardBackward
        || row.request.seed().is_some()
        || row.seeded.run_kind() != RunKind::Vjp
        || fixture.bases() != seeded.bases()
        || row.seed
            != EncodedTensor::new(
                shape.to_vec(),
                (0..elements)
                    .flat_map(|_| encode(&row.output_dtype, 1.0))
                    .collect(),
            )
        || row.seeded.seed() != Some(&EncodedTensor::new(shape.to_vec(), wire_seed))
    {
        return false;
    }
    let mut bytes = row.output.bytes().len() as u64;
    for slot in 0..2 {
        let wanted = ticket.tracks(slot);
        if seeded.tensors()[slot].leaf_id().is_some() != wanted
            || row.operand_dtypes[slot] != fixture.bases()[slot].dtype()
            || (wanted
                && !matches!(
                    row.operand_dtypes[slot].as_str(),
                    "f16" | "bf16" | "f32" | "f64"
                ))
        {
            return false;
        }
        let expected = wanted.then(|| zero_gradient(&fixture, slot));
        if row.gradients[slot] != expected {
            return false;
        }
        if let Some(gradient) = expected {
            bytes += gradient.bytes().len() as u64;
        }
    }
    bytes == row.published_bytes()
}

#[test]
fn div_trunc_backward_half_census_freezes_all_656_requests_operands_and_results() {
    let rows = half_rows();
    assert_eq!(rows.len(), 656);
    assert_eq!(
        rows.iter()
            .map(|row| row.request.case_id().to_owned())
            .collect::<BTreeSet<_>>(),
        expected_ids()
    );
    let mut original_scalar_differences = 0;
    for row in &rows {
        assert!(agrees(row), "{}", row.request.case_id());
        let parts: Vec<_> = row.request.case_id().split('-').collect();
        let count = parts[6][1..].parse::<usize>().unwrap();
        let fixture = Fixture::decode(row.request.fixture()).unwrap();
        let mut values = [vec![], vec![]];
        for slot in 0..2 {
            let label = parts[3 + slot];
            let (dtype, suffix) = label.split_at(label.len() - 1);
            let expected = operand_bytes(label, parts[5], (slot, count));
            assert_eq!(fixture.bases()[slot].dtype(), dtype);
            assert_eq!(fixture.bases()[slot].bytes(), expected);
            let shape = if suffix == "v" {
                vec![count]
            } else if suffix == "1" {
                vec![1]
            } else {
                vec![]
            };
            assert_eq!(fixture.tensors()[slot].shape(), shape);
            assert_eq!(
                fixture.tensors()[slot].byte_strides(),
                vec![width(dtype) as isize; shape.len()]
            );
            let tensor = &fixture.tensors()[slot];
            let id = if slot == 0 { "left" } else { "right" };
            assert_eq!(tensor.name(), id);
            assert_eq!(tensor.base_id(), id);
            assert_eq!(tensor.byte_offset(), 0);
            assert_eq!(tensor.leaf_id(), None);
            assert_eq!(
                tensor.view_recipe(),
                &train_station_validation::ViewRecipe::Identity
            );
            for word in expected.chunks_exact(width(dtype)) {
                let value = read(dtype, word);
                assert!(value != 0.0 && value.is_finite());
                values[slot].push(value);
            }
        }
        let half = parts[2];
        let scalar_divisor = values[1].len() == 1;
        let rounded = |value| read(half, &encode(half, value));
        let mut expected = Vec::new();
        let mut wrongly_converted = Vec::new();
        for position in 0..count {
            let dividend = rounded(values[0][position % values[0].len()]) as f32;
            let original = values[1][position % values[1].len()];
            let divisor = if scalar_divisor {
                original
            } else {
                rounded(original)
            } as f32;
            let quotient = f64::from(dividend / divisor);
            let value = if scalar_divisor {
                quotient.trunc()
            } else {
                rounded(quotient).trunc()
            };
            expected.extend(encode(half, value));
            wrongly_converted.extend(encode(
                half,
                f64::from(dividend / rounded(original) as f32).trunc(),
            ));
        }
        assert_eq!(row.output_dtype, half);
        assert_eq!(row.output, EncodedTensor::new(vec![count as u64], expected));
        if scalar_divisor && wrongly_converted != row.output.bytes() {
            original_scalar_differences += 1;
        }
        if let Some(historical) = &row.historical {
            let bytes = (0..count)
                .flat_map(|position| {
                    let left = values[0][position % values[0].len()] as f32;
                    let right = values[1][position % values[1].len()] as f32;
                    (left / right).trunc().to_le_bytes()
                })
                .collect();
            assert_eq!(historical, &EncodedTensor::new(vec![count as u64], bytes));
        }
    }
    assert!(original_scalar_differences > 0);
    println!(
        "half backward census:656 rows; original-scalar distinctions:{original_scalar_differences}"
    );
}

#[test]
fn div_trunc_backward_plain_output_seed_and_input_slots_keep_scalar_ranks() {
    let rows = plain_rows();
    assert_eq!(rows.len(), 432);
    let mut rank_zero = 0;
    for row in &rows {
        assert!(agrees(row), "{}", row.request.case_id());
        let fixture = Fixture::decode(row.request.fixture()).unwrap();
        let rank = fixture
            .tensors()
            .iter()
            .map(|tensor| tensor.shape().len())
            .max()
            .unwrap();
        assert_eq!(row.output.shape().len(), rank);
        assert_eq!(row.seed.shape(), row.output.shape());
        assert_eq!(row.output, plain_output(&fixture));
        assert_eq!(
            row.output.bytes().len(),
            row.output.shape().iter().product::<u64>() as usize * width(&row.output_dtype)
        );
        if rank == 0 {
            rank_zero += 1;
            assert!(row.output.shape().is_empty());
            assert_eq!(row.seed.bytes(), encode(&row.output_dtype, 1.0));
        }
    }
    assert_eq!(rank_zero, 24);
}

/// Independent right-aligned broadcast indexing over the literal storage.
fn plain_output(fixture: &Fixture) -> EncodedTensor {
    let dtype = fixture.bases()[0].dtype();
    let left = fixture.tensors()[0].shape();
    let right = fixture.tensors()[1].shape();
    let rank = left.len().max(right.len());
    let extent = |shape: &[usize], axis: usize| {
        axis.checked_sub(rank - shape.len())
            .map_or(1, |axis| shape[axis])
    };
    let shape: Vec<_> = (0..rank)
        .map(|axis| extent(left, axis).max(extent(right, axis)))
        .collect();
    let mut bytes = Vec::new();
    for position in 0..shape.iter().product::<usize>() {
        let values = [left, right].map(|input| {
            let mut input_index = 0;
            for axis in 0..rank {
                let output_stride: usize = shape[axis + 1..].iter().product();
                let coordinate = position / output_stride % shape[axis];
                input_index *= extent(input, axis);
                if extent(input, axis) != 1 {
                    input_index += coordinate;
                }
            }
            input_index
        });
        let first = read(
            dtype,
            &fixture.bases()[0].bytes()[values[0] * width(dtype)..],
        );
        let second = read(
            dtype,
            &fixture.bases()[1].bytes()[values[1] * width(dtype)..],
        );
        let quotient = if dtype == "f64" {
            (first / second).trunc()
        } else {
            f64::from((first as f32 / second as f32).trunc())
        };
        bytes.extend(encode(dtype, quotient));
    }
    EncodedTensor::new(shape.iter().map(|&dim| dim as u64).collect(), bytes)
}
