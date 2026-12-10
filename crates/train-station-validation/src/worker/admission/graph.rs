//! Frozen graph recipe metadata at the same boundaries as their executable owners.

use super::{FixtureMetadata, StageMetadata, invalid};
use crate::ValidationError;

pub(super) fn generated(request: &crate::worker::CaseRequest) -> Result<(), ValidationError> {
    let words = crate::contract::GraphWords::decode(request.attributes())?;
    let valid = match words.get(0)? {
        6 => words.len() == 2 && matches!(words.get(1)?, 0 | 2),
        8 => words.len() == 3 && words.get(1)? <= 1 && words.get(2)? <= 1,
        9 => words.len() == 3 && words.get(1)? <= 2 && words.get(2)? <= 6,
        _ => false,
    };

    if !valid {
        return Err(invalid("generated graph has no matched executable recipe"));
    }

    let ticket = request.timing().expect("admitted ticket");
    let left = ticket.dims_a()[..ticket.rank_a() as usize]
        .iter()
        .map(|extent| *extent as usize)
        .collect::<Vec<_>>();
    let right = ticket.dims_b()[..ticket.rank_b() as usize]
        .iter()
        .map(|extent| *extent as usize)
        .collect::<Vec<_>>();

    if words.get(0)? == 8 {
        if left.len() != 2 || right.len() != 2 || left[1] != right[0] {
            return Err(invalid("generated physical Matmul geometry differs"));
        }
    } else {
        super::shapes::broadcast_shape(&left, &right)?;
        if words.get(0)? == 9 && words.get(1)? != 0 && right.len() < 2 {
            return Err(invalid(
                "generated compiled multiplier requires matrix right input",
            ));
        }
    }

    Ok(())
}

pub(super) fn validate(opcode: u32, stage: &StageMetadata) -> Result<(), ValidationError> {
    let words = crate::contract::GraphWords::decode(&stage.attributes)?;
    match opcode {
        6 if words.len() == 2
            && matches!(words.get(1)?, 0 | 2)
            && stage.inputs.tensors.len() == 2 =>
        {
            Ok(())
        }
        8 if words.len() == 3
            && words.get(1)? <= 1
            && words.get(2)? <= 1
            && stage.inputs.tensors.len() == 2 =>
        {
            Ok(())
        }
        9 if words.len() == 3
            && ((words.get(1)? <= 2 && words.get(2)? <= 6 && stage.inputs.tensors.len() == 2)
                || (words.get(1)? == 3
                    && (7..=11).contains(&words.get(2)?)
                    && stage.inputs.tensors.len() == 3)) =>
        {
            Ok(())
        }
        19 => {
            crate::ml_workload::Request::decode(&words)?;
            Ok(())
        }
        23 if matches!(words.get(1)?, 1 | 2)
            && matches!(words.len(), 4 | 5)
            && stage.inputs.tensors.len() == if words.get(1)? == 1 { 3 } else { 2 } =>
        {
            Ok(())
        }
        24 if matches!(words.len(), 3 | 4)
            && words.get(1)? == 1
            && matches!(words.get(2)?, 1 | 16 | 64)
            && stage.inputs.tensors.len() == 1 =>
        {
            Ok(())
        }
        25 => iteration(&words, &stage.inputs),
        26 if words.len() == 4
            && words.get(1)? == 1
            && words.get(2)? <= 2
            && words.get(3)? <= 3
            && stage.inputs.tensors.len() == 60 =>
        {
            Ok(())
        }
        27 => owning(&words, &stage.inputs),
        28 if words.len() == 2 && words.get(1)? == 1 && stage.inputs.tensors.len() == 5 => Ok(()),
        29 if words.len() == 7 && words.get(1)? == 1 => Ok(()),
        30 if words.len() == 5 && words.get(1)? == 1 => Ok(()),
        31..=34 => practical(&words, &stage.inputs),
        35 if words.len() == 3
            && words.get(1)? == 1
            && words.get(2)? <= 1
            && stage.inputs.tensors.len() == 1 =>
        {
            Ok(())
        }
        36 => {
            crate::contract::validate_functional_recipe(&words)?;
            if stage.inputs.tensors.len() != 1 || stage.inputs.ordinals != [0] {
                return Err(invalid("functional item parent count"));
            }

            let parent = &stage.inputs.tensors[0];
            if parent.dtype != "f32"
                || parent.shape != [512, 512]
                || parent.strides != [2048, 4]
                || parent.offset != 0
                || parent.recipe != "identity"
                || parent.leaf_id.is_some()
                || parent.content_sha256 != zero_parent_digest()
            {
                return Err(invalid(
                    "functional item parent shape, layout or tracking differs",
                ));
            }

            Ok(())
        }
        _ => Err(invalid(
            "graph admission has no matching executable recipe or attribute revision",
        )),
    }
}

fn owning(
    words: &crate::contract::GraphWords,
    inputs: &FixtureMetadata,
) -> Result<(), ValidationError> {
    if words.len() != 4
        || words.get(1)? != 1
        || words.get(2)? > 4
        || !matches!(words.get(3)?, 0 | 1 | 16 | 8192 | 9_625_000 | 38_500_000)
    {
        return Err(invalid(
            "owning construction mode, count or revision differs",
        ));
    }

    if matches!(words.get(2)?, 0 | 4) {
        if inputs.tensors.len() != 1
            || inputs.tensors[0].dtype != "f32"
            || inputs.tensors[0].shape != [words.get(3)? as usize]
            || !contiguous(&inputs.tensors[0])
        {
            return Err(invalid(
                "owning import requires its packed F32 source count",
            ));
        }
    } else if !inputs.tensors.is_empty() {
        return Err(invalid("owning fill takes no source tensors"));
    }

    Ok(())
}

fn practical(
    words: &crate::contract::GraphWords,
    inputs: &FixtureMetadata,
) -> Result<(), ValidationError> {
    if words.get(1)? != 1
        || inputs
            .tensors
            .iter()
            .any(|input| input.dtype != "f32" || input.device != "cpu")
    {
        return Err(invalid(
            "practical recipes require revision1 and F32 CPU inputs",
        ));
    }

    let valid = match words.get(0)? {
        31 => {
            words.len() == 2
                && inputs.tensors.len() == 3
                && matches!(inputs.tensors[0].shape.as_slice(), [1, 64] | [256, 64])
                && inputs.tensors[1].shape == [64, 64]
                && inputs.tensors[2].shape == [64]
        }
        32 => {
            words.len() == 7
                && words.get(2)? <= 1
                && words.get(3)? <= 1
                && matches!(words.get(4)?, 16 | 8192 | 16_777_216)
                && words.get(5)? == 6
                && words.get(6)? == 1 << 30
                && inputs.tensors.len() == 6
                && inputs
                    .tensors
                    .iter()
                    .all(|input| input.shape == [words.get(4).expect("checked count") as usize])
        }
        33 => {
            words.len() == 4
                && words.get(2)? <= 3
                && matches!(words.get(3)?, 16 | 8192 | 65_536 | 1_048_576)
                && inputs.tensors.len() == 2
                && inputs
                    .tensors
                    .iter()
                    .all(|input| input.shape == [words.get(3).expect("checked count") as usize])
        }
        34 => inline_attributes(words, inputs)?,
        _ => false,
    };

    if !valid {
        return Err(invalid("practical recipe geometry or attributes differ"));
    }
    Ok(())
}

fn inline_attributes(
    words: &crate::contract::GraphWords,
    inputs: &FixtureMetadata,
) -> Result<bool, ValidationError> {
    if words.len() != 3 || words.get(2)? > 4 {
        return Ok(false);
    }

    let mode = words.get(2)?;
    let expected = match mode {
        1 => 3,
        3 | 4 => 2,
        _ => 1,
    };

    if inputs.tensors.len() != expected {
        return Ok(false);
    }

    let shape = &inputs.tensors[0].shape;

    if !matches!(shape.as_slice(), [4, 7] | [16] | [256, 1024]) || (mode <= 1 && shape.len() != 2) {
        return Ok(false);
    }

    if mode == 1 {
        return Ok(inputs.tensors[1..]
            .iter()
            .all(|input| input.shape == shape[1..]));
    }

    if mode >= 3 {
        for input in &inputs.tensors[1..] {
            for (&left, &right) in shape.iter().rev().zip(input.shape.iter().rev()) {
                if left != right && left != 1 && right != 1 {
                    return Ok(false);
                }
            }
        }
    }

    Ok(true)
}

fn contiguous(tensor: &super::TensorMetadata) -> bool {
    let mut stride = 4;

    for (&extent, &actual) in tensor.shape.iter().zip(&tensor.strides).rev() {
        if extent > 1 && actual != stride {
            return false;
        }
        stride *= extent as isize;
    }

    true
}

fn zero_parent_digest() -> [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    *DIGEST.get_or_init(|| train_station::io::Sha256::digest(&vec![0; 512 * 512 * 4]))
}

fn iteration(
    words: &crate::contract::GraphWords,
    inputs: &FixtureMetadata,
) -> Result<(), ValidationError> {
    if words.len() != 5 || words.get(1)? != 1 || words.get(2)? > 4 || words.get(3)? > 7 {
        return Err(invalid("iteration-v1 recipe words differ"));
    }

    let mode = words.get(2)?;
    let geometry = words.get(3)?;

    if geometry == 5 {
        return Err(invalid(
            "reference-layout-gap: reverse iteration has no equal-layout reference",
        ));
    }

    let expected: Vec<usize> = match geometry {
        0 => vec![0, 3],
        1 => vec![3, 5],
        2 => vec![1024, 1025],
        3 => vec![33, 17],
        4 => vec![18],
        6 => vec![1, 33],
        7 => {
            let mut shape = vec![1; 17];
            shape[15] = 3;
            shape[16] = 5;
            shape
        }
        _ => unreachable!(),
    };

    if inputs.tensors.len() != if mode == 4 { 2 } else { 1 } || inputs.tensors[0].shape != expected
    {
        return Err(invalid("iteration input geometry differs"));
    }

    let axis = words.get(4)?;
    let valid = if mode == 2 {
        axis == u32::MAX
    } else {
        match geometry {
            0 => axis == 0,
            1 | 2 | 3 | 6 => axis <= 1,
            4 => axis == u32::MAX,
            7 => axis == u32::MAX || axis == 16,
            _ => false,
        }
    };

    if !valid || (mode == 3 && geometry == 0) {
        return Err(invalid("iteration axis or empty bulk differs"));
    }

    Ok(())
}
