//! Frozen iteration-v1 work and exact observations. Floating payloads retain their raw words.

use train_station::{BackwardOptions, F32_DTYPE, F64_DTYPE, IndexSpec, Tensor, TensorIteratorExt};

use crate::ValidationError;
use crate::contract::{GraphWords, operation_error};

pub(super) const OPCODE: u32 = 25;
const SCALAR: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Recipe {
    mode: u32,
    geometry: u32,
    axis: Option<usize>,
}

impl Recipe {
    fn decode(words: &GraphWords) -> Result<Self, ValidationError> {
        if words.len() != 5 || words.get(1)? != 1 || words.get(2)? > 4 || words.get(3)? > 7 {
            return Err(ValidationError::setup(
                "iteration-v1 requires five valid recipe words",
            ));
        }
        let axis = words.get(4)?;
        let recipe = Self {
            mode: words.get(2)?,
            geometry: words.get(3)?,
            axis: (axis != SCALAR).then_some(axis as usize),
        };

        let valid_axis = if recipe.mode == 2 {
            recipe.axis.is_none()
        } else {
            match recipe.geometry {
                0 => recipe.axis == Some(0),
                1 | 2 | 3 | 6 => matches!(recipe.axis, Some(0 | 1)),
                4 | 5 => recipe.axis.is_none(),
                7 => matches!(recipe.axis, None | Some(16)),
                _ => unreachable!(),
            }
        };

        if !valid_axis || (recipe.mode == 3 && recipe.geometry == 0) {
            return Err(ValidationError::setup(
                "inapplicable iteration-v1 axis or empty bulk",
            ));
        }

        Ok(recipe)
    }

    fn base_shape(self) -> Vec<usize> {
        match self.geometry {
            0 => vec![0, 3],
            1 => vec![3, 5],
            2 => vec![1024, 1025],
            3 => vec![33, 17],
            4 => vec![18],
            5 => vec![17],
            6 => vec![1, 33],
            7 => {
                let mut shape = vec![1; 17];
                shape[15] = 3;
                shape[16] = 5;
                shape
            }
            _ => unreachable!(),
        }
    }

    fn view(self, base: &Tensor) -> Result<Tensor, ValidationError> {
        match self.geometry {
            3 => base.transpose(0, 1),
            4 => base.narrow(0, 1, 17),
            5 => base.index(&[IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            }]),
            6 => base.expand(&[17, 33]),
            _ => return Ok(base.clone()),
        }
        .map_err(operation_error)
    }
}

pub(super) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let recipe = Recipe::decode(words)?;
    let expected_inputs = if recipe.mode == 4 { 2 } else { 1 };

    if inputs.len() != expected_inputs {
        return Err(ValidationError::setup(
            "iteration-v1 input count differs from lifecycle",
        ));
    }

    let input = &inputs[0];
    let dtype = input.dtype().identity();
    if input.shape() != recipe.base_shape()
        || ![F32_DTYPE.identity(), F64_DTYPE.identity()].contains(&dtype)
    {
        return Err(ValidationError::setup(
            "iteration-v1 base shape or dtype differs",
        ));
    }

    let _record = if recipe.mode == 4 {
        train_station::enable_grad()
    } else {
        train_station::no_grad()
    };

    let base = input
        .detach()
        .requires_grad(recipe.mode == 4)
        .map_err(operation_error)?;
    let view = recipe.view(&base)?;
    let width = input.dtype().width();

    let mut packet = vec![
        1,
        recipe.mode as i64,
        recipe.geometry as i64,
        recipe.axis.map_or(-1, |axis| axis as i64),
        width as i64,
        0,
        0,
    ];

    match recipe.mode {
        0 => short(&view, recipe.axis, &mut packet)?,
        1 => collect(&view, recipe.axis, &mut packet)?,
        2 => {
            packet[6] = view.numel() as i64;
            packet.push(checksum(&view)? as i64);
        }
        3 => bulk(&view, recipe.axis, &mut packet)?,
        4 => sparse((&base, &view, &inputs[1]), recipe.axis, &mut packet)?,
        _ => unreachable!(),
    }

    let count = packet.len();
    Tensor::from_iter(packet, &[count]).map_err(operation_error)
}

fn short(view: &Tensor, axis: Option<usize>, packet: &mut Vec<i64>) -> Result<(), ValidationError> {
    let item = match axis {
        Some(axis) => view
            .iter_axis(axis as isize)
            .map_err(operation_error)?
            .next(),
        None => view.iter().next(),
    };

    packet[5] = i64::from(item.is_some());
    packet.push(packet[5]);

    if let Some(item) = item {
        packet[6] = item.numel() as i64;
        observe(&item, packet)?;
    }

    Ok(())
}

fn collect(
    view: &Tensor,
    axis: Option<usize>,
    packet: &mut Vec<i64>,
) -> Result<(), ValidationError> {
    let items: Vec<_> = match axis {
        Some(axis) => view
            .iter_axis(axis as isize)
            .map_err(operation_error)?
            .collect(),
        None => view.iter().collect(),
    };

    packet[5] = items.len() as i64;
    packet[6] = view.numel() as i64;
    packet.push(items.len() as i64);

    for item in &items {
        observe(item, packet)?;
    }

    Ok(())
}

fn bulk(view: &Tensor, axis: Option<usize>, packet: &mut Vec<i64>) -> Result<(), ValidationError> {
    let output = match axis {
        Some(axis) => {
            let items = view.iter_axis(axis as isize).map_err(operation_error)?;
            packet[5] = items.len() as i64;
            items
                .map(|item| item.square())
                .collect_tensor(axis as isize)
        }
        None => {
            packet[5] = view.numel() as i64;
            view.iter().map(|item| item.square()).collect_tensor(0)
        }
    }
    .map_err(operation_error)?;

    packet[6] = output.numel() as i64;
    packet.push(1);
    observe(&output, packet)
}

fn sparse(
    tensors: (&Tensor, &Tensor, &Tensor),
    axis: Option<usize>,
    packet: &mut Vec<i64>,
) -> Result<(), ValidationError> {
    let (base, view, seed) = tensors;
    if seed.shape() != view.shape() || seed.dtype().identity() != view.dtype().identity() {
        return Err(ValidationError::setup(
            "iteration-v1 sparse seed shape or dtype differs",
        ));
    }

    let count = axis.map_or(view.numel(), |axis| view.shape()[axis]);

    if count == 0 {
        packet.push(0);
        return Ok(());
    }

    let selected = match axis {
        Some(axis) => endpoints(
            view.iter_axis(axis as isize).map_err(operation_error)?,
            seed.iter_axis(axis as isize).map_err(operation_error)?,
        ),
        None => endpoints(view.iter(), seed.iter()),
    };

    for (item, cotangent) in &selected {
        item.retain_grad().map_err(operation_error)?;
        item.backward_with(
            BackwardOptions::new()
                .with_seed(cotangent.clone())
                .with_retain(true),
        )
        .map_err(operation_error)?;
    }

    observe_sparse(base, &selected, packet)
}

fn endpoints<I: DoubleEndedIterator<Item = Tensor>>(
    mut items: I,
    mut seeds: I,
) -> Vec<(Tensor, Tensor)> {
    let mut selected = vec![(items.next().unwrap(), seeds.next().unwrap())];
    if let Some(last) = items.next_back() {
        selected.push((last, seeds.next_back().unwrap()));
    }
    selected
}

fn observe_sparse(
    base: &Tensor,
    items: &[(Tensor, Tensor)],
    packet: &mut Vec<i64>,
) -> Result<(), ValidationError> {
    packet[5] = items.len() as i64;
    packet[6] =
        (base.numel() + 2 * items.iter().map(|(item, _)| item.numel()).sum::<usize>()) as i64;
    packet.push((1 + 2 * items.len()) as i64);

    let gradient = base
        .grad()
        .ok_or_else(|| ValidationError::setup("iteration-v1 missing base gradient"))?;
    observe(&gradient, packet)?;

    for (item, _) in items {
        observe(item, packet)?;
        let gradient = item
            .grad()
            .ok_or_else(|| ValidationError::setup("iteration-v1 missing retained item gradient"))?;
        observe(&gradient, packet)?;
    }

    base.zero_grad().map_err(operation_error)
}

fn observe(tensor: &Tensor, packet: &mut Vec<i64>) -> Result<(), ValidationError> {
    packet.push(tensor.rank() as i64);
    packet.extend(tensor.shape().iter().map(|&extent| extent as i64));
    packet.push(tensor.numel() as i64);

    if tensor.dtype().identity() == F32_DTYPE.identity() {
        packet.extend(
            tensor
                .logical_elements::<f32>()
                .map_err(operation_error)?
                .map(|value| i64::from(value.to_bits())),
        );
    } else {
        packet.extend(
            tensor
                .logical_elements::<f64>()
                .map_err(operation_error)?
                .map(|value| value.to_bits() as i64),
        );
    }

    Ok(())
}

fn checksum(tensor: &Tensor) -> Result<u64, ValidationError> {
    if tensor.dtype().identity() == F32_DTYPE.identity() {
        Ok(tensor
            .logical_elements::<f32>()
            .map_err(operation_error)?
            .fold(0u64, |sum, value| {
                sum.wrapping_add(u64::from(value.to_bits()))
            }))
    } else {
        Ok(tensor
            .logical_elements::<f64>()
            .map_err(operation_error)?
            .fold(0u64, |sum, value| sum.wrapping_add(value.to_bits())))
    }
}
