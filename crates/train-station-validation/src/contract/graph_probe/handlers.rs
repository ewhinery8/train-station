//! Arm functions for the graph probe opcodes and their shared helpers.

use train_station::Tensor;

use crate::ValidationError;
use crate::contract::graph_probe::GraphWords;
use crate::contract::operation_error;

pub(super) fn no_grad_probe(inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let [left, right] = inputs else {
        return Err(ValidationError::setup("no_grad probe requires two inputs"));
    };
    let _guard = train_station::no_grad();
    left.add(right).map_err(operation_error)
}

pub(super) fn detach_probe(inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("detach probe requires one input"));
    };
    input.add(&input.detach()).map_err(operation_error)
}

pub(super) fn retain_grad_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("retain probe requires one input"));
    };

    let leaf = input
        .detach()
        .clone()
        .requires_grad(true)
        .map_err(operation_error)?;
    let value = leaf.square().map_err(operation_error)?;

    if words.get(1)? != 0 {
        value.retain_grad().map_err(operation_error)?;
    }

    let numel = value.shape().iter().product::<usize>().max(1);
    let seed = Tensor::from_iter(vec![1.0f32; numel], value.shape()).map_err(operation_error)?;

    value
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(seed)
                .with_retain(false),
        )
        .map_err(operation_error)?;

    let flag = f32::from(value.grad().is_some());
    Tensor::from_iter([flag], &[]).map_err(operation_error)
}

pub(super) fn unused_input_probe(inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let [input, _] = inputs else {
        return Err(ValidationError::setup("unused probe requires two inputs"));
    };
    let zeros =
        Tensor::from_iter(vec![0.0f32; input.numel()], input.shape()).map_err(operation_error)?;
    input.mul(&zeros).map_err(operation_error)
}

pub(super) fn rebind_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("rebind probe requires one input"));
    };
    let alias = words.get(1)? != 0;
    let snapshot = copy_values(input)?;
    let mut live = input.clone();
    let ones =
        Tensor::from_iter(vec![1.0f32; input.numel()], input.shape()).map_err(operation_error)?;
    live.add_(&ones).map_err(operation_error)?;

    Ok(if alias { live } else { snapshot })
}

pub(super) fn fusion_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [left, right] = inputs else {
        return Err(ValidationError::setup("fusion probe requires two inputs"));
    };

    if words.get(1)? == 0 {
        return left
            .add(right)
            .and_then(|sum| sum.mul(left))
            .map_err(operation_error);
    }

    let runtime = train_station::default_runtime().map_err(operation_error)?;
    let fusion = crate::developer::fusion::definition(&runtime, left.rank(), false)
        .map_err(operation_error)?;

    Ok(fusion
        .apply(&runtime, &[left, right, left])
        .map_err(operation_error)?
        .remove(0))
}

pub(super) fn division_fusion_probe(inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let [left, right] = inputs else {
        return Err(ValidationError::setup(
            "division fusion probe requires two inputs",
        ));
    };
    left.add(right)
        .and_then(|sum| sum.div(left))
        .map_err(operation_error)
}

pub(super) fn optimizer_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let optimizer = crate::developer::optimizer::Optimizer {
        kind: if words.get(1)? == 1 {
            crate::developer::optimizer::OptimizerKind::Adam
        } else {
            crate::developer::optimizer::OptimizerKind::Momentum
        },
        parameters: 32,
    };

    let runtime = train_station::default_runtime().map_err(operation_error)?;
    let fusion =
        crate::developer::optimizer::definition(&runtime, optimizer).map_err(operation_error)?;
    let refs: Vec<_> = inputs.iter().collect();

    let outputs = if words.get(2)? == 1 {
        fusion.apply(&runtime, &refs)
    } else {
        fusion.apply_unfused(&runtime, &refs)
    }
    .map_err(operation_error)?;

    crate::developer::optimizer::concatenate_outputs(outputs).map_err(operation_error)
}

pub(super) fn physical_fusion_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let runtime = train_station::default_runtime().map_err(operation_error)?;
    let definition =
        crate::developer::fusion::physical_definition(&runtime, inputs, words.get(1)? != 0)
            .map_err(operation_error)?;

    let refs: Vec<_> = inputs.iter().collect();
    let mut outputs = if words.get(2)? != 0 {
        definition.apply(&runtime, &refs)
    } else {
        definition.apply_unfused(&runtime, &refs)
    }
    .map_err(operation_error)?;

    Ok(outputs.remove(0))
}

pub(super) fn compiled_fusion_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let mode = words.get(1)?;
    let path = words.get(2)?;

    if mode == 3 && crate::developer::cuda::chain_path(path) {
        let [left, right, third] = inputs else {
            return Err(ValidationError::setup(
                "CUDA chain requires three distinct inputs",
            ));
        };
        let runtime = train_station::default_runtime().map_err(operation_error)?;
        return crate::developer::cuda::chain_compile(&runtime, path, left.rank())
            .and_then(|executable| executable.apply(&[left, right, third]))
            .map(|mut outputs| outputs.remove(0))
            .map_err(operation_error);
    }

    let [left, right] = inputs else {
        return Err(ValidationError::setup("compiled probe requires two inputs"));
    };
    let z =
        crate::developer::fusion::compiled_operand(mode, left, right).map_err(operation_error)?;
    let path = words.get(2)?;

    if path == 0 {
        return left
            .add(right)
            .and_then(|sum| sum.mul(&z))
            .map_err(operation_error);
    }

    let runtime = train_station::default_runtime().map_err(operation_error)?;

    let mut outputs = if path == 1 {
        let fusion = crate::developer::fusion::compiled_definition(&runtime, mode)
            .map_err(operation_error)?;
        fusion.apply(&runtime, &[left, right, &z])
    } else {
        crate::developer::fusion::compile_path(&runtime, (mode, path))
            .and_then(|compiled| compiled.apply(&[left, right, &z]))
    }
    .map_err(operation_error)?;

    Ok(outputs.remove(0))
}

pub(super) fn structured_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let runtime = train_station::default_runtime().map_err(operation_error)?;
    crate::developer::structured::apply(
        &runtime,
        inputs,
        [words.get(1)?, words.get(2)?, words.get(3)?, words.get(4)?],
    )
    .map_err(operation_error)
}

pub(super) fn transfer_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("transfer probe requires one input"));
    };

    // This probe clocks export plus receive plus final-output drop in the
    // existing worker. It is a same-owner metadata bound, not thread launch.
    match words.get(1)? {
        0 => copy_values(input),
        1 => input
            .transfer()
            .and_then(|packet| packet.receive())
            .map_err(operation_error),
        _ => Err(ValidationError::setup("unknown transfer probe mode")),
    }
}

pub(super) fn storage_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input, ..] = inputs else {
        return Err(ValidationError::setup("storage probe requires an input"));
    };
    crate::developer::storage::apply(input, words.get(1)?)
}

pub(super) fn json_probe(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let [input, ..] = inputs else {
        return Err(ValidationError::setup("json probe requires an input"));
    };
    crate::developer::json::apply(input, words.get(1)?)
}

pub(super) fn binary_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input, ..] = inputs else {
        return Err(ValidationError::setup("binary probe requires an input"));
    };
    crate::developer::binary::apply(input, words.get(1)?)
}

pub(super) fn device_chain_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("device chain needs one input"));
    };
    let mode = words.get(1)?;

    if mode > 1 {
        return Err(ValidationError::setup("unknown device chain mode"));
    }

    crate::developer::device::apply(input, mode == 1).map_err(operation_error)
}

pub(super) fn device_identity_probe(
    inputs: &[Tensor],
    words: &GraphWords,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup(
            "device identity probe requires one input",
        ));
    };
    match words.get(1)? {
        0 => input.to_device(input.device()).map_err(operation_error),
        1 => Ok(input.clone()),
        _ => Err(ValidationError::setup("unknown device identity mode")),
    }
}

fn copy_values(tensor: &Tensor) -> Result<Tensor, ValidationError> {
    let values = tensor.to_vec::<f32>().map_err(operation_error)?;
    Tensor::from_iter(values, tensor.shape()).map_err(operation_error)
}

/// Completed mathematical backward; envelope and primitive arms have identical outputs.
pub(super) fn gradient_boundary(
    inputs: &[Tensor],
    envelope: u32,
) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup(
            "gradient boundary probe requires one input",
        ));
    };

    let _record = train_station::enable_grad();
    let source = input
        .detach()
        .requires_grad(true)
        .map_err(operation_error)?;
    let squared = source.square().map_err(operation_error)?;

    match envelope {
        0 => squared
            .add(&source)
            .and_then(|value| value.sum())
            .and_then(|loss| loss.backward())
            .map_err(operation_error)?,
        1 => {
            let (work, receipt) =
                Tensor::gradient_work(&[&squared, &source]).map_err(operation_error)?;
            let batch = work
                .run(|inputs| inputs[0].add(&inputs[1])?.sum())
                .map_err(operation_error)?;
            receipt.backward(batch).map_err(operation_error)?;
        }
        _ => return Err(ValidationError::setup("unknown gradient boundary mode")),
    }

    source
        .grad()
        .ok_or_else(|| ValidationError::setup("gradient boundary probe did not publish"))
}

/// Matched end-to-end derivative construction, evaluation and final-output ownership.
pub(super) fn higher_boundary(
    inputs: &[Tensor],
    mode: u32,
    order: u32,
) -> Result<Tensor, train_station::TensorError> {
    let _record = train_station::enable_grad();
    let x = inputs[0].detach().requires_grad(true)?;
    let w = inputs
        .get(1)
        .unwrap_or(&inputs[0])
        .detach()
        .requires_grad(true)?;

    let (loss, root) = match mode {
        0 => (x.mul(&w)?.square()?.sum()?, &w),
        1 => (x.exp()?.sum()?, &x),
        2 => (x.expand(w.shape())?.square()?.sum()?, &x),
        3 => (
            x.unfold(train_station::Unfold::new(0, 3, 1))?
                .square()?
                .sum()?,
            &x,
        ),
        4 => (x.matmul(&w)?.square()?.sum()?, &x),
        5 => (x.div(&w)?.sum()?, &w),
        _ => {
            return Err(train_station::TensorError::new(
                train_station::ErrorKind::Gradient,
                "unknown higher-order probe",
            ));
        }
    };

    if order == 0 {
        loss.backward()?;
        return root.grad().ok_or_else(|| {
            train_station::TensorError::new(train_station::ErrorKind::Gradient, "missing gradient")
        });
    }

    let first = Tensor::gradients(
        &[&loss],
        &[root],
        train_station::GradientOptions::new().with_create_graph(order == 2),
    )?
    .remove(0)
    .ok_or_else(|| {
        train_station::TensorError::new(
            train_station::ErrorKind::Gradient,
            "missing first derivative",
        )
    })?;

    let result = if order == 2 {
        Tensor::gradients(
            &[&first.sum()?],
            &[root],
            train_station::GradientOptions::default(),
        )?
        .remove(0)
        .ok_or_else(|| {
            train_station::TensorError::new(
                train_station::ErrorKind::Gradient,
                "missing second derivative",
            )
        })?
    } else {
        first
    };

    result.eval()?;
    Ok(result)
}

/// Presence plus logical gradient values at each lifecycle boundary; absence has zero payload.
pub(super) fn leaf_gradient_lifecycle(inputs: &[Tensor]) -> Result<Tensor, ValidationError> {
    let [input, first_seed, second_seed] = inputs else {
        return Err(ValidationError::setup(
            "leaf lifecycle requires input and two seeds",
        ));
    };

    let _record = train_station::enable_grad();
    let mut leaf = input
        .detach()
        .requires_grad(true)
        .map_err(operation_error)?;

    let mut observations = Vec::with_capacity(7 * (leaf.numel() + 1) + leaf.numel());
    observe_gradient(&leaf, &mut observations)?;
    leaf.square()
        .map_err(operation_error)?
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(first_seed.clone())
                .with_retain(false),
        )
        .map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;

    {
        let _guard = train_station::no_grad();
        let ones =
            Tensor::from_iter(vec![1.0f32; leaf.numel()], leaf.shape()).map_err(operation_error)?;
        leaf.add_(&ones).map_err(operation_error)?;
    }
    observe_gradient(&leaf, &mut observations)?;

    leaf.square()
        .map_err(operation_error)?
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(second_seed.clone())
                .with_retain(false),
        )
        .map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;
    leaf.zero_grad().map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;

    let zeros =
        Tensor::from_iter(vec![0.0f32; leaf.numel()], leaf.shape()).map_err(operation_error)?;
    leaf.mul(&zeros)
        .map_err(operation_error)?
        .backward_with(
            train_station::BackwardOptions::new()
                .with_seed(first_seed.square().map_err(operation_error)?)
                .with_retain(false),
        )
        .map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;
    leaf.zero_grad().map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;

    observations.extend(leaf.to_vec::<f32>().map_err(operation_error)?);
    let length = observations.len();
    Tensor::from_iter(observations, &[length]).map_err(operation_error)
}

pub(super) fn observe_gradient(
    leaf: &Tensor,
    observations: &mut Vec<f32>,
) -> Result<(), ValidationError> {
    let gradient = leaf.grad();
    observations.push(f32::from(gradient.is_some()));

    if let Some(gradient) = gradient {
        observations.extend(gradient.to_vec::<f32>().map_err(operation_error)?);
    } else {
        observations.resize(observations.len() + leaf.numel(), 0.0);
    }

    Ok(())
}
