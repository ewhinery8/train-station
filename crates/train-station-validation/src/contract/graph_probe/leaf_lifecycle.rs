//! Candidate leaf-update observations, including host closures with no native counterpart.

use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use train_station::{BackwardOptions, ErrorKind, Tensor};

use crate::ValidationError;
use crate::contract::graph_probe::handlers::observe_gradient;
use crate::contract::{GraphWords, operation_error};

pub(crate) const OPCODE: u32 = 22;

/// Exact finite measurement grammar; these are validation recipes, not public operations.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Recipe {
    update: u32,
    state: u32,
}

impl Recipe {
    pub(crate) fn decode(words: &GraphWords) -> Result<Self, ValidationError> {
        if words.len() != 3 || words.get(0)? != OPCODE {
            return Err(ValidationError::setup(
                "leaf lifecycle requires exactly opcode, update and state",
            ));
        }

        let recipe = Self {
            update: words.get(1)?,
            state: words.get(2)?,
        };

        if recipe.update > 7 || recipe.state > 3 {
            return Err(ValidationError::setup(
                "unsupported leaf lifecycle update or state",
            ));
        }

        Ok(recipe)
    }
}

pub(crate) fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let recipe = Recipe::decode(words)?;
    let [input, first_seed, second_seed] = inputs else {
        return Err(ValidationError::setup(
            "leaf lifecycle requires input and two signed seeds",
        ));
    };
    if input.shape() != first_seed.shape() || input.shape() != second_seed.shape() {
        return Err(ValidationError::setup("leaf lifecycle seed shapes differ"));
    }
    let _record = train_station::enable_grad();

    // A new leaf owns unique storage, so try_write exercises its successful boundary.
    // Input import stays outside warm clocks; this fresh owner and all backward work stay inside.
    let mut leaf = Tensor::from_iter(
        input.to_vec::<f32>().map_err(operation_error)?,
        input.shape(),
    )
    .and_then(|tensor| tensor.requires_grad(true))
    .map_err(operation_error)?;

    prepare(&leaf, first_seed, recipe.state)?;
    let mut observations = vec![0.0; 3];
    observe_gradient(&leaf, &mut observations)?;

    let snapshot = (recipe.update == 0).then(|| leaf.detach());
    let flags = update(&mut leaf, recipe.update)?;
    observations[..3].copy_from_slice(&flags);
    observe_gradient(&leaf, &mut observations)?;

    backward(&leaf, second_seed)?;
    observe_gradient(&leaf, &mut observations)?;
    leaf.zero_grad().map_err(operation_error)?;
    observe_gradient(&leaf, &mut observations)?;

    observations.extend(leaf.to_vec::<f32>().map_err(operation_error)?);
    observations.extend(
        snapshot
            .as_ref()
            .unwrap_or(input)
            .to_vec::<f32>()
            .map_err(operation_error)?,
    );

    let length = observations.len();
    Tensor::from_iter(observations, &[length]).map_err(operation_error)
}

fn prepare(leaf: &Tensor, seed: &Tensor, state: u32) -> Result<(), ValidationError> {
    match state {
        0 => backward(leaf, seed),
        1 => Ok(()),
        2 => {
            let zeros = Tensor::from_iter(vec![0.0f32; leaf.numel()], leaf.shape())
                .map_err(operation_error)?;
            leaf.mul(&zeros)
                .map_err(operation_error)?
                .backward_with(
                    BackwardOptions::new()
                        .with_seed(seed.square().map_err(operation_error)?)
                        .with_retain(false),
                )
                .map_err(operation_error)
        }
        3 => {
            backward(leaf, seed)?;
            leaf.zero_grad().map_err(operation_error)
        }
        _ => unreachable!("validated lifecycle state"),
    }
}

fn backward(leaf: &Tensor, seed: &Tensor) -> Result<(), ValidationError> {
    leaf.square()
        .map_err(operation_error)?
        .backward_with(
            BackwardOptions::new()
                .with_seed(seed.clone())
                .with_retain(false),
        )
        .map_err(operation_error)
}

fn update(leaf: &mut Tensor, mode: u32) -> Result<[f32; 3], ValidationError> {
    if mode == 0 {
        let _guard = train_station::no_grad();
        let ones =
            Tensor::from_iter(vec![1.0f32; leaf.numel()], leaf.shape()).map_err(operation_error)?;
        leaf.add_(&ones).map_err(operation_error)?;
        return Ok([0.0; 3]);
    }

    let mut called = false;
    if matches!(mode, 5 | 6) {
        let body = |_: &mut [f32]| {
            called = true;
        };

        let refused = if mode == 5 {
            leaf.host_write(body)
        } else {
            leaf.try_write(body)
        };

        if called || refused.as_ref().err().map(|error| error.kind()) != Some(ErrorKind::Gradient) {
            return Err(ValidationError::setup(
                "host-write recording preflight did not reject before the closure",
            ));
        }
        return Ok([0.0, 0.0, 1.0]);
    }

    let _guard = train_station::no_grad();
    if mode == 7 {
        let alias = leaf.clone();
        let result = leaf.try_write::<f32, _>(|_| {
            called = true;
        });
        std::hint::black_box(alias);

        if called || result.as_ref().err().map(|error| error.kind()) != Some(ErrorKind::Allocation)
        {
            return Err(ValidationError::setup(
                "shared try_write preflight did not reject before the closure",
            ));
        }
        return Ok([0.0, 0.0, 1.0]);
    }

    let outcome = catch_unwind(AssertUnwindSafe(|| {
        let body = |values: &mut [f32]| {
            called = true;
            for value in values {
                *value += 1.0;
            }
            if matches!(mode, 3 | 4) {
                // Avoid the panic hook in timed loops; this is still real Rust unwinding
                // through BlueFlag, with a type-checked payload and the normal cleanup.
                resume_unwind(Box::new(OPCODE));
            }
        };
        if matches!(mode, 1 | 3) {
            leaf.host_write(body)
        } else {
            leaf.try_write(body)
        }
    }));

    match outcome {
        Ok(result) => {
            result.map_err(operation_error)?;
            Ok([f32::from(called), 0.0, 0.0])
        }
        Err(payload) => {
            if payload.downcast_ref::<u32>() != Some(&OPCODE) {
                resume_unwind(payload);
            }
            Ok([f32::from(called), 1.0, 0.0])
        }
    }
}
