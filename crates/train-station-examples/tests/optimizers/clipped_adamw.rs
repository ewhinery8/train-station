//! Building-block AdamW: one and ten steps against a hand-computed reference, and against
//! the shipped F32 AdamW when clipping does not change the gradient.

use train_station::{BF16_DTYPE, Bf16, ErrorKind, F32_DTYPE, F64_DTYPE, Tensor, TensorError};
use train_station_examples::optimizers::{
    AdamW, AdamWSettings, ClippedAdamW, ClippedAdamWSettings, gradients_of, zero_gradients,
};

const FIRST: [f64; 3] = [1.0, -2.0, 0.5];
const FIRST_TARGET: [f64; 3] = [0.5, -0.25, 3.0];
const SECOND: [f64; 1] = [0.25];
const SECOND_TARGET: [f64; 1] = [-0.5];
const NORM_OFFSET: f64 = 1.0e-6;

#[derive(Clone, Copy)]
enum Storage {
    F32,
    F64,
    Bf16,
}

fn settings(max_norm: f64) -> ClippedAdamWSettings {
    ClippedAdamWSettings {
        learning_rate: 0.125,
        beta1: 0.75,
        beta2: 0.5,
        epsilon: 0.0625,
        weight_decay: 0.25,
        max_norm,
    }
}

fn snap(value: f64, storage: Storage) -> f64 {
    match storage {
        Storage::F32 => f64::from(value as f32),
        Storage::F64 => value,
        Storage::Bf16 => f64::from(Bf16::from_f64(value).to_f32()),
    }
}

fn tolerance(storage: Storage) -> f64 {
    match storage {
        Storage::F64 => 1.0e-9,
        Storage::F32 => 4.0e-5,
        Storage::Bf16 => 5.0e-2,
    }
}

fn parameter(values: &[f64], storage: Storage) -> Tensor {
    let narrow: Vec<f32> = values.iter().map(|&value| value as f32).collect();
    let tensor = match storage {
        Storage::F32 => Tensor::from_slice(&narrow).unwrap(),
        Storage::F64 => Tensor::from_slice(values).unwrap(),
        Storage::Bf16 => Tensor::from_slice(&narrow)
            .unwrap()
            .cast(&BF16_DTYPE)
            .unwrap(),
    };
    tensor.requires_grad(true).unwrap()
}

fn constant(values: &[f64], storage: Storage) -> Tensor {
    let mut tensor = parameter(values, storage);
    tensor = tensor.requires_grad(false).unwrap();
    tensor
}

fn host(tensor: &Tensor) -> Vec<f64> {
    if *tensor.dtype() == F64_DTYPE {
        return tensor.to_vec::<f64>().unwrap();
    }
    if *tensor.dtype() == BF16_DTYPE {
        return tensor
            .to_vec::<Bf16>()
            .unwrap()
            .into_iter()
            .map(|value| f64::from(value.to_f32()))
            .collect();
    }

    assert_eq!(*tensor.dtype(), F32_DTYPE);
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f64::from)
        .collect()
}

fn loss(parameters: &[Tensor], storage: Storage) -> Result<Tensor, TensorError> {
    let first = parameters[0].sub(&constant(&FIRST_TARGET, storage))?;
    let second = parameters[1].sub(&constant(&SECOND_TARGET, storage))?;
    first.square()?.sum()?.add(&second.square()?.sum()?)
}

/// Parameters after each of `steps` updates. Two leaves, squared distance to fixed targets.
fn run_clipped(storage: Storage, steps: usize, max_norm: f64) -> Vec<[Vec<f64>; 2]> {
    let mut parameters = [parameter(&FIRST, storage), parameter(&SECOND, storage)];
    let mut optimizer = ClippedAdamW::new(settings(max_norm), &parameters).unwrap();
    let mut history = Vec::with_capacity(steps);

    for _ in 0..steps {
        loss(&parameters, storage).unwrap().backward().unwrap();
        assert!(parameters[0].tracks_grad() && parameters[0].grad().is_some());
        optimizer.step(&mut parameters).unwrap();
        assert!(parameters[0].grad().is_none() && parameters[1].grad().is_none());
        assert!(parameters[0].tracks_grad());
        history.push([host(&parameters[0]), host(&parameters[1])]);
    }

    assert_eq!(optimizer.steps(), [steps as u64, steps as u64]);
    let moment = optimizer.first_moment()[0].sum().unwrap();
    assert_eq!(moment.backward().unwrap_err().kind(), ErrorKind::Gradient);

    history
}

fn run_shipped(steps: usize) -> Vec<[Vec<f64>; 2]> {
    let shipped = AdamWSettings {
        learning_rate: 0.125,
        beta1: 0.75,
        beta2: 0.5,
        epsilon: 0.0625,
        weight_decay: 0.25,
        amsgrad: false,
    };
    let mut parameters = [
        parameter(&FIRST, Storage::F32),
        parameter(&SECOND, Storage::F32),
    ];
    let mut optimizer = AdamW::new(shipped, &parameters).unwrap();
    let mut history = Vec::with_capacity(steps);

    for _ in 0..steps {
        loss(&parameters, Storage::F32).unwrap().backward().unwrap();
        let gradients = gradients_of(&parameters);
        optimizer.step(&mut parameters, &gradients).unwrap();
        zero_gradients(&parameters).unwrap();
        history.push([host(&parameters[0]), host(&parameters[1])]);
    }

    history
}

fn power(base: f64, count: u64) -> f64 {
    match i32::try_from(count) {
        Ok(count) => base.powi(count),
        Err(_) => base.powf(count as f64),
    }
}

struct Row<'a> {
    weights: &'a mut [f64],
    first: &'a mut [f64],
    second: &'a mut [f64],
    gradient: &'a [f64],
}

fn clip_rows(rows: &mut [Vec<f64>], max_norm: f64, storage: Storage) {
    let mut square_sum = 0.0;

    for row in rows.iter_mut() {
        for value in row.iter_mut() {
            if !value.is_finite() {
                *value = 0.0;
            }
            square_sum += *value * *value;
        }
    }

    let norm = square_sum.sqrt();
    let coef = if norm.is_finite() {
        (max_norm / (norm + NORM_OFFSET)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    for row in rows {
        for value in row {
            *value = snap(*value * coef, storage);
        }
    }
}

#[derive(Clone, Copy)]
struct Update {
    settings: ClippedAdamWSettings,
    count: u64,
    storage: Storage,
}

fn adam_row(row: Row<'_>, update: Update) {
    let Row {
        weights,
        first,
        second,
        gradient,
    } = row;
    let Update {
        settings,
        count,
        storage,
    } = update;

    let correction1 = 1.0 - power(settings.beta1, count);
    let correction2 = 1.0 - power(settings.beta2, count);
    let decay = 1.0 - settings.learning_rate * settings.weight_decay;

    for (((weight, first_moment), second_moment), &component) in weights
        .iter_mut()
        .zip(first.iter_mut())
        .zip(second.iter_mut())
        .zip(gradient.iter())
    {
        if settings.weight_decay != 0.0 {
            *weight *= decay;
        }
        *first_moment = settings.beta1 * *first_moment + (1.0 - settings.beta1) * component;
        *second_moment =
            settings.beta2 * *second_moment + (1.0 - settings.beta2) * component.powi(2);

        let denom = second_moment.sqrt() / correction2.sqrt() + settings.epsilon;
        *weight -= settings.learning_rate / correction1 * *first_moment / denom;

        *weight = snap(*weight, storage);
        *first_moment = snap(*first_moment, storage);
        *second_moment = snap(*second_moment, storage);
    }
}

fn hand(storage: Storage, steps: usize, max_norm: f64) -> Vec<[Vec<f64>; 2]> {
    let settings = settings(max_norm);
    let mut weights = [FIRST.to_vec(), SECOND.to_vec()];
    let mut first = [vec![0.0; FIRST.len()], vec![0.0; SECOND.len()]];
    let mut second = [vec![0.0; FIRST.len()], vec![0.0; SECOND.len()]];
    let targets = [FIRST_TARGET.to_vec(), SECOND_TARGET.to_vec()];
    let mut history = Vec::with_capacity(steps);

    for count in 1..=steps {
        let mut gradients = [Vec::new(), Vec::new()];
        for row in 0..2 {
            gradients[row] = weights[row]
                .iter()
                .zip(&targets[row])
                .map(|(weight, target)| snap(2.0 * (weight - target), storage))
                .collect();
        }

        clip_rows(&mut gradients, max_norm, storage);
        let update = Update {
            settings,
            count: count as u64,
            storage,
        };

        for row in 0..2 {
            adam_row(
                Row {
                    weights: &mut weights[row],
                    first: &mut first[row],
                    second: &mut second[row],
                    gradient: &gradients[row],
                },
                update,
            );
        }

        history.push([weights[0].clone(), weights[1].clone()]);
    }

    history
}

#[derive(Clone, Copy)]
struct Check<'a> {
    tolerance: f64,
    label: &'a str,
}

const fn acceptance_limit(want: f64, tolerance: f64) -> f64 {
    tolerance * (1.0 + want.abs())
}

fn within(actual: &[f64], reference: &[f64], tolerance: f64) -> bool {
    actual.len() == reference.len()
        && actual
            .iter()
            .zip(reference)
            .all(|(&got, &want)| (got - want).abs() <= acceptance_limit(want, tolerance))
}

fn assert_near(actual: &[f64], reference: &[f64], check: Check<'_>) {
    assert_eq!(actual.len(), reference.len(), "{}: length", check.label);
    for (index, (&got, &want)) in actual.iter().zip(reference).enumerate() {
        let gap = (got - want).abs();
        let limit = acceptance_limit(want, check.tolerance);
        assert!(
            gap <= limit,
            "{}[{index}]: got {got}, reference {want}, gap {gap}, limit {limit}",
            check.label
        );
    }
}

fn assert_history(actual: &[[Vec<f64>; 2]], reference: &[[Vec<f64>; 2]], check: Check<'_>) {
    assert_eq!(actual.len(), reference.len(), "{}: steps", check.label);
    for (step, (got, want)) in actual.iter().zip(reference).enumerate() {
        let first = format!("{} step {step} first", check.label);
        assert_near(
            &got[0],
            &want[0],
            Check {
                tolerance: check.tolerance,
                label: &first,
            },
        );
        let second = format!("{} step {step} second", check.label);
        assert_near(
            &got[1],
            &want[1],
            Check {
                tolerance: check.tolerance,
                label: &second,
            },
        );
    }
}

#[test]
fn clipped_adamw_one_and_ten_steps_match_the_reference_and_shipped_adamw() {
    for steps in [1usize, 10] {
        for storage in [Storage::F32, Storage::F64, Storage::Bf16] {
            for max_norm in [1024.0, 1.0] {
                let actual = run_clipped(storage, steps, max_norm);
                let reference = hand(storage, steps, max_norm);
                let tolerance = tolerance(storage);
                let check = Check {
                    tolerance,
                    label: "hand",
                };

                assert_history(&actual, &reference, check);

                let want = reference[steps - 1][0].clone();
                let mut fault = want.clone();
                fault[0] += 1.0 + acceptance_limit(fault[0], tolerance);
                assert!(
                    !within(&fault, &want, tolerance),
                    "the checker rejects a parameter outside its tolerance"
                );

                if matches!(storage, Storage::F32) && max_norm == 1024.0 {
                    assert_history(
                        &actual,
                        &run_shipped(steps),
                        Check {
                            tolerance,
                            label: "shipped",
                        },
                    );
                }
            }
        }
    }
}

#[test]
fn nonfinite_gradient_elements_become_zero_and_an_absent_slot_is_skipped() {
    let mut parameters = [parameter(&[1.0, 2.0], Storage::F32)];
    let mut optimizer = ClippedAdamW::new(settings(1024.0), &parameters).unwrap();

    parameters[0]
        .set_grad(Some(Tensor::from_slice(&[1.0f32, f32::NAN]).unwrap()))
        .unwrap();
    optimizer.step(&mut parameters).unwrap();

    let mut weights = vec![1.0, 2.0];
    let mut first = vec![0.0, 0.0];
    let mut second = vec![0.0, 0.0];
    adam_row(
        Row {
            weights: &mut weights,
            first: &mut first,
            second: &mut second,
            gradient: &[1.0, 0.0],
        },
        Update {
            settings: settings(1024.0),
            count: 1,
            storage: Storage::F32,
        },
    );

    assert_near(
        &host(&parameters[0]),
        &weights,
        Check {
            tolerance: tolerance(Storage::F32),
            label: "nan element",
        },
    );
    assert!(host(&parameters[0]).iter().all(|value| value.is_finite()));

    let mut parameters = [
        parameter(&[1.0], Storage::F32),
        parameter(&[4.0], Storage::F32),
    ];
    let mut optimizer = ClippedAdamW::new(settings(1024.0), &parameters).unwrap();

    parameters[0]
        .set_grad(Some(Tensor::from_slice(&[2.0f32]).unwrap()))
        .unwrap();
    optimizer.step(&mut parameters).unwrap();

    assert_eq!(optimizer.steps(), [1, 0]);
    assert_eq!(host(&parameters[1]), vec![4.0]);
    assert_eq!(
        host(&optimizer.first_moment()[1]),
        vec![0.0],
        "an absent gradient leaves the moment"
    );
}

#[test]
fn untracked_and_non_float_parameters_are_refused_before_any_write() {
    let mut parameters = [Tensor::from_slice(&[1.0f32, -2.0]).unwrap()];
    let mut optimizer = ClippedAdamW::new(settings(1.0), &parameters).unwrap();

    let error = optimizer.step(&mut parameters).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Gradient);
    assert_eq!(host(&parameters[0]), vec![1.0, -2.0]);
    assert_eq!(optimizer.steps(), [0]);

    let integer = Tensor::from_slice(&[1i64]).unwrap();
    match ClippedAdamW::new(settings(1.0), &[integer]) {
        Ok(_) => panic!("an integer parameter must be refused"),
        Err(error) => assert_eq!(error.kind(), ErrorKind::Dtype),
    }

    let mixed = [
        parameter(&[1.0], Storage::F32),
        parameter(&[1.0], Storage::F64),
    ];
    match ClippedAdamW::new(settings(1.0), &mixed) {
        Ok(_) => panic!("mixed parameter dtypes must be refused"),
        Err(error) => assert_eq!(error.kind(), ErrorKind::Dtype),
    }
}
