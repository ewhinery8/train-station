//! Literal dyadic inputs and independent state expectations for candidate lifecycle probes.

use train_station_validation::worker::{CaseRequest, TimingScope, TimingTicket};
use train_station_validation::{
    Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
};

pub fn values(length: usize, input: usize) -> Vec<f32> {
    (0..length)
        .map(|index| match input {
            0 => [1.0, -2.0, 0.5, -0.25][index % 4],
            1 => [0.5, -1.5, -0.25, 2.0][index % 4],
            _ => [-2.0, 0.25, 1.5, -0.5][index % 4],
        })
        .collect()
}

pub fn request(length: usize, mode: u32, state: u32) -> CaseRequest {
    let mut bases = Vec::new();
    let mut tensors = Vec::new();
    for input in 0..3 {
        let id = format!("lifecycle-{input}");
        bases.push(StorageBase::new(
            id.clone(),
            vec![length],
            bytes(&values(length, input)),
        ));
        tensors.push(FixtureTensor::new(
            id.clone(),
            TensorLayout {
                shape: vec![length],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: id,
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        ));
    }
    CaseRequest::new(
        format!("lifecycle-n{length}-mode{mode}-state{state}"),
        ("graph_probe", "1.0.0"),
        (
            [22, mode, state]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect(),
            Fixture::new(bases, tensors).encode().unwrap(),
        ),
    )
}

pub fn timed(request: &CaseRequest, scope: TimingScope, workers: u32) -> CaseRequest {
    let fixture = Fixture::decode(request.fixture()).unwrap();
    request.clone().with_timing(
        TimingTicket::new(scope, 2, workers)
            .with_tracking(0)
            .with_warmup(if scope == TimingScope::ForwardWarm {
                2
            } else {
                0
            })
            .with_shape(
                (1, [fixture.bases()[0].shape()[0] as u32, 1, 1]),
                (0, [1, 1, 1]),
            ),
    )
}

pub fn expected(length: usize, mode: u32, state: u32) -> Vec<u8> {
    let input = values(length, 0);
    let first = values(length, 1);
    let second = values(length, 2);
    let refused = mode >= 5;
    let before = match state {
        0 => Some(
            input
                .iter()
                .zip(first)
                .map(|(value, seed)| 2.0 * value * seed)
                .collect::<Vec<_>>(),
        ),
        2 => Some(vec![0.0; length]),
        _ => None,
    };
    let mut expected = vec![
        f32::from((1..=4).contains(&mode)),
        f32::from(matches!(mode, 3 | 4)),
        f32::from(refused),
    ];
    let mut observe = |gradient: Option<&[f32]>| {
        expected.push(f32::from(gradient.is_some()));
        expected.extend(gradient.map_or_else(|| vec![0.0; length], <[f32]>::to_vec));
    };
    observe(before.as_deref());
    observe(before.as_deref());
    let after: Vec<_> = input
        .iter()
        .zip(second)
        .enumerate()
        .map(|(index, (value, seed))| {
            let contribution = 2.0 * (value + if refused { 0.0 } else { 1.0 }) * seed;
            before
                .as_ref()
                .map_or(contribution, |old| old[index] + contribution)
        })
        .collect();
    observe(Some(&after));
    observe(None);
    expected.extend(
        input
            .iter()
            .map(|value| value + if refused { 0.0 } else { 1.0 }),
    );
    expected.extend(input);
    bytes(&expected)
}

pub fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
