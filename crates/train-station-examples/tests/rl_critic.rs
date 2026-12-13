//! The Bellman target at terminations, time limits and ordinary steps, the Double DQN value
//! (the online scores choose the action, the target scores value it), the DQN loss gradient,
//! which reaches only the output of the action each row took, and the TD3 pieces: the twin
//! critics, the Polyak update, target-policy smoothing and the gradient blocking of the actor
//! update.
use train_station::{BOOL_DTYPE, GradientOptions, Tensor};
use train_station_examples::data::Stream;
use train_station_examples::layers::{Activation, feedforward::Feedforward};
use train_station_examples::losses::huber_loss;
use train_station_examples::rl::critic::{
    OUTPUT_SCALE, TwinCritic, actor_network, adam, bellman_target, double_dqn_value,
    smoothed_action,
};
use train_station_examples::store::{Builder, Initializer, Parameters};

fn column(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[values.len(), 1])
        .unwrap()
}

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

#[test]
fn termination_removes_the_bootstrap_and_a_time_limit_keeps_it() {
    let rewards = column(&[1.0, 0.5, 0.0, 0.0]);
    let next_value = column(&[10.0, 10.0, 10.0, -2.0]);
    // Row 0 delivered. Row 1 delivered and also timed out, which counts as terminated.
    // Rows 2 and 3 are a time limit and an ordinary step; neither is flagged terminated.
    let terminated = column(&[1.0, 1.0, 0.0, 0.0]).cast(&BOOL_DTYPE).unwrap();

    let target = bellman_target((&rewards, &terminated), &next_value, 0.9).unwrap();

    assert_eq!(target.shape(), [4, 1]);
    let expected = [1.0, 0.5, 0.9 * 10.0, 0.9 * -2.0];
    for (value, want) in host(&target).iter().zip(expected) {
        assert!((value - want).abs() < 1e-6, "{value} != {want}");
    }
    assert!(!target.tracks_grad());
}

#[test]
fn the_target_does_not_carry_gradient_into_the_next_value() {
    let next_value = column(&[1.0, 2.0]).requires_grad(true).unwrap();
    let terminated = column(&[0.0, 0.0]).cast(&BOOL_DTYPE).unwrap();

    let target = bellman_target((&column(&[0.0, 0.0]), &terminated), &next_value, 0.99).unwrap();
    assert!(!target.tracks_grad());
}

#[test]
fn the_dqn_loss_gradient_reaches_only_the_taken_action() {
    let scores = Tensor::from_slice(&[0.2f32, 0.4, -0.1, 0.9, 0.5, 0.3])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let actions = Tensor::from_slice(&[2i64, 0])
        .unwrap()
        .reshape(&[2, 1])
        .unwrap();
    let target = column(&[1.0, 0.0]);

    let loss = huber_loss(&scores.gather(1, &actions).unwrap(), &target, 1.0).unwrap();
    loss.backward().unwrap();
    let gradient = host(&scores.grad().expect("the scores receive a gradient"));

    // Row 0 took action 2 with error -0.1 - 1 = -1.1 (clipped to -1), row 1 took action 0
    // with error 0.9; each is divided by the two rows in the mean.
    assert_eq!(gradient, [0.0, 0.0, -0.5, 0.45, 0.0, 0.0]);
}

const OBSERVATIONS: usize = 4;
const ACTIONS: usize = 2;

fn twin_critic() -> TwinCritic {
    TwinCritic::new(OBSERVATIONS + ACTIONS, 8, [1, 2]).unwrap()
}

/// Every value of every online critic replaced by a seeded normal draw.
fn scramble(critic: &mut TwinCritic, seed: u64) {
    for (index, store) in critic.online.iter_mut().enumerate() {
        let mut stream = Stream::new(seed + index as u64);
        let values = store
            .parameters()
            .iter()
            .map(|parameter| stream.normal(parameter.shape(), 1.0).unwrap())
            .collect();
        store.assign(values).unwrap();
    }
}

fn values_of(stores: &[Parameters; 2]) -> Vec<Vec<f32>> {
    stores
        .iter()
        .flat_map(|store| store.parameters().iter().map(host))
        .collect()
}

fn batch(rows: usize, seed: u64) -> (Tensor, Tensor) {
    let mut stream = Stream::new(seed);
    (
        stream.normal(&[rows, OBSERVATIONS], 1.0).unwrap(),
        stream.uniform(&[rows, ACTIONS]).unwrap(),
    )
}

#[test]
fn the_polyak_update_weights_the_online_values_by_tau() {
    for tau in [0.0f32, 0.5, 1.0] {
        let mut critic = twin_critic();
        scramble(&mut critic, 10);
        let (online, before) = (values_of(&critic.online), values_of(&critic.target));
        assert_ne!(
            online, before,
            "the online values must differ from the target"
        );

        critic.soft_update(tau).unwrap();

        let after = values_of(&critic.target);
        for ((got, own), new) in after.iter().zip(&before).zip(&online) {
            for ((value, old), fresh) in got.iter().zip(own).zip(new) {
                let want = (1.0 - tau) * old + tau * fresh;
                assert!((value - want).abs() < 1e-6, "tau {tau}: {value} != {want}");
            }
        }
        if tau == 0.0 {
            assert_eq!(after, before);
        } else if tau == 1.0 {
            assert_eq!(after, online);
        }
    }
}

#[test]
fn the_target_does_not_alias_the_online_values() {
    let mut critic = twin_critic();
    scramble(&mut critic, 20);
    critic.soft_update(1.0).unwrap();
    let settled = values_of(&critic.target);
    let handles: Vec<Tensor> = critic.target[0].parameters().to_vec();

    scramble(&mut critic, 30);

    assert_eq!(values_of(&critic.target), settled);
    assert_ne!(values_of(&critic.online), settled);
    for (handle, value) in handles.iter().zip(&settled[..handles.len()]) {
        assert_eq!(
            &host(handle),
            value,
            "earlier target handles are not rewritten"
        );
    }
    for store in &critic.target {
        assert!(
            store
                .parameters()
                .iter()
                .all(|parameter| !parameter.tracks_grad())
        );
    }
}

#[test]
fn the_target_value_is_the_smaller_of_the_two_target_critics() {
    let mut critic = twin_critic();
    scramble(&mut critic, 40);
    critic.soft_update(1.0).unwrap();
    let (observations, actions) = batch(64, 41);
    let pair = (&observations, &actions);

    let first = host(&critic.value(&critic.target[0], pair).unwrap());
    let second = host(&critic.value(&critic.target[1], pair).unwrap());
    let minimum = critic.target_minimum(pair).unwrap();

    assert_eq!(minimum.shape(), [64, 1]);
    assert!(!minimum.tracks_grad());
    assert!(first.iter().zip(&second).any(|(one, two)| one < two));
    assert!(first.iter().zip(&second).any(|(one, two)| two < one));
    for ((value, one), two) in host(&minimum).iter().zip(&first).zip(&second) {
        assert_eq!(*value, one.min(*two));
    }
}

#[test]
fn the_critic_loss_is_the_sum_of_both_squared_errors() {
    let critic = twin_critic();
    let (observations, actions) = batch(16, 50);
    let target = Stream::new(51).normal(&[16, 1], 1.0).unwrap();
    let pair = (&observations, &actions);

    let loss = critic.loss(pair, &target).unwrap();
    let mean_square = |value: &Tensor| -> f32 {
        let wanted = host(&target);
        let errors: f32 = host(value)
            .iter()
            .zip(&wanted)
            .map(|(got, want)| (got - want).powi(2))
            .sum();
        errors / 16.0
    };
    let [first, second] = critic.values(pair).unwrap();
    let want = mean_square(&first) + mean_square(&second);

    assert!((loss.item::<f32>().unwrap() - want).abs() < 1e-5);
    loss.backward().unwrap();
    for store in &critic.online {
        assert!(store.gradients().iter().all(Option::is_some));
    }
}

#[test]
fn smoothing_noise_is_clipped_and_the_action_stays_in_bounds() {
    let action = column(&[0.9, -0.9, 0.2, 0.0]);
    let noise = column(&[10.0, -10.0, 0.5, 0.0]);

    // std 0.2 makes the noise [2, -2, 0.1, 0]; the clip at 0.5 bounds it to [0.5, -0.5, 0.1, 0],
    // and the action bound at 1 catches the first two rows.
    let smoothed = smoothed_action(&action, &noise, (0.2, 0.5)).unwrap();
    let want = [1.0, -1.0, 0.3, 0.0];
    for (value, expected) in host(&smoothed).iter().zip(want) {
        assert!((value - expected).abs() < 1e-6, "{value} != {expected}");
    }

    let centered = smoothed_action(&column(&[0.0, 0.0]), &column(&[10.0, -10.0]), (0.2, 0.5));
    assert_eq!(host(&centered.unwrap()), [0.5, -0.5]);
}

#[test]
fn an_actor_loss_through_frozen_critics_reaches_the_actor_and_no_critic() {
    let critic = twin_critic();
    let mut builder = Builder::new(Initializer::random(60));
    let widths = [OBSERVATIONS, 8, ACTIONS];
    let network = actor_network(&mut builder, "pi", (&widths, Activation::Relu)).unwrap();
    let actor = builder.finish();
    let (observations, _) = batch(16, 61);

    let actions = network
        .forward(&actor, &observations)
        .unwrap()
        .tanh()
        .unwrap();
    let frozen = critic.frozen_online();
    let value = critic.value(&frozen[0], (&observations, &actions)).unwrap();
    let loss = value.mean().unwrap().neg().unwrap();

    let actor_inputs: Vec<&Tensor> = actor.parameters().iter().collect();
    let critic_inputs: Vec<&Tensor> = critic.online[0].parameters().iter().collect();
    let for_actor = Tensor::gradients(&[&loss], &actor_inputs, GradientOptions::default()).unwrap();
    let for_critic =
        Tensor::gradients(&[&loss], &critic_inputs, GradientOptions::default()).unwrap();

    assert!(
        for_actor.iter().all(Option::is_some),
        "every actor parameter gets a gradient"
    );
    assert!(
        for_actor
            .iter()
            .flatten()
            .any(|gradient| host(gradient).iter().any(|entry| *entry != 0.0))
    );
    assert!(
        for_critic.iter().all(Option::is_none),
        "no critic parameter does"
    );

    // Control: the same loss read through the live critic does reach its parameters.
    let live = critic
        .value(&critic.online[0], (&observations, &actions))
        .unwrap();
    live.mean().unwrap().backward().unwrap();
    assert!(critic.online[0].gradients().iter().all(Option::is_some));
}

#[test]
fn a_policy_network_starts_with_a_small_output_layer() {
    let widths = [OBSERVATIONS, 8, ACTIONS];
    let (observations, _) = batch(16, 70);
    let mut small = Builder::new(Initializer::random(71));
    let policy = actor_network(&mut small, "pi", (&widths, Activation::Relu)).unwrap();
    let mut plain = Builder::new(Initializer::random(71));
    let ordinary = Feedforward::new(&mut plain, "pi", (&widths, Activation::Relu)).unwrap();

    let got = host(&policy.forward(&small.finish(), &observations).unwrap());
    let want = host(&ordinary.forward(&plain.finish(), &observations).unwrap());

    // Same draws, a zero bias and an output layer scaled by OUTPUT_SCALE.
    for (value, reference) in got.iter().zip(&want) {
        assert!((value - OUTPUT_SCALE * reference).abs() < 1e-5);
    }
}

#[test]
fn a_critic_step_moves_only_the_online_values_and_clears_the_gradients() {
    let mut critic = twin_critic();
    let mut optimizers = critic.optimizers(adam(1e-2)).unwrap();
    let (observations, actions) = batch(16, 80);
    let target = Stream::new(81).normal(&[16, 1], 1.0).unwrap();
    let (online, frozen) = (values_of(&critic.online), values_of(&critic.target));

    critic
        .loss((&observations, &actions), &target)
        .unwrap()
        .backward()
        .unwrap();
    critic.step(&mut optimizers).unwrap();

    assert_ne!(values_of(&critic.online), online);
    assert_eq!(values_of(&critic.target), frozen);
    for store in &critic.online {
        assert!(store.gradients().iter().all(Option::is_none));
        assert!(store.parameters().iter().all(Tensor::tracks_grad));
    }
}

#[test]
fn double_dqn_selects_with_the_online_scores_and_values_with_the_target() {
    let online = Tensor::from_slice(&[1.0f32, 5.0, 2.0, 3.0, 0.0, 4.0])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    let target = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 7.0, 8.0, 9.0])
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();

    // The online network prefers action 1 in row 0 and action 2 in row 1. Vanilla DQN would
    // take the target's own maximum, 30 in row 0.
    let value = double_dqn_value(&online, &target).unwrap();

    assert_eq!(value.shape(), [2, 1]);
    assert_eq!(host(&value), [20.0, 9.0]);
}

#[test]
fn double_dqn_values_a_disagreement_at_the_online_choice_and_no_gradient_flows() {
    let online = Tensor::from_slice(&[0.0f32, 1.0])
        .unwrap()
        .reshape(&[1, 2])
        .unwrap();
    let target = Tensor::from_slice(&[9.0f32, -1.0])
        .unwrap()
        .reshape(&[1, 2])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let value = double_dqn_value(&online, &target).unwrap();

    // The target's best action is 0, but the online network chose 1, whose value is -1.
    assert_eq!(host(&value), [-1.0]);
    assert!(!value.tracks_grad());
}
