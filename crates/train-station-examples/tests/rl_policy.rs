//! What PPO learns from and how it draws actions: rollout storage against a replayed
//! environment, generalized advantage against its closed form and against hand-computed
//! boundary cases, advantage normalization, and the categorical and Gaussian heads against
//! host f64 values, plus the PPO plumbing: scaled initialization, the changeable learning rate,
//! explained variance, the drift statistics and the final learning check. Every check is
//! deterministic.
use train_station::{F32_DTYPE, ReduceOptions, Tensor};
use train_station_examples::data::{Stream, bits};
use train_station_examples::layers::Activation;
use train_station_examples::optimizers::AdamW;
use train_station_examples::rl::evaluation::RANDOM_POLICY_SEED;
use train_station_examples::rl::heads::{
    categorical_entropy, categorical_log_prob, gaussian_entropy, gaussian_log_prob,
    sample_categorical,
};
use train_station_examples::rl::network::{adam_settings, mlp, set_learning_rate, step_networks};
use train_station_examples::rl::random_actions;
use train_station_examples::rl::rollout::{
    Rollout, collect_rollout, explained_variance, generalized_advantage, normalize_advantages,
    policy_drift, take_smoothing,
};
use train_station_examples::rl::{Environment, EpisodeLog, Preset, World};
use train_station_examples::store::{Builder, Initializer};

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

/// A deterministic stand-in for a critic: the sum of each observation row.
fn row_sum(observations: &Tensor) -> Tensor {
    observations
        .sum_dims(&ReduceOptions::new([1isize], true))
        .unwrap()
}

fn column(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[values.len(), 1])
        .unwrap()
}

fn flags(values: &[bool]) -> Tensor {
    Tensor::from_bool_slice(values)
        .unwrap()
        .reshape(&[values.len(), 1])
        .unwrap()
}

/// Per-row inputs of a hand-built rollout; every row is `[steps * lanes]`, step-major.
struct Plain {
    steps: usize,
    lanes: usize,
    rewards: Vec<f32>,
    values: Vec<f32>,
    final_values: Vec<f32>,
    terminated: Vec<bool>,
    truncated: Vec<bool>,
}

impl Plain {
    /// A rollout of `steps` steps with constant reward 1, zero values and no boundaries.
    fn constant(steps: usize, lanes: usize) -> Self {
        let rows = steps * lanes;
        Self {
            steps,
            lanes,
            rewards: vec![1.0; rows],
            values: vec![0.0; rows],
            final_values: vec![0.0; rows],
            terminated: vec![false; rows],
            truncated: vec![false; rows],
        }
    }

    fn rollout(&self) -> Rollout {
        let rows = self.steps * self.lanes;
        Rollout {
            steps: self.steps,
            lanes: self.lanes,
            observations: Tensor::zeros(&[rows, 1]).unwrap(),
            actions: Tensor::zeros(&[rows, 1]).unwrap(),
            rewards: column(&self.rewards),
            log_probs: Tensor::zeros(&[rows, 1]).unwrap(),
            values: column(&self.values),
            final_values: column(&self.final_values),
            terminated: flags(&self.terminated),
            truncated: flags(&self.truncated),
        }
    }

    fn advantages(&self, discount: f32, smoothing: f32) -> Vec<f32> {
        let found = generalized_advantage(&self.rollout(), discount, smoothing).unwrap();
        host(&found.advantages)
    }
}

fn assert_close(actual: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (got, want)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(*got) - want).abs() <= tolerance,
            "row {index}: {got} vs {want}"
        );
    }
}

#[test]
fn collected_rollout_is_step_major_and_replays_the_environment() {
    let world = World::generate(Preset::Tiny.config(), 7).unwrap();
    let config = world.config();
    let (lanes, steps) = (32, 60);
    let mut environment = Environment::new(&world, lanes, 3).unwrap();
    let mut replay = Environment::new(&world, lanes, 3).unwrap();
    let (mut stream, mut log) = (
        Stream::new(RANDOM_POLICY_SEED),
        EpisodeLog::new(lanes).unwrap(),
    );

    let mut actions = Vec::new();
    let act = |observation: &Tensor| {
        let action = random_actions(config, &mut stream, observation.shape()[0])?;
        actions.push(action.clone());
        let zeros = Tensor::zeros(&[lanes, 1])?;
        Ok((action, zeros.clone(), zeros.add_scalar(0.5f32)?))
    };
    let value = |finals: &Tensor| Ok(row_sum(finals));
    let rollout = collect_rollout((&mut environment, &mut log), steps, (act, value)).unwrap();

    let rows = steps * lanes;
    let width = config.observation_size();
    assert_eq!((rollout.steps, rollout.lanes), (steps, lanes));
    assert_eq!(rollout.observations.shape(), [rows, width]);
    assert_eq!(rollout.actions.shape(), [rows, 1]);
    assert_eq!(rollout.rewards.shape(), [rows, 1]);
    assert_eq!(rollout.terminated.shape(), [rows, 1]);
    assert_eq!(host(&rollout.values), vec![0.5; rows]);

    // Row t * lanes + e is lane e at step t: an identical environment given the same actions
    // reproduces every stored observation, reward, flag and final-observation value.
    let as_f32 = |flags: &Tensor| bits(&flags.cast(&F32_DTYPE).unwrap()).unwrap();
    let (mut observations, mut rewards, mut finals) = (Vec::new(), Vec::new(), Vec::new());
    let (mut terminated, mut truncated) = (Vec::new(), Vec::new());
    for action in &actions {
        observations.extend(bits(&replay.observation().unwrap()).unwrap());
        let step = replay.step(action).unwrap();
        rewards.extend(bits(&step.reward).unwrap());
        finals.extend(bits(&row_sum(&step.final_observation)).unwrap());
        terminated.extend(as_f32(&step.terminated));
        truncated.extend(as_f32(&step.truncated));
    }
    assert_eq!(bits(&rollout.observations).unwrap(), observations);
    assert_eq!(bits(&rollout.rewards).unwrap(), rewards);
    assert_eq!(bits(&rollout.final_values).unwrap(), finals);
    assert_eq!(as_f32(&rollout.terminated), terminated);
    assert_eq!(as_f32(&rollout.truncated), truncated);

    // The log saw the same steps: its delivery count is the rollout's terminated count.
    let delivered = host(&rollout.terminated.cast(&F32_DTYPE).unwrap())
        .iter()
        .sum::<f32>();
    assert!(delivered > 0.0, "the fixture should include deliveries");
    let summary = log.drain().unwrap();
    assert!((summary.delivery_rate * summary.episodes - delivered).abs() < 1e-3);
}

#[test]
fn advantage_matches_the_closed_form_for_constant_reward() {
    // With reward 1, zero values and no boundary, A_t = (1 - (gamma lambda)^(T - t)) / (1 - gamma lambda).
    let (steps, lanes, discount, smoothing) = (7, 3, 0.97f32, 0.9f32);
    let plain = Plain::constant(steps, lanes);
    let decay = f64::from(discount) * f64::from(smoothing);
    let expected: Vec<f64> = (0..steps)
        .flat_map(|step| {
            let value = (1.0 - decay.powi((steps - step) as i32)) / (1.0 - decay);
            vec![value; lanes]
        })
        .collect();
    assert_close(&plain.advantages(discount, smoothing), &expected, 1e-5);

    // Returns are advantage plus value, and the values are zero here.
    let found = generalized_advantage(&plain.rollout(), discount, smoothing).unwrap();
    assert_eq!(host(&found.returns), host(&found.advantages));
}

#[test]
fn lambda_zero_is_the_td_residual_and_lambda_one_is_the_return_minus_the_value() {
    // One lane, four steps, rewards and values that differ, no boundary; the last step's final value is 0.5.
    let (discount, rewards, values) = (0.9f64, [1.0f64, -0.5, 2.0, 0.25], [0.3f64, 0.8, -0.2, 0.6]);
    let mut plain = Plain::constant(4, 1);
    plain.rewards = rewards.map(|reward| reward as f32).to_vec();
    plain.values = values.map(|value| value as f32).to_vec();
    let next = [values[1], values[2], values[3], 0.5];
    plain.final_values = next.map(|value| value as f32).to_vec();

    let residual: Vec<f64> = (0..4)
        .map(|step| rewards[step] + discount * next[step] - values[step])
        .collect();
    assert_close(&plain.advantages(discount as f32, 0.0), &residual, 1e-5);

    let monte_carlo: Vec<f64> = (0..4)
        .map(|step| {
            let tail = (step..4).map(|later| discount.powi((later - step) as i32) * rewards[later]);
            tail.sum::<f64>() + discount.powi((4 - step) as i32) * 0.5 - values[step]
        })
        .collect();
    assert_close(&plain.advantages(discount as f32, 1.0), &monte_carlo, 1e-5);
}

#[test]
fn a_delivery_cuts_the_recursion_and_bootstraps_nothing() {
    // One lane, three steps. Step 1 delivers; step 2 belongs to the next episode.
    let (discount, smoothing) = (0.9f32, 0.8f32);
    let mut plain = Plain::constant(3, 1);
    plain.values = vec![0.5, 0.5, 0.5];
    plain.final_values = vec![2.0, 7.0, 3.0];
    plain.terminated[1] = true;
    let base = plain.advantages(discount, smoothing);

    // A_1 = r - V = 0.5 (the final value 7.0 is not used); A_0 = delta_0 + gamma lambda A_1.
    let delta_0 = 1.0 + 0.9 * 2.0 - 0.5;
    assert_close(&base[1..2], &[0.5], 1e-6);
    assert_close(&base[..1], &[delta_0 + 0.9 * 0.8 * 0.5], 1e-5);

    // Nothing after the delivery reaches back before it.
    plain.rewards[2] = 100.0;
    plain.final_values[2] = -50.0;
    assert_eq!(&plain.advantages(discount, smoothing)[..2], &base[..2]);
}

#[test]
fn a_time_limit_cuts_the_recursion_but_keeps_the_bootstrap() {
    let (discount, smoothing) = (0.9f32, 0.8f32);
    let mut plain = Plain::constant(3, 1);
    plain.values = vec![0.5, 0.5, 0.5];
    plain.final_values = vec![2.0, 7.0, 3.0];
    plain.truncated[1] = true;
    let base = plain.advantages(discount, smoothing);

    // A_1 = r + gamma V(final_1) - V_1 = 1 + 6.3 - 0.5, and A_0 still sees it.
    let a_1 = 1.0 + 0.9 * 7.0 - 0.5;
    assert_close(&base[1..2], &[a_1], 1e-5);
    assert_close(&base[..1], &[1.0 + 0.9 * 2.0 - 0.5 + 0.9 * 0.8 * a_1], 1e-4);

    plain.rewards[2] = 100.0;
    assert_eq!(&plain.advantages(discount, smoothing)[..2], &base[..2]);

    // Both at once is a delivery: the bootstrap is dropped.
    plain.terminated[1] = true;
    assert_close(&plain.advantages(discount, smoothing)[1..2], &[0.5], 1e-6);
}

#[test]
fn normalized_advantages_have_zero_mean_and_unit_deviation() {
    let values: Vec<f32> = (0..200)
        .map(|index| (index as f32 * 0.37).sin() * 3.0 + 1.5)
        .collect();
    let normalized = host(&normalize_advantages(&column(&values)).unwrap());
    let mean = normalized.iter().sum::<f32>() / 200.0;
    let variance = normalized
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f32>()
        / 200.0;
    assert!(mean.abs() < 1e-5, "mean {mean}");
    assert!(
        (variance.sqrt() - 1.0).abs() < 1e-4,
        "std {}",
        variance.sqrt()
    );

    let constant = normalize_advantages(&column(&[0.7; 16])).unwrap();
    assert!(host(&constant).iter().all(|value| *value == 0.0));
}

fn host_log_softmax(row: &[f32]) -> Vec<f64> {
    let total: f64 = row.iter().map(|value| f64::from(*value).exp()).sum();
    row.iter()
        .map(|value| f64::from(*value) - total.ln())
        .collect()
}

#[test]
fn categorical_log_prob_and_entropy_match_host_values() {
    let logits = [
        [0.5f32, -1.0, 2.0, 0.0],
        [3.0, 3.0, -2.0, 0.1],
        [-0.2, 0.4, 0.0, 1.1],
    ];
    let flat: Vec<f32> = logits.iter().flatten().copied().collect();
    let tensor = Tensor::from_slice(&flat).unwrap().reshape(&[3, 4]).unwrap();
    let chosen = Tensor::from_slice(&[2i64, 1, 3])
        .unwrap()
        .reshape(&[3, 1])
        .unwrap();

    let (mut log_probs, mut entropies) = (Vec::new(), Vec::new());
    for (row, index) in logits.iter().zip([2usize, 1, 3]) {
        let log = host_log_softmax(row);
        log_probs.push(log[index]);
        entropies.push(-log.iter().map(|term| term.exp() * term).sum::<f64>());
    }
    let actual = categorical_log_prob(&tensor, &chosen).unwrap();
    assert_eq!(actual.shape(), [3, 1]);
    assert_close(&host(&actual), &log_probs, 1e-5);
    let entropy = categorical_entropy(&tensor).unwrap();
    assert_eq!(entropy.shape(), [3, 1]);
    assert_close(&host(&entropy), &entropies, 1e-5);
}

#[test]
fn gumbel_max_frequencies_follow_the_softmax() {
    let row = [1.0f32, 0.0, -1.0, 2.0];
    let draws = 40_000;
    let logits = Tensor::from_slice(&row.repeat(draws))
        .unwrap()
        .reshape(&[draws, 4])
        .unwrap();
    let uniform = Stream::new(11).uniform(&[draws, 4]).unwrap();
    let sampled = sample_categorical(&logits, &uniform).unwrap();
    assert_eq!(sampled.shape(), [draws, 1]);

    let mut counts = [0.0f64; 4];
    for index in sampled.to_vec::<i64>().unwrap() {
        counts[index as usize] += 1.0;
    }
    // The standard error of a frequency is at most sqrt(0.25 / 40000) = 0.0025, so 0.012 is
    // almost five standard errors.
    for (count, log) in counts.iter().zip(host_log_softmax(&row)) {
        let (frequency, probability) = (count / draws as f64, log.exp());
        assert!(
            (frequency - probability).abs() < 0.012,
            "{frequency} vs {probability}"
        );
    }
}

#[test]
fn gaussian_log_prob_and_entropy_match_host_values() {
    let action = [[0.3f32, -1.2], [2.0, 0.0], [-0.7, 0.9]];
    let mean = [[0.0f32, -1.0], [1.0, 0.5], [-0.5, 0.5]];
    let log_std = [-0.5f32, 0.4];
    let table = |rows: &[[f32; 2]]| {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::from_slice(&flat).unwrap().reshape(&[3, 2]).unwrap()
    };

    let expected: Vec<f64> = action
        .iter()
        .zip(&mean)
        .map(|(point, center)| {
            (0..2)
                .map(|axis| {
                    let sigma = f64::from(log_std[axis]).exp();
                    let standardized = (f64::from(point[axis]) - f64::from(center[axis])) / sigma;
                    -0.5 * standardized * standardized
                        - sigma.ln()
                        - 0.5 * (2.0 * std::f64::consts::PI).ln()
                })
                .sum()
        })
        .collect();
    let log_std_tensor = Tensor::from_slice(&log_std).unwrap();
    let actual = gaussian_log_prob(&table(&action), &table(&mean), &log_std_tensor).unwrap();
    assert_eq!(actual.shape(), [3, 1]);
    assert_close(&host(&actual), &expected, 1e-5);

    let entropy: f64 = log_std
        .iter()
        .map(|std| f64::from(*std) + 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).ln())
        .sum();
    let actual = gaussian_entropy(&log_std_tensor).unwrap();
    assert_close(&host(&actual), &[entropy], 1e-5);
}

#[test]
fn explained_variance_is_one_for_a_perfect_critic_and_zero_for_the_mean() {
    let returns: Vec<f32> = (0..50)
        .map(|index| (index as f32 * 0.3).cos() * 2.0)
        .collect();
    let mean = returns.iter().sum::<f32>() / 50.0;
    let (returns, perfect) = (column(&returns), column(&returns));
    let flat = Tensor::full(&[50, 1], mean).unwrap();
    assert!(
        (explained_variance(&perfect, &returns)
            .unwrap()
            .item::<f32>()
            .unwrap()
            - 1.0)
            .abs()
            < 1e-5
    );
    assert!(
        explained_variance(&flat, &returns)
            .unwrap()
            .item::<f32>()
            .unwrap()
            .abs()
            < 1e-4
    );
}

#[test]
fn policy_drift_reports_kl_and_clip_fraction() {
    let same = policy_drift(&column(&[1.0; 8]), 0.2).unwrap();
    assert_eq!(host(&same), [0.0, 0.0]);

    // Ratios 1.5 and 0.5 leave [0.8, 1.2]; 1.1 and 0.9 do not. KL is mean(-ln ratio).
    let drift = host(&policy_drift(&column(&[1.5, 0.5, 1.1, 0.9]), 0.2).unwrap());
    let expected = -(1.5f64.ln() + 0.5f64.ln() + 1.1f64.ln() + 0.9f64.ln()) / 4.0;
    assert_close(&drift[..1], &[expected], 1e-6);
    assert_eq!(drift[1], 0.5);
}

#[test]
fn scaled_initialization_sets_the_gain_of_each_layer() {
    let mut builder = Builder::new(Initializer::random(3));
    let widths = [64, 128, 128, 4];
    let gains = (std::f32::consts::SQRT_2, 0.01);
    let network = mlp(&mut builder, "net", (&widths, Activation::Tanh, gains)).unwrap();
    let store = builder.finish();

    let deviation = |layer: usize| {
        let weight = host(&store.value(network.layers[layer].weight));
        let mean = weight.iter().sum::<f32>() / weight.len() as f32;
        let variance = weight.iter().map(|w| (w - mean).powi(2)).sum::<f32>() / weight.len() as f32;
        variance.sqrt()
    };
    // Hidden layers: sqrt(2) / sqrt(fan_in). The head: 0.01 / sqrt(fan_in).
    assert!(
        (deviation(0) - 2f32.sqrt() / 8.0).abs() < 0.01,
        "{}",
        deviation(0)
    );
    assert!((deviation(1) - 2f32.sqrt() / 128f32.sqrt()).abs() < 0.01);
    assert!((deviation(2) - 0.01 / 128f32.sqrt()).abs() < 2e-4);
    let biases = store
        .entries()
        .into_iter()
        .filter(|(name, _)| name.ends_with("bias"));
    assert!(
        biases
            .into_iter()
            .all(|(_, bias)| host(bias).iter().all(|value| *value == 0.0))
    );
}

#[test]
fn changing_the_learning_rate_keeps_the_optimizer_state() {
    let mut builder = Builder::new(Initializer::random(5));
    let net = mlp(
        &mut builder,
        "net",
        (&[3, 4, 1], Activation::Tanh, (1.0, 1.0)),
    )
    .unwrap();
    let (mut first, mut second) = (
        builder.finish(),
        Builder::new(Initializer::random(6)).finish(),
    );
    let mut optimizers = [
        AdamW::new(adam_settings(1e-3, 1e-5), first.parameters()).unwrap(),
        AdamW::new(adam_settings(1e-3, 1e-5), second.parameters()).unwrap(),
    ];

    let input = Tensor::ones(&[2, 3]).unwrap();
    net.forward(&first, &input)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    step_networks([&mut first, &mut second], &mut optimizers, 0.5).unwrap();
    let steps = optimizers[0].steps().to_vec();
    let moment = host(&optimizers[0].first_moment()[0]);
    assert!(steps.iter().all(|count| *count == 1));

    set_learning_rate(&mut optimizers[0], 2.5e-4).unwrap();
    assert_eq!(optimizers[0].settings().learning_rate, 2.5e-4);
    assert_eq!(optimizers[0].settings().epsilon, 1e-5);
    assert_eq!(optimizers[0].steps(), steps);
    assert_eq!(host(&optimizers[0].first_moment()[0]), moment);
}

#[test]
fn lambda_is_parsed_out_of_the_arguments_and_defaults_to_the_gae_standard() {
    let text = |words: &[&str]| {
        words
            .iter()
            .map(|word| word.to_string())
            .collect::<Vec<_>>()
    };

    let (lambda, rest) = take_smoothing(text(&["--output", "out"])).unwrap();
    assert_eq!((lambda, rest), (0.95, text(&["--output", "out"])));

    let (lambda, rest) =
        take_smoothing(text(&["--lambda", "0", "--actions", "continuous"])).unwrap();
    assert_eq!((lambda, rest), (0.0, text(&["--actions", "continuous"])));

    for bad in [&["--lambda"][..], &["--lambda", "1.5"], &["--lambda", "x"]] {
        assert!(take_smoothing(text(bad)).is_err(), "{bad:?}");
    }
}
