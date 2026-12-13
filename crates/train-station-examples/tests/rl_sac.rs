//! The Soft Actor-Critic pieces: the tanh-squashed Gaussian and its exact log probability, the
//! bounded log standard deviation, the soft critic target with no entropy bootstrap at a
//! termination, the actor loss that reaches the actor and no critic, the direction in which the
//! temperature moves, the Polyak update of the target critics and determinism per seed.
use train_station::{BOOL_DTYPE, Tensor};
use train_station_examples::data::Stream;
use train_station_examples::optimizers::AdamW;
use train_station_examples::rl::critic::{TwinCritic, adam};
use train_station_examples::rl::heads::{
    LOG_STD_MAX, LOG_STD_MIN, soft_log_std, squashed_log_prob, squashed_mode, squashed_sample,
};
use train_station_examples::rl::replay::Transitions;
use train_station_examples::rl::soft::{SoftActor, Temperature, actor_update, soft_target};

const OBSERVATIONS: usize = 4;
const AXES: usize = 2;
const HIDDEN: usize = 16;

fn host(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn matrix(values: &[f32], columns: usize) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .reshape(&[values.len() / columns, columns])
        .unwrap()
}

fn normal(stream: &mut Stream, rows: usize, columns: usize) -> Tensor {
    stream.normal(&[rows, columns], 1.0).unwrap()
}

fn actor(seed: u64) -> SoftActor {
    SoftActor::new(seed, (OBSERVATIONS, HIDDEN, AXES)).unwrap()
}

/// The squashed density written out in f64: the Gaussian log density of `u` minus
/// `ln(1 - tanh(u)^2)`, summed over the axes of one row.
fn reference_log_prob(row: &[(f64, f64, f64)]) -> f64 {
    row.iter()
        .map(|&(pre_tanh, mean, log_std)| {
            let z = (pre_tanh - mean) / log_std.exp();
            let gaussian = -0.5 * z * z - log_std - 0.5 * (2.0 * std::f64::consts::PI).ln();
            gaussian - (1.0 - pre_tanh.tanh().powi(2)).ln()
        })
        .sum()
}

#[test]
fn the_squashed_log_probability_matches_the_written_out_density() {
    let rows = [
        [(0.3, 0.1, -0.5), (-1.2, 0.4, 0.2)],
        [(2.0, -0.3, -1.5), (0.0, 0.0, 0.0)],
        [(-0.7, 0.9, 0.8), (1.1, 1.0, -2.0)],
    ];
    let column = |pick: fn(&(f64, f64, f64)) -> f64| -> Tensor {
        let values: Vec<f32> = rows
            .iter()
            .flatten()
            .map(|entry| pick(entry) as f32)
            .collect();
        matrix(&values, AXES)
    };
    let (pre_tanh, mean, log_std) = (
        column(|entry| entry.0),
        column(|entry| entry.1),
        column(|entry| entry.2),
    );

    let got = host(&squashed_log_prob(&pre_tanh, &mean, &log_std).unwrap());

    assert_eq!(got.len(), rows.len());
    for (value, row) in got.iter().zip(&rows) {
        let want = reference_log_prob(row);
        assert!((f64::from(*value) - want).abs() < 1e-4, "{value} != {want}");
    }
}

#[test]
fn the_squashed_density_integrates_to_one_over_the_action_range() {
    // One axis, u ~ N(0.3, 0.7^2). The density of a = tanh(u) is evaluated at a grid of actions
    // (u = atanh a) and summed by the trapezoid rule: a wrong correction term would not give 1.
    let (mean, log_std) = (0.3f32, 0.7f32.ln());
    let count = 20_000usize;
    let limit = 0.999_99f64;
    let step = 2.0 * limit / (count - 1) as f64;
    let actions: Vec<f64> = (0..count)
        .map(|index| -limit + step * index as f64)
        .collect();
    let pre_tanh: Vec<f32> = actions.iter().map(|action| action.atanh() as f32).collect();

    let ones = Tensor::full(&[count, 1], 1.0f32).unwrap();
    let density = squashed_log_prob(
        &matrix(&pre_tanh, 1),
        &ones.mul_scalar(mean).unwrap(),
        &ones.mul_scalar(log_std).unwrap(),
    )
    .unwrap()
    .exp()
    .unwrap();
    let values = host(&density);
    let total: f64 = values
        .windows(2)
        .map(|pair| 0.5 * f64::from(pair[0] + pair[1]) * step)
        .sum();

    assert!(
        (total - 1.0).abs() < 1e-2,
        "the density integrates to {total}"
    );
}

#[test]
fn the_correction_stays_finite_for_saturated_draws() {
    let big = matrix(&[30.0, -30.0, 60.0, 0.0], AXES);
    let zeros = Tensor::zeros(&[2, AXES]).unwrap();

    let log_prob = host(&squashed_log_prob(&big, &zeros, &zeros).unwrap());

    // The direct form is ln 0 here. The true value is ln(1 - tanh(u)^2) = 2 (ln 2 - |u|), so
    // each axis adds 2 (|u| - ln 2) to the Gaussian log density -0.5 u^2 - 0.5 ln(2 pi).
    assert!(log_prob.iter().all(|value| value.is_finite()));
    let gaussian =
        |pre_tanh: f64| -0.5 * pre_tanh * pre_tanh - 0.5 * (2.0 * std::f64::consts::PI).ln();
    let corrected =
        |pre_tanh: f64| gaussian(pre_tanh) + 2.0 * (pre_tanh.abs() - std::f64::consts::LN_2);
    let want = corrected(30.0) + corrected(-30.0);
    assert!((f64::from(log_prob[0]) - want).abs() < 1e-3 * want.abs());
}

#[test]
fn sampled_actions_lie_inside_the_bounds() {
    let policy = actor(1);
    let mut stream = Stream::new(2);
    let observations = normal(&mut stream, 256, OBSERVATIONS);

    let (action, log_prob) = policy
        .sample(&observations, &normal(&mut stream, 256, AXES))
        .unwrap();
    assert_eq!(action.shape(), [256, AXES]);
    assert_eq!(log_prob.shape(), [256, 1]);
    assert!(host(&action).iter().all(|value| value.abs() < 1.0));
    assert!(host(&log_prob).iter().all(|value| value.is_finite()));

    // Even absurd noise cannot leave the bounds, and the deterministic action is inside too.
    let (extreme, _) = squashed_sample(
        &Tensor::full(&[4, AXES], 3.0f32).unwrap(),
        &Tensor::full(&[4, AXES], LOG_STD_MAX).unwrap(),
        &Tensor::full(&[4, AXES], 50.0f32).unwrap(),
    )
    .unwrap();
    assert!(
        host(&extreme)
            .iter()
            .all(|value| (-1.0..=1.0).contains(value))
    );
    let mode = policy.mode(&observations).unwrap();
    assert!(host(&mode).iter().all(|value| value.abs() < 1.0));
    let mean = host(&squashed_mode(&policy.distribution(&observations).unwrap().0).unwrap());
    assert_eq!(host(&mode), mean);
}

#[test]
fn the_log_standard_deviation_stays_in_range_with_a_gradient_everywhere() {
    let raw = matrix(&[-1000.0, -3.0, 0.0, 3.0, 1000.0, 0.5], 3);
    let values = host(&soft_log_std(&raw).unwrap());
    assert!(
        values
            .iter()
            .all(|value| (LOG_STD_MIN..=LOG_STD_MAX).contains(value))
    );
    assert!((values[2] - 0.5 * (LOG_STD_MIN + LOG_STD_MAX)).abs() < 1e-5);

    let tracked = matrix(&[-1.0, 0.0, 1.0], 3).requires_grad(true).unwrap();
    soft_log_std(&tracked)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert!(
        host(&tracked.grad().unwrap())
            .iter()
            .all(|slope| *slope > 0.0)
    );
}

fn twin_critic() -> TwinCritic {
    TwinCritic::new(OBSERVATIONS + AXES, HIDDEN, [11, 12]).unwrap()
}

/// `rows` transitions where row `index` is terminated when `index` is odd.
fn transitions(rows: usize, stream: &mut Stream) -> Transitions {
    let terminated: Vec<f32> = (0..rows).map(|index| (index % 2) as f32).collect();
    Transitions {
        observations: normal(stream, rows, OBSERVATIONS),
        actions: stream.uniform(&[rows, AXES]).unwrap(),
        rewards: normal(stream, rows, 1),
        final_observations: normal(stream, rows, OBSERVATIONS),
        terminated: matrix(&terminated, 1).cast(&BOOL_DTYPE).unwrap(),
    }
}

#[test]
fn the_soft_target_subtracts_the_entropy_term_and_a_termination_bootstraps_nothing() {
    let (policy, critic) = (actor(3), twin_critic());
    let mut stream = Stream::new(4);
    let batch = transitions(8, &mut stream);
    let noise = normal(&mut stream, 8, AXES);
    let alpha = Tensor::full(&[1], 0.3f32).unwrap();
    let discount = 0.9;

    let goal = soft_target((&policy, &critic), (&batch, &noise, &alpha), discount).unwrap();

    let (next, log_prob) = policy.sample(&batch.final_observations, &noise).unwrap();
    let value = host(
        &critic
            .target_minimum((&batch.final_observations, &next))
            .unwrap(),
    );
    let (rewards, log_prob) = (host(&batch.rewards), host(&log_prob));
    assert!(!goal.tracks_grad());
    for (row, y) in host(&goal).iter().enumerate() {
        let want = if row % 2 == 1 {
            rewards[row]
        } else {
            rewards[row] + discount * (value[row] - 0.3 * log_prob[row])
        };
        assert!((y - want).abs() < 1e-5, "row {row}: {y} != {want}");
    }
}

#[test]
fn the_actor_loss_reaches_the_actor_and_no_critic() {
    let (policy, critic) = (actor(5), twin_critic());
    let mut stream = Stream::new(6);
    let observations = normal(&mut stream, 32, OBSERVATIONS);
    let noise = normal(&mut stream, 32, AXES);
    let alpha = Tensor::full(&[1], 0.2f32).unwrap();
    let before: Vec<Vec<f32>> = critic.online[0].parameters().iter().map(host).collect();

    let update = actor_update((&policy, &critic), (&observations, &noise, &alpha)).unwrap();

    assert_eq!(update.gradients.len(), policy.store.parameters().len());
    assert!(update.gradients.iter().all(Option::is_some));
    assert!(
        update
            .gradients
            .iter()
            .flatten()
            .any(|gradient| host(gradient).iter().any(|entry| *entry != 0.0))
    );
    assert!(
        update
            .gradients
            .iter()
            .flatten()
            .all(|gradient| host(gradient).iter().all(|entry| entry.is_finite()))
    );
    for store in &critic.online {
        assert!(store.gradients().iter().all(Option::is_none));
    }
    let after: Vec<Vec<f32>> = critic.online[0].parameters().iter().map(host).collect();
    assert_eq!(before, after);
    assert!(!update.loss.tracks_grad() && !update.log_prob.tracks_grad());

    // The loss is `mean(alpha log pi - min Q)`: check it against its parts.
    let (action, log_prob) = policy.sample(&observations, &noise).unwrap();
    let pair = (&observations, &action);
    let [first, second] = critic.values(pair).unwrap();
    let value = host(&first.minimum(&second).unwrap());
    let log_prob = host(&log_prob);
    let want: f32 = value
        .iter()
        .zip(&log_prob)
        .map(|(quality, logp)| 0.2 * logp - quality)
        .sum::<f32>()
        / 32.0;
    assert!((update.loss.item::<f32>().unwrap() - want).abs() < 1e-5);
}

#[test]
fn an_actor_step_changes_the_policy_toward_higher_value() {
    let (mut policy, critic) = (actor(7), twin_critic());
    let mut optimizer = AdamW::new(adam(1e-2), policy.store.parameters()).unwrap();
    let mut stream = Stream::new(8);
    let observations = normal(&mut stream, 64, OBSERVATIONS);
    let alpha = Tensor::full(&[1], 0.0f32).unwrap();
    let loss_with = |policy: &SoftActor, noise: &Tensor| {
        actor_update((policy, &critic), (&observations, noise, &alpha))
            .unwrap()
            .loss
            .item::<f32>()
            .unwrap()
    };
    let noise = normal(&mut stream, 64, AXES);
    let first = loss_with(&policy, &noise);

    for _ in 0..20 {
        let update = actor_update((&policy, &critic), (&observations, &noise, &alpha)).unwrap();
        policy.step(&mut optimizer, &update.gradients).unwrap();
    }

    assert!(loss_with(&policy, &noise) < first);
}

#[test]
fn entropy_above_the_target_lowers_alpha_and_below_it_raises_alpha() {
    // Two axes: the target entropy is -2, so a log probability of -5 is entropy 5 (above) and
    // +5 is entropy -5 (below).
    for (log_prob, direction) in [(-5.0f32, -1.0f32), (5.0, 1.0), (2.0, 0.0)] {
        let mut temperature = Temperature::new((0.2, AXES), 1e-2).unwrap();
        assert_eq!(temperature.target_entropy(), -2.0);
        let before = temperature.alpha().unwrap().item::<f32>().unwrap();
        assert!((before - 0.2).abs() < 1e-6);

        let loss = temperature
            .loss(&Tensor::full(&[16, 1], log_prob).unwrap())
            .unwrap();
        assert!((loss.item::<f32>().unwrap() - -(0.2f32.ln()) * (log_prob - 2.0)).abs() < 1e-4);
        for _ in 0..5 {
            temperature
                .step(&Tensor::full(&[16, 1], log_prob).unwrap())
                .unwrap();
        }

        let after = temperature.alpha().unwrap().item::<f32>().unwrap();
        assert!(!temperature.alpha().unwrap().tracks_grad());
        assert_eq!(
            (after - before).signum() * direction.abs(),
            direction,
            "log_prob {log_prob}"
        );
        if direction == 0.0 {
            assert!((after - before).abs() < 1e-6);
        }
    }
}

#[test]
fn the_target_critics_follow_the_online_ones_by_tau() {
    let mut critic = twin_critic();
    let mut stream = Stream::new(20);
    let values = critic.online[0]
        .parameters()
        .iter()
        .map(|parameter| stream.normal(parameter.shape(), 1.0).unwrap())
        .collect();
    critic.online[0].assign(values).unwrap();
    let online: Vec<Vec<f32>> = critic.online[0].parameters().iter().map(host).collect();
    let before: Vec<Vec<f32>> = critic.target[0].parameters().iter().map(host).collect();

    critic.soft_update(0.005).unwrap();

    for ((got, own), fresh) in critic.target[0]
        .parameters()
        .iter()
        .zip(&before)
        .zip(&online)
    {
        for ((value, old), new) in host(got).iter().zip(own).zip(fresh) {
            assert!((value - (0.995 * old + 0.005 * new)).abs() < 1e-6);
        }
    }
}

#[test]
fn one_seed_gives_one_policy_and_one_draw() {
    let mut stream = Stream::new(30);
    let observations = normal(&mut stream, 16, OBSERVATIONS);
    let (first, second, other) = (actor(9), actor(9), actor(10));

    let draw = |policy: &SoftActor| {
        let mut noise = Stream::new(31);
        host(&policy.act(&observations, &mut noise).unwrap())
    };

    assert_eq!(draw(&first), draw(&second));
    assert_ne!(draw(&first), draw(&other));
    assert_eq!(
        host(&first.mode(&observations).unwrap()),
        host(&second.mode(&observations).unwrap())
    );
}
