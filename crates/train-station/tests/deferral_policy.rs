//! Forward policy, failure timing, training invariance and scoped ownership.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use train_station::runtime::{CpuExecutionOptions, CpuThreading, DeferralPolicy};
use train_station::{
    BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, Tensor, default_runtime, no_grad,
};

fn runtime(policy: DeferralPolicy) -> Runtime {
    Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .deferral_policy(policy)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

fn bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<f32>()
        .unwrap()
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

#[test]
fn immediate_reports_content_errors_at_the_call_and_default_at_observation() {
    let immediate = runtime(DeferralPolicy::immediate());
    immediate.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        let error = numerator.fmod(&zero).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.message().contains("fmod: division by zero"));
        assert_eq!(numerator.to_vec::<i64>().unwrap(), [7]);
    });

    let deferred = runtime(DeferralPolicy::default());
    deferred.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        let output = numerator.fmod(&zero).unwrap();
        let error = output.to_vec::<i64>().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Execution);
        assert!(error.message().contains("fmod: division by zero"));
        assert_eq!(output.eval().err().unwrap().message(), error.message());
    });
}

#[test]
fn immediate_inplace_updates_complete_and_failures_preserve_the_target() {
    let owner = runtime(DeferralPolicy::immediate());
    owner.enter(|| {
        let mut target = Tensor::from_slice(&[7i64]).unwrap();
        let divisor = Tensor::from_slice(&[3i64]).unwrap();
        target.fmod_(&divisor).unwrap();
        assert_eq!(target.to_vec::<i64>().unwrap(), [1]);

        let zero = Tensor::from_slice(&[0i64]).unwrap();
        assert_eq!(
            target.fmod_(&zero).unwrap_err().kind(),
            ErrorKind::Execution
        );
        assert_eq!(target.to_vec::<i64>().unwrap(), [1]);
    });
}

#[test]
fn immediate_replay_and_view_calls_observe_prior_deferred_failures() {
    let owner = runtime(DeferralPolicy::default());
    owner.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        let pending = numerator.fmod(&zero).unwrap();
        let executable = pending.executable().unwrap();

        owner.set_deferral_policy(DeferralPolicy::immediate());
        assert_eq!(
            executable
                .run(&owner, &[&numerator, &zero])
                .unwrap_err()
                .kind(),
            ErrorKind::Execution
        );
        assert_eq!(
            pending.reshape(&[]).unwrap_err().kind(),
            ErrorKind::Execution
        );
        assert_eq!(
            pending.select(0, 0).unwrap_err().kind(),
            ErrorKind::Execution
        );
        assert_eq!(pending.index(&[]).unwrap_err().kind(), ErrorKind::Execution);
        assert_eq!(
            pending
                .unfold(train_station::Unfold::new(0, 1, 1))
                .unwrap_err()
                .kind(),
            ErrorKind::Execution
        );
        assert_eq!(
            pending.cast(pending.dtype()).unwrap_err().kind(),
            ErrorKind::Execution
        );
        assert_eq!(
            pending.sum_to_size(&[1]).unwrap_err().kind(),
            ErrorKind::Execution
        );
        assert_eq!(
            pending.to_device(pending.device()).unwrap_err().kind(),
            ErrorKind::Execution
        );
    });
}

#[test]
fn either_zero_bound_realizes_even_empty_outputs_before_returning() {
    for policy in [
        DeferralPolicy::immediate(),
        DeferralPolicy::bounded(8, 0),
        DeferralPolicy::bounded(0, usize::MAX),
    ] {
        let owner = runtime(policy);
        owner.enter(|| {
            let empty = Tensor::from_slice::<f32>(&[]).unwrap();
            let output = empty.neg().unwrap();
            assert!(output.executable().is_err(), "realized recipe was consumed");
            assert!(output.to_vec::<f32>().unwrap().is_empty());

            let diagnostics = owner.deferral_diagnostics();
            assert_eq!(diagnostics.forced_realizations(), 1);
            assert_eq!(diagnostics.high_water_invocations(), 0);
            assert_eq!(diagnostics.high_water_bytes(), 0);
        });
    }
}

#[test]
fn metadata_errors_are_identical_under_immediate_and_default() {
    let run = |policy| {
        runtime(policy).enter(|| {
            let left = Tensor::from_slice(&[1i64, 2]).unwrap();
            let right = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
            let shape = left.fmod(&right).unwrap_err();
            assert_eq!(shape.kind(), ErrorKind::Shape);

            let boolean = Tensor::from_bool_slice(&[true, false]).unwrap();
            let dtype = boolean.fmod(&boolean).unwrap_err();
            assert_eq!(dtype.kind(), ErrorKind::Dtype);

            [shape, dtype].map(|error| (error.kind(), error.message().to_owned()))
        })
    };
    assert_eq!(
        run(DeferralPolicy::immediate()),
        run(DeferralPolicy::default())
    );
}

#[test]
fn seeded_training_values_gradients_and_updates_are_bit_identical() {
    let run = |policy| {
        let owner = runtime(policy);
        owner.enter(|| {
            let mut weights = Tensor::from_slice(&[0.2f32, 0.5])
                .unwrap()
                .requires_grad(true)
                .unwrap();
            let input = Tensor::from_slice(&[3.0f32, 4.0]).unwrap();
            let mut prediction = weights.mul(&input).unwrap();
            for _ in 0..80 {
                prediction = prediction.neg().unwrap();
            }
            let loss = prediction.square().unwrap().sum().unwrap();
            let values = bits(&loss);
            let before = owner.deferral_diagnostics();

            loss.backward_with(
                BackwardOptions::new()
                    .with_seed(Tensor::scalar(0.75f32).unwrap())
                    .with_retain(false),
            )
            .unwrap();

            // The forward policy and its diagnostics do not govern backward work.
            assert_eq!(owner.deferral_diagnostics(), before);

            let gradient = weights.grad().unwrap();
            let gradients = bits(&gradient);

            {
                let _guard = no_grad();
                let rate = Tensor::scalar(0.01f32).unwrap();
                weights.sub_(&gradient.mul(&rate).unwrap()).unwrap();
            }

            (values, gradients, bits(&weights))
        })
    };

    let expected = run(DeferralPolicy::default());
    assert_eq!(run(DeferralPolicy::immediate()), expected);
    assert_eq!(run(DeferralPolicy::unbounded()), expected);
}

#[test]
fn bounded_accumulation_keeps_100000_steps_within_the_configured_limits() {
    let policy = DeferralPolicy::bounded(8, 1024 * 1024);
    let owner = runtime(policy);
    owner.enter(|| {
        let _guard = no_grad();
        let increment = Tensor::scalar(1.0f32).unwrap();
        let mut current = Tensor::scalar(0.0f32).unwrap();

        for _ in 0..100_000 {
            current = current.add(&increment).unwrap();
            let diagnostics = owner.deferral_diagnostics();
            assert!(diagnostics.high_water_invocations() <= policy.max_invocations());
            assert!(diagnostics.high_water_bytes() <= policy.max_bytes());
            assert!(owner.memory_stats().requested_live_bytes() <= policy.max_bytes());
        }

        let diagnostics = owner.deferral_diagnostics();
        assert_eq!(diagnostics.high_water_invocations(), 8);
        assert!(diagnostics.high_water_bytes() > 0);
        assert!(diagnostics.forced_realizations() > 0);
        assert_eq!(current.to_vec::<f32>().unwrap(), [100_000.0]);
    });
}

#[test]
fn unbounded_accumulation_retains_a_growing_pending_history() {
    let owner = runtime(DeferralPolicy::unbounded());
    owner.enter(|| {
        let increment = Tensor::scalar(1.0f32).unwrap();
        let mut current = Tensor::scalar(0.0f32).unwrap();

        for _ in 0..1000 {
            current = current.add(&increment).unwrap();
        }

        let diagnostics = owner.deferral_diagnostics();
        assert_eq!(diagnostics.forced_realizations(), 0);
        assert_eq!(diagnostics.high_water_invocations(), 1000);
        assert!(diagnostics.high_water_bytes() > 1000 * size_of::<f32>());
        assert_eq!(current.to_vec::<f32>().unwrap(), [1000.0]);
    });
}

#[test]
fn byte_bound_forces_realization_before_the_invocation_limit() {
    let owner = runtime(DeferralPolicy::bounded(64, 16 * 1024));
    owner.enter(|| {
        let mut current = Tensor::ones(&[1024]).unwrap();
        current.eval().unwrap();

        for _ in 0..10 {
            current = current.neg().unwrap();
        }

        let diagnostics = owner.deferral_diagnostics();
        assert!(diagnostics.forced_realizations() > 0);
        assert!(diagnostics.high_water_invocations() < 64);
        assert!(diagnostics.high_water_bytes() <= 16 * 1024);
        assert_eq!(current.to_vec::<f32>().unwrap(), vec![1.0; 1024]);
    });
}

#[test]
fn default_runtime_live_change_applies_to_old_work_and_forks_only() {
    let owner = default_runtime().unwrap();
    let original = owner.deferral_policy();
    let independent = runtime(DeferralPolicy::unbounded());
    let fork = owner.fork();
    owner.set_deferral_policy(DeferralPolicy::unbounded());

    let numerator = Tensor::from_slice(&[7i64]).unwrap();
    let zero = Tensor::from_slice(&[0i64]).unwrap();
    let pending = numerator.fmod(&zero).unwrap();

    owner.set_deferral_policy(DeferralPolicy::immediate());
    assert_eq!(fork.deferral_policy(), DeferralPolicy::immediate());
    assert_eq!(independent.deferral_policy(), DeferralPolicy::unbounded());
    assert!(
        pending.neg().is_err(),
        "the next consumer observes old failed work"
    );
    assert_eq!(
        pending.reshape(&[]).unwrap_err().kind(),
        ErrorKind::Execution
    );

    fork.set_deferral_policy(DeferralPolicy::bounded(8, 1024));
    assert_eq!(owner.deferral_policy(), DeferralPolicy::bounded(8, 1024));
    owner.set_deferral_policy(original);
}

#[test]
fn scopes_nest_restore_out_of_order_and_do_not_cross_threads() {
    let owner = runtime(DeferralPolicy::default());
    let fork = owner.fork();
    let independent = runtime(DeferralPolicy::default());
    let older = owner.deferral_scope(DeferralPolicy::immediate());

    owner.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        assert!(numerator.fmod(&zero).is_err());
    });

    let middle = fork.deferral_scope(DeferralPolicy::unbounded());
    owner.enter(|| {
        let numerator = Tensor::from_slice(&[7i64]).unwrap();
        let zero = Tensor::from_slice(&[0i64]).unwrap();
        assert!(numerator.fmod(&zero).is_ok());
    });

    let newer = owner.deferral_scope(DeferralPolicy::bounded(8, 1024));
    drop(middle);
    assert_eq!(fork.deferral_policy(), DeferralPolicy::bounded(8, 1024));
    drop(older);
    assert_eq!(owner.deferral_policy(), DeferralPolicy::bounded(8, 1024));
    owner.set_deferral_policy(DeferralPolicy::unbounded());
    assert_eq!(owner.deferral_policy(), DeferralPolicy::bounded(8, 1024));
    assert_eq!(independent.deferral_policy(), DeferralPolicy::default());

    let catalog = Arc::clone(owner.catalog());
    let pool = Arc::clone(owner.pool());

    std::thread::spawn(move || {
        let local = Runtime::from_shared(catalog, pool, CpuExecutionOptions::new()).unwrap();
        assert_eq!(local.deferral_policy(), DeferralPolicy::default());
        assert_eq!(
            default_runtime().unwrap().deferral_policy(),
            DeferralPolicy::default()
        );
    })
    .join()
    .unwrap();

    drop(newer);
    assert_eq!(owner.deferral_policy(), DeferralPolicy::unbounded());

    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _guard = owner.deferral_scope(DeferralPolicy::immediate());
        panic!("restore the live setting");
    }));
    assert!(panic.is_err());
    assert_eq!(owner.deferral_policy(), DeferralPolicy::unbounded());
}

#[test]
fn policies_at_or_below_64_preserve_fusion_capture() {
    for limit in [8, 64] {
        let owner = runtime(DeferralPolicy::bounded(limit, 16 * 1024 * 1024));
        owner.enter(|| {
            let mut current = Tensor::ones(&[1025]).unwrap();
            current.eval().unwrap();

            for _ in 0..limit {
                current = current.neg().unwrap();
            }

            assert_eq!(
                current.executable().unwrap().plan().operation_count(),
                limit
            );
            assert_eq!(owner.deferral_diagnostics().forced_realizations(), 0);
            assert_eq!(current.to_vec::<f32>().unwrap(), vec![1.0; 1025]);
        });
    }
}

#[test]
fn deferral_policy_fields_are_private() {
    // API-shape control supplements the compile-fail rustdoc at the public type.
    let source = include_str!("../src/runtime/deferral/policy.rs");

    let fields = source
        .split_once("pub struct DeferralPolicy {")
        .unwrap()
        .1
        .split_once('}')
        .unwrap()
        .0;

    assert!(!fields.contains("pub ") && !fields.contains("pub("));

    let policy = DeferralPolicy::default();
    assert_eq!(
        (policy.max_invocations(), policy.max_bytes()),
        (64, 16 * 1024 * 1024)
    );
}
