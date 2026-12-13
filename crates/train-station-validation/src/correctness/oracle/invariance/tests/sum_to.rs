//! Broadcast-reduction (`sum_to`) invariance on the canonical tree schedules.

use train_station::kernel::DispatchMode;
use train_station::runtime::CpuExecutionOptions;
use train_station::{BackwardOptions, BuiltinCpuProvider, Runtime, SliceRange, Tensor};

#[cfg(feature = "parallel")]
use super::super::family_schedules;
use crate::correctness::oracle::bound::score_bound_ratios;
use crate::correctness::oracle::types::OracleStatus;
#[cfg(feature = "parallel")]
use crate::correctness::oracle::types::{CanonicalKind, InvarianceReport};

/// Broadcast rows. 4 × STEPS F32 is 256 KiB of issued cotangent, so the
/// issued-traffic team cap admits every forced reduction-tree team.
const STEPS: usize = 16384;

/// Below 128 KiB issued (4 × 4096 F32 = 64 KiB): team2 and team4 are ineligible.
const UNDERSIZED_STEPS: usize = 4096;

/// Compare `sum_to` across real reduction-tree schedules and cotangent layouts.
#[cfg(feature = "parallel")]
pub(in super::super) fn sweep_sum_to() -> (InvarianceReport, OracleStatus, f64) {
    let values = cotangent_values(STEPS);
    let (report, _) = sweep_schedules(STEPS, &values, LayoutSet::All);
    let baseline = grad_bits(None, Cotangent::Packed, STEPS, &values).expect("serial sum_to");
    let (status, ratio) = bound_of(STEPS, &values, &baseline);
    (report, status, ratio)
}

/// Force the three reduction-tree schedules once (packed cotangent only).
#[cfg(feature = "parallel")]
fn sweep_schedules(steps: usize, values: &[f32], layouts: LayoutSet) -> (InvarianceReport, u32) {
    let baseline = grad_bits(None, Cotangent::Packed, steps, values).expect("serial sum_to");
    let mut compared = 0u32;
    let mut mismatches = 0u32;
    let mut ineligible = 0u32;
    let mut ineligible_name: Option<String> = None;

    let cotangents: &[Cotangent] = match layouts {
        LayoutSet::All => &[Cotangent::Packed, Cotangent::Transposed, Cotangent::Offset],
    };

    for (name, workers) in family_schedules("sum_to") {
        for cotangent in cotangents {
            match grad_bits(Some((*name, *workers)), *cotangent, steps, values) {
                Ok(bits) => {
                    compared += 1;
                    if bits != baseline {
                        mismatches += 1;
                    }
                }
                Err(message)
                    if message.contains("ineligible") || message.contains("does not fit") =>
                {
                    ineligible += 1;
                    if ineligible_name.is_none() {
                        ineligible_name = Some(format!("{name}:w{workers}"));
                    }
                }
                Err(message) => panic!("sum_to force failed: {message}"),
            }
        }
    }

    let report = InvarianceReport::from_counts_named(
        CanonicalKind::Canonical,
        (compared, mismatches, 0, ineligible),
        ineligible_name,
    );

    (report, ineligible)
}

#[cfg(feature = "parallel")]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum LayoutSet {
    All,
}

fn bound_of(steps: usize, values: &[f32], bits: &[u32]) -> (OracleStatus, f64) {
    let candidate: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
    let mut oracles = Vec::new();
    let mut abs_sums = Vec::new();
    let mut depths = Vec::new();
    let mut uncertainties = Vec::new();

    for destination in 0..4 {
        let mut total = 0.0f64;
        let mut abs_sum = 0.0f64;

        for step in 0..steps {
            let value = values[step * 4 + destination] as f64;
            total += value;
            abs_sum += value.abs();
        }

        oracles.push(total);
        abs_sums.push(abs_sum);
        depths.push(train_station::canonical_sum_depth(steps));
        uncertainties.push(0.0);
    }

    score_bound_ratios(&candidate, &oracles, &uncertainties, &abs_sums, &depths)
}

fn cotangent_values(steps: usize) -> Vec<f32> {
    let mut values: Vec<f32> = (0..4 * steps)
        .map(|index| ((index % 19) as f32 - 8.0) * 0.125)
        .collect();

    if values.len() > 100 {
        values[100] = f32::from_bits(0x8000_0000);
    }

    values
}

#[derive(Clone, Copy)]
enum Cotangent {
    Packed,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    Transposed,
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    Offset,
}

fn grad_bits(
    schedule: Option<(&str, u32)>,
    cotangent: Cotangent,
    steps: usize,
    values: &[f32],
) -> Result<Vec<u32>, String> {
    let mut builder = Runtime::builder()
        .install(BuiltinCpuProvider)
        .map_err(|error| error.to_string())?
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_trace_limit(8);

    if let Some((name, workers)) = schedule {
        builder = builder.dispatch_mode(DispatchMode::force_schedule(
            ("sum_to_cpu", "1.0.0"),
            (name, workers),
        ));
    }

    let runtime = builder.build().map_err(|error| error.to_string())?;

    runtime.enter(|| {
        let leaf = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0])
            .map_err(|error| error.to_string())?
            .requires_grad(true)
            .map_err(|error| error.to_string())?;
        let expanded = leaf
            .expand(&[steps, 4])
            .map_err(|error| error.to_string())?;
        let seed = seed_tensor(cotangent, steps, values)?;

        expanded
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .map_err(|error| error.to_string())?;

        if let Some((name, workers)) = schedule {
            let path = runtime
                .selected_paths()
                .into_iter()
                .find(|path| path.name == "sum_to_cpu")
                .ok_or_else(|| "sum_to schedule was not recorded".to_string())?;

            if path.configuration().name() != name || path.workers() != workers {
                return Err(format!(
                    "bound {} workers {} , forced {name} {workers}",
                    path.configuration().name(),
                    path.workers()
                ));
            }
        }

        leaf.grad()
            .ok_or_else(|| "missing broadcast gradient".to_string())?
            .to_vec::<f32>()
            .map(|values| values.into_iter().map(f32::to_bits).collect())
            .map_err(|error| error.to_string())
    })
}

fn tiny_team4() -> Result<(), String> {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .map_err(|error| error.to_string())?
        .cpu_execution(CpuExecutionOptions::new().with_max_workers(4))
        .dispatch_trace_limit(8)
        .dispatch_mode(DispatchMode::force_schedule(
            ("sum_to_cpu", "1.0.0"),
            ("team4-reduction-tree", 4),
        ))
        .build()
        .map_err(|error| error.to_string())?;

    runtime.enter(|| {
        let leaf = Tensor::from_slice(&[1.0f32])
            .map_err(|error| error.to_string())?
            .requires_grad(true)
            .map_err(|error| error.to_string())?;
        let expanded = leaf.expand(&[2]).map_err(|error| error.to_string())?;
        let seed = Tensor::from_slice(&[3.0f32, 4.0]).map_err(|error| error.to_string())?;

        expanded
            .backward_with(BackwardOptions::new().with_seed(seed).with_retain(false))
            .map_err(|error| error.to_string())
    })
}

fn seed_tensor(cotangent: Cotangent, steps: usize, values: &[f32]) -> Result<Tensor, String> {
    let tensor = match cotangent {
        Cotangent::Packed => Tensor::from_iter(values.iter().copied(), &[steps, 4]),
        Cotangent::Transposed => {
            let mut stored = vec![0.0f32; values.len()];

            for destination in 0..4 {
                for step in 0..steps {
                    stored[destination * steps + step] = values[step * 4 + destination];
                }
            }

            Tensor::from_iter(stored, &[4, steps]).and_then(|tensor| tensor.transpose(0, 1))
        }
        Cotangent::Offset => {
            let mut stored = vec![0.0f32; steps * 5];

            for step in 0..steps {
                stored[step * 5 + 1..step * 5 + 5].copy_from_slice(&values[step * 4..step * 4 + 4]);
            }

            Tensor::from_iter(stored, &[steps, 5])
                .and_then(|tensor| tensor.slice(1, SliceRange::new(1, 5)))
        }
    };

    tensor.map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "parallel")]
    use super::sweep_sum_to;
    use super::{STEPS, UNDERSIZED_STEPS, bound_of, cotangent_values};
    use crate::correctness::oracle::bound::bound_ratio;
    use crate::correctness::oracle::run_invariance;
    use crate::correctness::oracle::types::OracleStatus;
    use crate::fixture::{
        Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe,
    };
    use crate::worker::{
        BackendKind, CaseRequest, IsolatedWorker, WorkerConfiguration, WorkerOutcome, WorkerRole,
        WorkerSettings,
    };
    fn candidate_binary() -> std::path::PathBuf {
        let mut path = std::env::current_exe().expect("test executable");
        path.pop();
        path.pop();
        path.push("train-station-candidate");
        path
    }

    fn sum_fixture(extent: usize) -> Fixture {
        let bytes: Vec<u8> = (0..extent).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        Fixture::new(
            vec![StorageBase::new("x", vec![extent], bytes)],
            vec![FixtureTensor::new(
                "x",
                TensorLayout {
                    shape: vec![extent],
                    byte_strides: vec![4],
                    byte_offset: 0,
                },
                TensorIdentity {
                    base_id: "x".to_string(),
                    leaf_id: None,
                    view_recipe: ViewRecipe::Identity,
                },
            )],
        )
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn sum_to_is_bitwise_invariant_and_inside_the_bound() {
        let (report, status, ratio) = sweep_sum_to();

        assert_eq!(report.status(), OracleStatus::Pass, "{report:?}");
        assert!(
            report.configs_compared() >= 9,
            "{}",
            report.configs_compared()
        );
        assert_eq!(report.bitwise_mismatches(), 0);
        assert_eq!(report.ineligible(), 0);
        assert_eq!(status, OracleStatus::Pass);
        assert!(ratio <= 1.0, "{ratio}");
    }

    #[test]
    fn shrunken_assigned_team_fixture_fails_closed() {
        let small = sum_fixture(UNDERSIZED_STEPS);

        let missing =
            crate::correctness::oracle::invariance::coverage_missing("sum", &small, 4).unwrap();
        assert!(
            missing.iter().any(|name| name.contains("team")),
            "{missing:?}"
        );

        let large = sum_fixture(1 << 18);
        let required: Vec<_> =
            crate::correctness::oracle::invariance::enumerate_force_configs("sum", 4, &large)
                .unwrap()
                .into_iter()
                .filter(|config| {
                    config.available
                        && config
                            .configuration
                            .as_deref()
                            .is_some_and(|name| name.contains("team"))
                })
                .collect();
        assert!(!required.is_empty(), "large sum advertised no team");

        let config = WorkerConfiguration::new(
            WorkerRole::Candidate,
            BackendKind::Cpu,
            WorkerSettings::DEFAULT,
        )
        .unwrap();
        let mut worker = IsolatedWorker::spawn(&candidate_binary(), config).unwrap();
        worker.handshake(WorkerRole::Candidate).unwrap();

        let request = CaseRequest::new(
            "sum-shrunken-assigned",
            ("sum", "1.0.0"),
            (Vec::new(), small.encode().unwrap()),
        );

        let baseline = match worker.execute(&request).unwrap() {
            WorkerOutcome::Checked { outputs, .. } | WorkerOutcome::Outputs(outputs) => outputs,
            WorkerOutcome::Failure { message, .. } => panic!("{message}"),
            WorkerOutcome::Timed { .. } => panic!("timed"),
            WorkerOutcome::Completed { .. } => panic!("unexpected lifecycle proof"),
        };

        let legal = run_invariance(&mut worker, &baseline, &request, "sum", 4, None).unwrap();
        assert_eq!(legal.ineligible(), 0, "boundary fixture: {legal:?}");

        let report = crate::correctness::oracle::invariance::run_with_configs(
            &mut worker,
            &baseline,
            &request,
            required,
            None,
        )
        .unwrap();

        assert!(report.ineligible() >= 1, "{report:?}");
        assert_eq!(report.status(), OracleStatus::Fail, "{report:?}");
        assert_eq!(report.hardware_deferred(), 0, "{report:?}");

        let reason = report.reason().expect("ineligible reason");
        assert!(
            reason.contains("ineligible") && reason.contains("team"),
            "{reason}"
        );
    }

    #[test]
    fn dropped_contribution_fails_the_bound_and_one_ulp_does_not() {
        let values = cotangent_values(STEPS);
        let bits = super::grad_bits(
            Some(("serial-reduction-tree", 1)),
            super::Cotangent::Packed,
            STEPS,
            &values,
        )
        .expect("serial");
        let (status, _) = bound_of(STEPS, &values, &bits);
        assert_eq!(status, OracleStatus::Pass);

        let mut dropped = bits.iter().copied().map(f32::from_bits).collect::<Vec<_>>();
        dropped[0] = 0.0;

        let mut oracles = Vec::new();
        let mut abs_sums = Vec::new();
        let mut depths = Vec::new();
        let mut uncertainties = Vec::new();

        for destination in 0..4 {
            let mut total = 0.0f64;
            let mut abs_sum = 0.0f64;

            for step in 0..STEPS {
                let value = values[step * 4 + destination] as f64;
                total += value;
                abs_sum += value.abs();
            }

            oracles.push(total);
            abs_sums.push(abs_sum);
            depths.push(train_station::canonical_sum_depth(STEPS));
            uncertainties.push(0.0);
        }

        let (failed, _) =
            super::score_bound_ratios(&dropped, &oracles, &uncertainties, &abs_sums, &depths);
        assert_eq!(failed, OracleStatus::Fail);

        let nudged = f32::from_bits(bits[0].wrapping_add(1));
        let (ulp_status, _) = bound_ratio(nudged as f64, oracles[0], 0.0, abs_sums[0], depths[0]);
        assert_ne!(ulp_status, OracleStatus::Fail);
    }

    #[test]
    fn ineligible_team_is_not_a_pass() {
        let error = super::tiny_team4().expect_err("one block");
        assert!(error.contains("ineligible"), "{error}");
    }
}
