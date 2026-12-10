//! W03 fixture controls and an explicit native-only recipe-selection export.

pub(super) mod proof;

use std::io::Write;
use std::path::{Path, PathBuf};

use crate::benchmark::preflight::census::digest;
use crate::benchmark::preflight::frozen::{LIMITS, values_fixture};
use crate::benchmark::preflight::launch::Launcher;
use crate::benchmark::preflight::ppo::{VALUE_DIVISOR, fixture, specification};
use crate::correctness::oracle::F32_UNIT_ROUNDOFF;
use crate::ml_workload::budget::{conditioning_ratio, scales};
use crate::ml_workload::{
    Group, Precision, Scope, Segment, Workload, WorkloadSpec, words_to_bytes,
};
use crate::worker::{CaseRequest, GradSlot, IsolatedWorker, WorkerOutcome, file_sha256};

#[test]
fn ppo64_definition_binds_four_update_batches_without_changing_microbatch_semantics() {
    let fixed = specification(false);
    let changing = specification(true);
    assert_eq!(fixed.steps, 4);
    let Workload::Mlp(mlp) = changing.workload.clone() else {
        unreachable!()
    };
    assert!(mlp.batches.is_empty());
    assert_eq!(mlp.update_batches, [64, 32, 64, 1]);
    let inputs = changing.input_specs();
    assert_eq!(inputs.len(), 12);
    for (step, batch) in [64, 32, 64, 1].into_iter().enumerate() {
        assert_eq!(inputs[4 + 2 * step].shape, [batch, 64]);
        assert_eq!(inputs[5 + 2 * step].shape, [batch, 64]);
    }
    for scope in [Scope::Forward, Scope::ForwardBackward, Scope::Update] {
        assert!(changing.to_scoped_words(scope).is_ok());
    }
}

#[test]
fn ppo64_recipe_changes_only_literal_values_and_preserves_the_incumbent_fixture() {
    for changing in [false, true] {
        let shapes: Vec<_> = specification(changing)
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect();
        for tracking in [0, 31] {
            let incumbent = values_fixture(&shapes, ("f32", tracking), false);
            assert_eq!(
                fixture(&shapes, tracking, (101, 1024)),
                incumbent,
                "the common B5 fixture must remain byte-identical"
            );
            let changed = fixture(&shapes, tracking, (102, 1025));
            assert_eq!(changed.tensors(), incumbent.tensors());
            for (ordinal, base) in changed.bases().iter().enumerate() {
                assert_eq!(base.dtype(), "f32");
                let expected: Vec<_> = (0..shapes[ordinal].iter().product())
                    .flat_map(|index| {
                        let value =
                            (((17 * index + 13 * ordinal + 102) % 251) as f64 - 125.0) / 1025.0;
                        (value as f32).to_le_bytes()
                    })
                    .collect();
                assert_eq!(base.bytes(), expected);
            }
        }
    }
}

#[test]
fn ppo64_conditioning_checks_each_update_and_keeps_group_offsets() {
    let mut layout = Vec::new();
    let mut shadow = Vec::new();
    for step in 0..4 {
        for (group, values) in [(Group::Loss, [100.0, 100.0]), (Group::Gradient, [1.0, 1.0])] {
            layout.push(Segment {
                name: format!("{group:?}"),
                step,
                group,
                len: 2,
                depth: 1,
            });
            shadow.extend(values);
        }
    }
    let (ratios, admissible) = step_conditioning(&layout, &shadow);
    assert!(admissible);
    assert!(ratios.iter().all(|ratio| *ratio > 1024.0));
    shadow[7] = 1e-8;
    let (ratios, admissible) = step_conditioning(&layout, &shadow);
    assert!(!admissible);
    assert!(ratios[1] < 1024.0);
    assert!(ratios[0] > 1024.0 && ratios[2] > 1024.0 && ratios[3] > 1024.0);
}

#[test]
#[ignore = "requires a source-matched native worker; exports selection evidence without candidate or timing"]
fn export_ppo64_recipe_selection_from_native_only_conditioning() {
    let required =
        |name| PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("missing {name}")));
    let native = required("FR_NATIVE_WORKER");
    let directory = required("TMPDIR").join(format!("b3c-native-selection-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    freeze_sources(&directory);
    let mut trials = std::fs::File::create(directory.join("conditioning.tsv")).unwrap();
    writeln!(
        trials,
        "seed\tdivisor\tchanging\tscope\tupdate\tratio\tadmissible"
    )
    .unwrap();
    let launcher = Launcher::Native(&native);
    let mut worker = launcher.spawn().unwrap();
    worker.handshake(launcher.role()).unwrap();
    let mut selected = None;
    // A single-knob search: preserve seed 101 and try every integer divisor in order.
    // This does not assume conditioning is monotone across optimizer trajectories.
    for divisor in 1024..=2048 {
        let mut admissible = true;
        for changing in [false, true] {
            for scope in [Scope::Update, Scope::ForwardBackward] {
                let spec = specification(changing);
                let label = format!("seed101-divisor{divisor}-changing{changing}-{scope:?}");
                let shadow =
                    native_shadow(&mut worker, (&spec, scope), (&directory, &label, divisor));
                let layout: Vec<_> = spec
                    .layout()
                    .into_iter()
                    .filter(|segment| scope.includes(segment.group))
                    .collect();
                let (ratios, passes) = step_conditioning(&layout, &shadow);
                admissible &= passes;
                for (step, ratio) in ratios.into_iter().enumerate() {
                    writeln!(
                        trials,
                        "101\t{divisor}\t{changing}\t{scope:?}\t{step}\t{ratio:.17}\t{}",
                        ratio >= 1024.0
                    )
                    .unwrap();
                }
            }
        }
        trials.flush().unwrap();
        if admissible {
            selected = Some(divisor);
            break;
        }
    }
    finish_native(worker, &native, &directory);
    let divisor = selected.expect("no admissible divisor through 2048; no amendment selected");
    std::fs::write(
        directory.join("selected.tsv"),
        format!("seed\tdivisor\n101\t{divisor}\n"),
    )
    .unwrap();
    // Export exact all-role inputs as well as the shadow packets, without launching
    // either F32 engine. The verifier freezes the selected constants before parity.
    for changing in [false, true] {
        let shapes: Vec<_> = specification(changing)
            .input_specs()
            .into_iter()
            .map(|input| input.shape)
            .collect();
        let bytes = fixture(&shapes, 0, (101, divisor))
            .encode_with(LIMITS)
            .unwrap();
        std::fs::write(
            directory.join(format!("selected-changing{changing}.tsfx")),
            bytes,
        )
        .unwrap();
    }
}

#[test]
#[ignore = "requires a source-matched native worker; checks the frozen recipe without candidate observation"]
fn ppo64_frozen_recipe_clears_native_conditioning_for_every_scalar_case() {
    let native = PathBuf::from(std::env::var_os("FR_NATIVE_WORKER").expect("FR_NATIVE_WORKER"));
    let directory = std::env::temp_dir().join(format!("b3c-native-frozen-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    freeze_sources(&directory);
    let launcher = Launcher::Native(&native);
    let mut worker = launcher.spawn().unwrap();
    worker.handshake(launcher.role()).unwrap();
    let mut admissible = true;
    let mut record = String::from("changing\tscope\tupdate\tratio\n");
    for changing in [false, true] {
        for scope in [Scope::Update, Scope::ForwardBackward] {
            let spec = specification(changing);
            let label = format!("frozen-changing{changing}-{scope:?}");
            let shadow = native_shadow(
                &mut worker,
                (&spec, scope),
                (&directory, &label, VALUE_DIVISOR),
            );
            let layout: Vec<_> = spec
                .layout()
                .into_iter()
                .filter(|segment| scope.includes(segment.group))
                .collect();
            let (ratios, passes) = step_conditioning(&layout, &shadow);
            admissible &= passes;
            for (step, ratio) in ratios.into_iter().enumerate() {
                record.push_str(&format!("{changing}\t{scope:?}\t{step}\t{ratio:.17}\n"));
            }
        }
    }
    std::fs::write(directory.join("conditioning.tsv"), record).unwrap();
    finish_native(worker, &native, &directory);
    assert!(
        admissible,
        "frozen W03 recipe fails native-only conditioning; see {}",
        directory.display()
    );
}

fn finish_native(worker: IsolatedWorker, native: &Path, directory: &Path) {
    if cfg!(target_os = "linux") {
        let maps = worker.loader_maps().unwrap();
        assert!(maps.contains("libtorch_cpu"));
        std::fs::write(directory.join("native-maps.txt"), maps).unwrap();
    }
    let exit = worker.finish().unwrap();
    assert_eq!(exit.code(), 0);
    assert!(!exit.stderr_truncated());
    std::fs::write(directory.join("native-stderr.txt"), exit.stderr()).unwrap();
    std::fs::write(
        directory.join("native-exit.tsv"),
        format!(
            "pid\tcode\tworker_sha256\n{}\t{}\t{}\n",
            exit.pid(),
            exit.code(),
            file_sha256(native).unwrap()
        ),
    )
    .unwrap();
}

fn freeze_sources(directory: &Path) {
    let root = crate::support_ledger::workspace_root();
    let mut paths = Vec::new();
    for source in [
        "ppo.rs",
        "ppo/tests.rs",
        "ppo/proof_tests.rs",
        "frozen.rs",
        "launch.rs",
    ] {
        paths.push(
            root.join("crates/train-station-validation/src/benchmark/preflight")
                .join(source),
        );
    }
    let mut pending = vec![
        root.join("crates/train-station-validation/src/ml_workload"),
        root.join("crates/train-station-validation/native"),
    ];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                paths.push(path);
            }
        }
    }
    paths.sort();
    let mut manifest = String::from("source\tsha256\n");
    for path in paths {
        manifest.push_str(&format!(
            "{}\t{}\n",
            path.strip_prefix(&root).unwrap().display(),
            file_sha256(&path).unwrap()
        ));
    }
    std::fs::write(directory.join("sources.tsv"), manifest).unwrap();
}

fn native_shadow(
    worker: &mut IsolatedWorker,
    (spec, scope): (&WorkloadSpec, Scope),
    (directory, label, divisor): (&Path, &str, usize),
) -> Vec<f64> {
    let shapes: Vec<_> = spec
        .input_specs()
        .into_iter()
        .map(|input| input.shape)
        .collect();
    let mut shadow_spec = spec.clone();
    shadow_spec.precision = Precision::F64Shadow;
    let request = CaseRequest::new(
        label,
        ("graph_probe", "1.0.0"),
        (
            words_to_bytes(&shadow_spec.to_scoped_words(scope).unwrap()),
            fixture(&shapes, 0, (101, divisor))
                .encode_with(LIMITS)
                .unwrap(),
        ),
    );
    let frame = request.encode(LIMITS).unwrap();
    std::fs::write(directory.join(format!("{label}.request.bin")), &frame).unwrap();
    let outcome = worker.execute(&request).unwrap();
    let raw = outcome.encode(request.case_id(), LIMITS).unwrap();
    std::fs::write(directory.join(format!("{label}.outcome.bin")), &raw).unwrap();
    std::fs::write(
        directory.join(format!("{label}.sha256")),
        format!("{}  request\n{}  outcome\n", digest(&frame), digest(&raw)),
    )
    .unwrap();
    let outputs = match outcome {
        WorkerOutcome::Outputs(outputs) => outputs,
        WorkerOutcome::Checked { outputs, grads, .. }
            if grads
                .iter()
                .all(|gradient| matches!(gradient, GradSlot::Unused)) =>
        {
            outputs
        }
        other => panic!("native-only shadow did not complete: {other:?}"),
    };
    let [output] = outputs.as_slice() else {
        panic!("native-only shadow requires one packed output")
    };
    let count: usize = spec
        .layout()
        .iter()
        .filter(|segment| scope.includes(segment.group))
        .map(|segment| segment.len)
        .sum();
    assert_eq!(output.shape(), [count as u64]);
    assert_eq!(output.bytes().len(), count * 8);
    output
        .bytes()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|bytes| f64::from_le_bytes(*bytes))
        .collect()
}

fn step_conditioning(layout: &[Segment], shadow: &[f64]) -> ([f64; 4], bool) {
    assert_eq!(
        layout.iter().map(|segment| segment.len).sum::<usize>(),
        shadow.len()
    );
    assert!(shadow.iter().all(|value| value.is_finite()));
    let epsilon = f64::from(1e-6_f32);
    let scale = scales(layout, shadow);
    let mut ratios = [f64::INFINITY; 4];
    let mut offset = 0;
    for segment in layout {
        let values = &shadow[offset..offset + segment.len];
        offset += segment.len;
        if segment.group != Group::Gradient {
            continue;
        }
        let unit = F32_UNIT_ROUNDOFF * scale[&(segment.step, Group::Gradient)];
        for value in values.iter().filter(|value| **value != 0.0) {
            ratios[segment.step] = ratios[segment.step].min((value.abs() + epsilon) / unit);
        }
    }
    assert!(ratios.iter().all(|ratio| ratio.is_finite()));
    let admissible = conditioning_ratio(layout, shadow, epsilon).is_ok();
    assert_eq!(admissible, ratios.iter().all(|ratio| *ratio >= 1024.0));
    (ratios, admissible)
}
