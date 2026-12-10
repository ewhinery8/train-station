//! Exports the native-conditioned workload fixtures for the work and retention lifecycles.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use train_station_validation::ml_workload::{
    Precision, Scope, Workload, WorkloadSpec, words_to_bytes,
};
use train_station_validation::worker::{
    CaseRequest, IsolatedWorker, ProtocolLimits, TimingScope, TimingTicket,
};

use super::common::selection_rows::{Case, Expect, run};
use super::{LIMITS, Prepared, values32, values64};

pub(super) const HEADER: &str = "definition_id\trow\tkind\tseed\tworkers\tscope\treset\tlifecycle\tframe\tsha256\treference_f32\treference_f32_sha256\treference_f64_shadow\treference_f64_shadow_sha256";

pub(super) struct Export {
    output: PathBuf,
    manifest: String,
    rows: BTreeSet<&'static str>,
    requests: usize,
}

impl Export {
    pub(super) fn new(output: &Path) -> Self {
        Self {
            output: output.to_path_buf(),
            manifest: format!("{HEADER}\n"),
            rows: BTreeSet::new(),
            requests: 0,
        }
    }

    pub(super) fn append(&mut self, reference: &mut IsolatedWorker, prepared: &Prepared) {
        if !selected(prepared.row.name) {
            return;
        }

        self.rows.insert(prepared.row.name);
        let is_mlp = matches!(prepared.row.spec.workload, Workload::Mlp(_));
        let controls = if is_mlp {
            &[false, true][..]
        } else {
            &[false][..]
        };

        for &accumulate in controls {
            let mut spec = prepared.row.spec.clone();
            if let Workload::Mlp(mlp) = &mut spec.workload {
                mlp.skip_zero_grad = accumulate;
            }

            let scopes = if is_mlp && !accumulate {
                &[Scope::Update, Scope::Forward, Scope::ForwardBackward][..]
            } else {
                &[Scope::Update][..]
            };

            for &scope in scopes {
                let label = match scope {
                    Scope::Update => "update",
                    Scope::Forward => "forward",
                    Scope::ForwardBackward => "forward-backward",
                };
                let reset = if accumulate { "accumulate" } else { "clear" };
                let stem = format!("lifecycle-{}-{label}-{reset}", prepared.row.name);

                let (single, shadow) = references(reference, prepared, (&spec, scope));
                let reference32 = format!("{stem}-reference-f32.bin");
                let reference64 = format!("{stem}-reference-f64-shadow.bin");

                std::fs::write(self.output.join(&reference32), single).unwrap();
                std::fs::write(self.output.join(&reference64), shadow).unwrap();

                let hash32 = super::export::file_hash(&self.output.join(&reference32));
                let hash64 = super::export::file_hash(&self.output.join(&reference64));

                let lifecycles = if scope == Scope::Update {
                    &["forward-cold", "forward-warm", "memory-v1"][..]
                } else {
                    &["forward-cold", "forward-warm"][..]
                };

                for lifecycle in lifecycles {
                    for workers in [1, 4] {
                        let case_id = format!(
                            "workload-package-D-{}-{label}-{reset}-{lifecycle}-seed{}-w{workers}",
                            prepared.row.name, prepared.seed
                        );

                        let ticket = TimingTicket::new(
                            if *lifecycle == "forward-cold" {
                                TimingScope::ForwardCold
                            } else {
                                TimingScope::ForwardWarm
                            },
                            if *lifecycle == "memory-v1" { 128 } else { 4 },
                            workers,
                        )
                        .with_tracking(0)
                        .with_warmup(8);

                        let request = CaseRequest::new(
                            &case_id,
                            ("graph_probe", "1.0.0"),
                            (
                                words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
                                prepared.data.timing_fixture().encode().unwrap(),
                            ),
                        )
                        .with_timing(ticket);

                        let bytes = request
                            .encode(ProtocolLimits::scaled(512 * 1024 * 1024))
                            .unwrap();
                        let frame = format!("{case_id}.bin");
                        std::fs::write(self.output.join(&frame), &bytes).unwrap();

                        self.manifest.push_str(&format!("workload-package-D\t{}\t{:?}\t{}\t{workers}\t{label}\t{reset}\t{lifecycle}\t{frame}\t{}\t{reference32}\t{hash32}\t{reference64}\t{hash64}\n", prepared.row.name, prepared.row.kind(), prepared.seed, super::export::hash(&bytes)));
                        self.requests += 1;
                    }
                }
            }
        }
    }

    pub(super) fn finish(self) {
        std::fs::write(self.output.join("lifecycle-requests.tsv"), self.manifest).unwrap();
        std::fs::write(self.output.join("lifecycle-summary.tsv"), format!(
            "format\tb3-package-d-export-v1\nfrozen_rows\t19\nselected_rows\t{}\nrequests\t{}\nmemory_lifecycle\twarmup8;calls128;baseline-rss;repeat40;growth-cap8388608\n",
            self.rows.len(), self.requests,
        )).unwrap();
    }
}

fn references(
    reference: &mut IsolatedWorker,
    prepared: &Prepared,
    (spec, scope): (&WorkloadSpec, Scope),
) -> (Vec<u8>, Vec<u8>) {
    let execute = |reference: &mut IsolatedWorker, spec: &WorkloadSpec| {
        run(
            reference,
            &Case {
                name: prepared.row.name,
                operation: "graph_probe",
                attributes: words_to_bytes(&spec.to_scoped_words(scope).unwrap()),
                inputs: prepared.data.inputs(),
                seed: None,
                expect: Expect::Values,
            },
            LIMITS,
        )
    };

    let single = values32(execute(reference, spec), spec.scope_len(scope));

    let mut shadow_spec = spec.clone();
    shadow_spec.precision = Precision::F64Shadow;
    let shadow = values64(execute(reference, &shadow_spec), spec.scope_len(scope));

    (
        single.into_iter().flat_map(f32::to_le_bytes).collect(),
        shadow.into_iter().flat_map(f64::to_le_bytes).collect(),
    )
}

pub(super) fn selected(name: &str) -> bool {
    matches!(name, "mlp_gelu" | "mlp_accumulate_unequal")
        || name.starts_with("cnn_")
        || name.starts_with("transformer_")
}

#[test]
fn lifecycle_export_freezes_nineteen_rows_and_only_the_supported_shorter_scopes() {
    let panel: Vec<_> = super::rows::rows()
        .into_iter()
        .filter(|row| selected(row.name))
        .collect();
    assert_eq!(panel.len(), 19);
    assert_eq!(
        panel
            .iter()
            .filter(|row| matches!(row.spec.workload, Workload::Mlp(_)))
            .count(),
        2
    );
    assert!(panel.iter().all(|row| row.spec.steps == 4));
}
