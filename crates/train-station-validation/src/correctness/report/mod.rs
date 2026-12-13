//! Schema-valid JSONL writer for V3 correctness runs.

use std::path::PathBuf;

use super::{CheckKind, CheckStatus, ComparisonOutcome, ComparisonPolicy, CoverageCounts};
use crate::ValidationError;
use crate::correctness::artifacts::{ArtifactBinder, utc_now};
use crate::correctness::cases::SeedCase;
use crate::report::{JsonRecord, JsonValue, RecordHeader, RecordKind};
use crate::worker::PathId;

pub struct ReportProvenance {
    pub profile_id: String,
    pub candidate: PathBuf,
    pub reference: Option<PathBuf>,
    pub oracle_complete: bool,
}

pub struct ReportWriter {
    run_id: String,
    provenance: ReportProvenance,
    artifacts: ArtifactBinder,
    sequence: u64,
    file: crate::report::ReportFile,
    reconciliation: reconciliation::RunReconciliation,
}

pub struct ResultWrite<'a> {
    pub case_id: &'a str,
    pub check_id: &'a str,
    pub kind: CheckKind,
    pub status: CheckStatus,
    pub reason: Option<&'a str>,
    pub comparison: Option<&'a ComparisonOutcome>,
    pub paths: &'a [PathId],
    pub policy: ComparisonPolicy,
    pub evidence: &'a [u8],
    pub accuracy: Option<&'a super::oracle::AccuracyReport>,
    pub(crate) certified: Option<&'a super::certificates::CertifiedNativeError>,
}

impl ReportWriter {
    #[cfg(test)]
    pub fn create(
        output: PathBuf,
        run_id: String,
        provenance: ReportProvenance,
    ) -> Result<Self, ValidationError> {
        let ledger = super::shipping_ledger();
        Self::create_with_ledger(output, run_id, (provenance, ledger.rows()))
    }

    pub(super) fn create_with_ledger(
        output: PathBuf,
        run_id: String,
        (provenance, rows): (ReportProvenance, &[super::LedgerRow]),
    ) -> Result<Self, ValidationError> {
        let file = crate::report::ReportFile::create(&output)?;
        let artifacts = ArtifactBinder::new(output)?;
        let ledger = super::shipping::ledger_bytes(rows);

        artifacts.provision(
            (
                provenance.profile_id.as_str(),
                provenance.oracle_complete,
                &ledger,
            ),
            (
                provenance.candidate.as_path(),
                provenance.reference.as_deref(),
            ),
        )?;

        Ok(Self {
            run_id,
            provenance,
            artifacts,
            sequence: 0,
            file,
            reconciliation: reconciliation::RunReconciliation::default(),
        })
    }

    pub fn finish(self) -> Result<(), ValidationError> {
        self.file.finish()
    }

    pub fn write_manifest(&mut self) -> Result<(), ValidationError> {
        let payload = self.manifest_payload()?;
        self.write((RecordKind::RunManifest, "manifest-0"), payload)
    }

    pub fn write_case(&mut self, case: &SeedCase) -> Result<(), ValidationError> {
        let artifacts = self.write_case_artifacts(case)?;
        self.reconciliation
            .bind_case(&case.case_id, artifacts.bound_references())?;
        let payload = self.case_payload(case, artifacts)?;
        let record_id = format!("case-{}", self.sequence);
        self.write((RecordKind::CaseDefinition, record_id.as_str()), payload)
    }

    pub fn write_summary(
        &mut self,
        coverage: CoverageCounts,
        outcome: ((bool, bool), &str),
    ) -> Result<(), ValidationError> {
        let ((complete, accepted), reason) = outcome;
        let validated = complete && accepted && coverage.validated_supported_domain();

        let status = if validated {
            CheckStatus::Pass
        } else if coverage.failed() > 0 {
            CheckStatus::Fail
        } else if !complete {
            CheckStatus::Inconclusive
        } else {
            CheckStatus::Fail
        };

        let reason_value = if status == CheckStatus::Pass {
            JsonValue::Null
        } else {
            JsonValue::String(reason.to_string())
        };

        let reconciliation = self.reconciliation.write(&self.artifacts, coverage)?;
        let mut artifacts = vec![
            self.artifacts.existing(("ledger", "ledger.txt", "txt"))?,
            self.artifacts.existing(("doctor", "doctor.txt", "txt"))?,
            reconciliation.clone(),
        ];

        if self.provenance.reference.is_some() {
            artifacts.extend(self.artifacts.distribution_artifacts()?);
        }

        let payload = JsonValue::pairs(&[
            ("finished_at", JsonValue::String(utc_now())),
            (
                "completion",
                JsonValue::String(if complete { "complete" } else { "incomplete" }.to_string()),
            ),
            ("status", JsonValue::String(status.as_str().to_string())),
            ("reason", reason_value),
            ("parity", JsonValue::String("not_claimed".to_string())),
            (
                "coverage",
                helpers::coverage_json(coverage, reconciliation.clone())?,
            ),
            ("statistics", JsonValue::Array(vec![])),
            ("performance_comparisons", JsonValue::Array(vec![])),
            ("artifacts", JsonValue::Array(artifacts)),
        ])?;

        self.write((RecordKind::RunSummary, "summary-0"), payload)
    }

    fn manifest_payload(&self) -> Result<JsonValue, ValidationError> {
        JsonValue::pairs(&[
            ("created_at", JsonValue::String(utc_now())),
            ("design_revision", JsonValue::String("1.0.0".to_string())),
            ("protocol_version", JsonValue::String("1".to_string())),
            (
                "fixture_format_version",
                JsonValue::String("1.0.0".to_string()),
            ),
            (
                "controller",
                self.artifacts
                    .existing(("controller", "controller.txt", "txt"))?,
            ),
            ("hardware_id", JsonValue::String("local".to_string())),
            ("environment", self.environment()?),
            (
                "engines",
                JsonValue::Array(vec![
                    self.engine(("candidate", "candidate", false))?,
                    self.engine(("libtorch", "reference", true))?,
                ]),
            ),
            ("profiles", JsonValue::Array(vec![self.profile()?])),
            (
                "correctness_ledger",
                self.artifacts.existing(("ledger", "ledger.txt", "txt"))?,
            ),
            (
                "benchmark_schedule",
                self.artifacts
                    .existing(("schedule", "schedule.txt", "txt"))?,
            ),
            (
                "doctor_evidence",
                self.artifacts.existing(("doctor", "doctor.txt", "txt"))?,
            ),
            (
                "artifact_stores",
                if self.provenance.reference.is_some() {
                    JsonValue::Array(vec![self.artifacts.distribution_store()?])
                } else {
                    JsonValue::Array(vec![])
                },
            ),
            ("validation_sources", JsonValue::Array(vec![])),
        ])
    }

    fn environment(&self) -> Result<JsonValue, ValidationError> {
        JsonValue::pairs(&[
            (
                "operating_system",
                JsonValue::String(std::env::consts::OS.to_string()),
            ),
            (
                "architecture",
                JsonValue::String(std::env::consts::ARCH.to_string()),
            ),
            ("cpu", JsonValue::String(std::env::consts::ARCH.to_string())),
            (
                "devices",
                JsonValue::Array(vec![JsonValue::String("cpu".to_string())]),
            ),
            ("controls", JsonValue::object(Vec::new())?),
            (
                "details",
                self.artifacts.existing(("env", "environment.txt", "txt"))?,
            ),
        ])
    }

    fn engine(&self, spec: (&str, &str, bool)) -> Result<JsonValue, ValidationError> {
        let (id, role, reference) = spec;

        let exe = if role == "candidate" {
            "engines/candidate.txt"
        } else {
            "engines/reference.txt"
        };
        let declared = self.artifacts.root().join("engines/libtorch-build.txt");

        let mut fields = vec![
            ("engine_id", JsonValue::String(id.to_string())),
            ("role", JsonValue::String(role.to_string())),
            ("name", JsonValue::String(id.to_string())),
            (
                "version",
                JsonValue::String(if reference {
                    crate::worker::reference_provenance::recorded_field(
                        &declared,
                        "package_version",
                    )?
                } else {
                    env!("CARGO_PKG_VERSION").to_string()
                }),
            ),
            ("mode", JsonValue::String("eager".to_string())),
            ("release_build", JsonValue::Bool(!cfg!(debug_assertions))),
            (
                "source_revision",
                JsonValue::String(if reference {
                    crate::worker::reference_provenance::recorded_field(
                        &declared,
                        "source_revision",
                    )?
                } else {
                    super::artifacts::recorded_revision()
                }),
            ),
            ("executable", self.artifacts.existing((id, exe, "txt"))?),
            (
                "build_manifest",
                self.artifacts.existing(if reference {
                    ("libtorch-build", "engines/libtorch-build.txt", "txt")
                } else {
                    ("build", "build.txt", "txt")
                })?,
            ),
            (
                "capabilities",
                self.artifacts
                    .existing(("caps", "capabilities.txt", "txt"))?,
            ),
            (
                "linkage_evidence",
                self.artifacts.existing(("link", "linkage.txt", "txt"))?,
            ),
            (
                "settings",
                if reference {
                    crate::worker::reference_provenance::settings()?
                } else {
                    JsonValue::object(Vec::new())?
                },
            ),
        ];

        if reference {
            fields.push((
                "reference_distribution",
                if self.provenance.reference.is_some() {
                    self.artifacts.distribution()?
                } else {
                    self.artifacts
                        .existing(("libtorch", "engines/libtorch.txt", "txt"))?
                },
            ));
        }

        JsonValue::pairs(&fields)
    }

    fn profile(&self) -> Result<JsonValue, ValidationError> {
        JsonValue::pairs(&[
            (
                "profile_id",
                JsonValue::String(self.provenance.profile_id.clone()),
            ),
            ("math_mode", JsonValue::String("strict".to_string())),
            ("precision", JsonValue::String("f32".to_string())),
            ("gradient_mode", JsonValue::String("recorded".to_string())),
            ("threads", threads_settings()?),
            (
                "configuration",
                self.artifacts.existing(("profile", "profile.txt", "txt"))?,
            ),
            (
                "comparison_policy",
                self.artifacts
                    .existing(("compare", "comparison-policy.txt", "txt"))?,
            ),
            (
                "sampling_policy",
                self.artifacts
                    .existing(("sample", "sampling-policy.txt", "txt"))?,
            ),
            (
                "performance_policy",
                JsonValue::String("report_only".to_string()),
            ),
        ])
    }

    fn write(
        &mut self,
        header: (RecordKind, &str),
        payload: JsonValue,
    ) -> Result<(), ValidationError> {
        let (kind, record_id) = header;
        let record = JsonRecord::new(
            RecordHeader::new(&self.run_id, record_id, self.sequence),
            kind,
            payload,
        );

        self.file.append(&record)?;
        self.sequence += 1;

        Ok(())
    }
}

mod case;
mod helpers;
use helpers::threads_settings;

mod reconciliation;
mod results;
mod seed;

/// The typed cast-gradient scenario a case carries, if it is one.
fn typed_cast_gradient(
    case: &SeedCase,
) -> Option<&'static crate::correctness::cast_gradient_typed::CastGradientScenario> {
    use crate::correctness::cast_gradient_typed::{SCENARIO_PREFIX, named};

    case.scenario
        .starts_with(SCENARIO_PREFIX)
        .then(|| named(&case.scenario))
        .flatten()
}
