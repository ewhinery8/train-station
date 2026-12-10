//! Workload packet budgets fixed from native-only F32/F64 runs before candidate observation.

use std::path::{Path, PathBuf};

use super::census::digest;
use super::frozen::LIMITS;
use super::launch::Launcher;
use super::{invalid, io_error};
use crate::ValidationError;
use crate::contract::GraphWords;
use crate::ml_workload::budget::{
    A_PRIORI_C, Packs, chosen_factor, conditioning_ratio, judge, needed_factor,
};
use crate::ml_workload::{Precision, Request, Scope, Segment, Workload};
use crate::worker::stages::StageSet;
use crate::worker::{
    CaseRequest, EncodedTensor, GradSlot, MessageKind, PublicationRole, TimingScope, TimingTicket,
    WorkerOutcome, decode_frame_with, file_sha256,
};

const HEADER: &str = "stage\tprecision\trequest_sha256\toutcome_sha256\tnative_sha256\tpid\tcode";

struct StageOracle {
    layout: Vec<Segment>,
    inputs: Vec<(u32, Vec<u64>)>,
    reference: Vec<f32>,
    shadow: Vec<f64>,
}

pub(super) struct PreparedOracle {
    ticket: TimingTicket,
    stages: Vec<StageOracle>,
}

impl PreparedOracle {
    /// Establishes data admissibility and the fixed C=8 budget before candidate execution.
    pub(super) fn capture(
        native: &Path,
        request: &CaseRequest,
        directory: &Path,
    ) -> Result<Option<Self>, ValidationError> {
        Self::prepare(native, request, (directory, false))
    }

    /// Verifies existing native-only evidence without launching workers or recalibrating it.
    pub(super) fn replay(
        native: &Path,
        request: &CaseRequest,
        directory: &Path,
    ) -> Result<Option<Self>, ValidationError> {
        Self::prepare(native, request, (directory, true))
    }

    fn prepare(
        native: &Path,
        request: &CaseRequest,
        (directory, replay): (&Path, bool),
    ) -> Result<Option<Self>, ValidationError> {
        if request.operation_name() != "graph_probe"
            || request.attributes().get(..4) != Some(19u32.to_le_bytes().as_slice())
        {
            return Ok(None);
        }

        let ticket = request
            .timing()
            .ok_or_else(|| invalid("workload oracle requires an immutable stage ticket"))?;

        if !matches!(
            ticket.scope(),
            TimingScope::ForwardCold | TimingScope::ForwardWarm
        ) || ticket.tracking() != 0
            || request.seed().is_some()
        {
            return Err(invalid(
                "workload packet requires an outer forward lifecycle without a cotangent",
            ));
        }

        let stage_set = StageSet::decode(request.fixture(), ticket, LIMITS)?;
        stage_set.validate_request(request)?;
        bind_sources(directory, replay)?;

        let artifact = file_sha256(native)?;
        let manifest_path = directory.join("workload-oracle.tsv");
        let recorded = if replay {
            Some(std::fs::read_to_string(&manifest_path).map_err(io_error)?)
        } else {
            None
        };
        let mut lines = recorded.as_ref().map(|text| text.lines());

        if let Some(lines) = &mut lines
            && lines.next() != Some(HEADER)
        {
            return Err(invalid("workload oracle manifest header differs"));
        }

        let mut manifest = format!("{HEADER}\n");
        let mut stages = Vec::new();
        let mut calibration =
            String::from("stage\tneeded_factor\tchosen_factor\tconditioning_ratio\tcells\n");

        for (ordinal, stage) in stage_set.stages().iter().enumerate() {
            if stage.seed().is_some() {
                return Err(invalid("workload oracle cannot replace an outer cotangent"));
            }

            let (mut spec, scope) = match Request::decode(&GraphWords::decode(stage.attributes())?)?
            {
                Request::Run(spec) => (spec, Scope::Update),
                Request::Scoped(spec, scope) => (spec, scope),
                Request::Ping => return Err(invalid("workload ping is not a numerical packet")),
            };

            if spec.precision != Precision::F32 {
                return Err(invalid(
                    "workload candidate stage must use its original F32 specification",
                ));
            }

            let layout: Vec<_> = spec
                .layout()
                .into_iter()
                .filter(|segment| scope.includes(segment.group))
                .collect();
            let count = layout.iter().map(|segment| segment.len).sum::<usize>();

            let epsilon = match &spec.workload {
                Workload::Mlp(body) => Some(f64::from(body.settings.epsilon())),
                Workload::Transformer(body) => Some(f64::from(body.settings.epsilon)),
                _ => None,
            };
            let mut values = Vec::new();
            for (precision, width) in [(Precision::F32, 4), (Precision::F64Shadow, 8)] {
                spec.precision = precision;
                let name = if width == 4 { "f32" } else { "f64" };

                // The native workload owner widens F32 fixture values exactly for its F64
                // shadow. Labels, masks, views and storage identities remain the same input.
                let source = CaseRequest::new(
                    format!("{}-oracle-stage{ordinal}-{name}", request.case_id()),
                    (request.operation_name(), request.semantic_version()),
                    (
                        crate::ml_workload::words_to_bytes(&spec.to_scoped_words(scope)?),
                        stage.inputs().encode_with(LIMITS)?,
                    ),
                );

                let paths = Paths::new(directory, (ordinal, name));
                let frame = source.encode(LIMITS)?;

                let (outcome, exit) = if let Some(lines) = &mut lines {
                    let line = lines
                        .next()
                        .ok_or_else(|| invalid("workload oracle receipt is missing"))?;
                    let fields = line.split('\t').collect::<Vec<_>>();

                    if fields.len() != 7
                        || fields[0] != ordinal.to_string()
                        || fields[1] != name
                        || fields[2] != digest(&frame)
                        || fields[4] != artifact
                        || fields[5].parse::<u32>().ok().is_none_or(|pid| pid == 0)
                        || fields[6] != "0"
                        || std::fs::read(&paths.request).map_err(io_error)? != frame
                        || file_sha256(&paths.outcome)? != fields[3]
                    {
                        return Err(invalid(
                            "workload oracle source, artifact, request or exit identity differs",
                        ));
                    }

                    let raw = crate::report::bundle::read_bounded(
                        &paths.outcome,
                        LIMITS.max_frame() as u64,
                    )?;

                    (decode_outcome(&raw, &source)?, line.to_owned())
                } else {
                    std::fs::write(&paths.request, &frame).map_err(io_error)?;
                    let launcher = Launcher::Native(native);
                    let mut worker = launcher.spawn()?;
                    worker.handshake(launcher.role())?;
                    let outcome = worker.execute(&source)?;

                    if cfg!(target_os = "linux") {
                        let maps = worker.loader_maps()?;
                        if !maps.contains("libtorch_cpu") {
                            return Err(invalid("workload oracle did not load native LibTorch"));
                        }
                        std::fs::write(&paths.maps, maps).map_err(io_error)?;
                    }

                    let completed = worker.finish()?;
                    if completed.stderr_truncated() {
                        return Err(invalid("workload oracle stderr was truncated"));
                    }
                    std::fs::write(&paths.stderr, completed.stderr()).map_err(io_error)?;

                    let raw = outcome.encode(source.case_id(), LIMITS)?;
                    std::fs::write(&paths.outcome, &raw).map_err(io_error)?;

                    let line = format!(
                        "{ordinal}\t{name}\t{}\t{}\t{artifact}\t{}\t{}",
                        digest(&frame),
                        digest(&raw),
                        completed.pid(),
                        completed.code()
                    );

                    (decode_outcome(&raw, &source)?, line)
                };

                manifest.push_str(&exit);
                manifest.push('\n');
                values.push(packet(outcome, count, width)?);
            }

            let reference = values[0]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect::<Vec<_>>();
            let shadow = values[1]
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| f64::from_le_bytes(*bytes))
                .collect::<Vec<_>>();

            let conditioning = if let Some(epsilon) = epsilon {
                conditioning_ratio(&layout, &shadow, epsilon).map_err(|message| {
                    invalid(&format!(
                        "workload fixture is not admissible before candidate observation: {message}"
                    ))
                })?
            } else {
                f64::INFINITY
            };

            let needed = needed_factor(&layout, &reference, &shadow).ok_or_else(|| {
                invalid("native workload calibration disagrees in an exact group")
            })?;

            if chosen_factor(needed) > A_PRIORI_C {
                return Err(invalid(&format!(
                    "native workload calibration needs C={} above fixed C={A_PRIORI_C}",
                    chosen_factor(needed)
                )));
            }

            let reference_verdict = judge(
                &layout,
                Packs {
                    candidate: &reference,
                    reference: &reference,
                    shadow: &shadow,
                },
                A_PRIORI_C,
            );

            if reference_verdict.reference_failures() != 0 {
                return Err(invalid("native workload fails its fixed shadow budget"));
            }

            calibration.push_str(&format!(
                "{ordinal}\t{needed}\t{}\t{conditioning}\t{}\n",
                chosen_factor(needed),
                reference_verdict.cells.len()
            ));

            stages.push(StageOracle {
                layout,
                inputs: stage
                    .inputs()
                    .tensors()
                    .iter()
                    .map(|input| {
                        let base = stage
                            .inputs()
                            .bases()
                            .iter()
                            .find(|base| base.id() == input.base_id())
                            .expect("fixture validated its storage identity");
                        Ok((
                            input_dtype(base.dtype())?,
                            input.shape().iter().map(|&value| value as u64).collect(),
                        ))
                    })
                    .collect::<Result<_, ValidationError>>()?,
                reference,
                shadow,
            });
        }

        if let Some(lines) = &mut lines {
            if lines.next().is_some() {
                return Err(invalid("workload oracle has trailing receipts"));
            }
        } else {
            std::fs::write(manifest_path, manifest).map_err(io_error)?;
        }

        let calibration_path = directory.join("workload-oracle-calibration.tsv");
        if replay {
            if std::fs::read_to_string(calibration_path).map_err(io_error)? != calibration {
                return Err(invalid(
                    "workload oracle calibration or conditioning record differs",
                ));
            }
        } else {
            std::fs::write(calibration_path, calibration).map_err(io_error)?;
        }

        Ok(Some(Self { ticket, stages }))
    }

    pub(super) fn check(&self, outcome: &WorkerOutcome) -> Result<usize, ValidationError> {
        let WorkerOutcome::Completed {
            facts,
            publications,
            ..
        } = outcome
        else {
            return Err(invalid(
                "workload oracle requires an actual completed lifecycle",
            ));
        };

        facts.verify(self.ticket)?;
        facts.verify_publications(publications)?;

        let mut checked = 0;
        for (ordinal, stage) in self.stages.iter().enumerate() {
            let outputs: Vec<_> = facts
                .slots()
                .iter()
                .filter(|slot| {
                    slot.stage() as usize == ordinal && slot.role() == PublicationRole::Output
                })
                .collect();
            let gradients: Vec<_> = facts
                .slots()
                .iter()
                .filter(|slot| {
                    slot.stage() as usize == ordinal
                        && slot.role() == PublicationRole::InputGradient
                })
                .collect();

            if outputs.len() != 1
                || outputs[0].ordinal() != 0
                || outputs[0].dtype() != 1
                || outputs[0].device() != "cpu"
                || outputs[0].shape() != [stage.reference.len() as u64]
                || gradients.len() != stage.inputs.len()
            {
                return Err(invalid("workload stage output/gradient metadata differs"));
            }

            for (index, (slot, (dtype, shape))) in gradients.iter().zip(&stage.inputs).enumerate() {
                if slot.ordinal() as usize != index
                    || slot.payload().is_some()
                    || slot.dtype() != *dtype
                    || slot.device() != "cpu"
                    || slot.shape() != shape.as_slice()
                {
                    return Err(invalid(
                        "workload external gradient must be explicitly absent with exact metadata",
                    ));
                }
            }

            let index = outputs[0]
                .payload()
                .ok_or_else(|| invalid("workload packet was absent"))?
                as usize;
            let value = publications
                .get(index)
                .ok_or_else(|| invalid("workload packet payload was missing"))?;
            let actual = value.bytes().as_chunks::<4>();

            if !actual.1.is_empty() || actual.0.len() != stage.reference.len() {
                return Err(invalid(
                    "workload packet length differs from the frozen layout",
                ));
            }

            let candidate = actual
                .0
                .iter()
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect::<Vec<_>>();

            let verdict = judge(
                &stage.layout,
                Packs {
                    candidate: &candidate,
                    reference: &stage.reference,
                    shadow: &stage.shadow,
                },
                A_PRIORI_C,
            );

            if verdict.parity_failures() != 0
                || verdict.candidate_failures() != 0
                || verdict.reference_failures() != 0
            {
                return Err(invalid(&format!(
                    "workload packet fails fixed C8 oracle: parity={}, candidate={}, reference={}",
                    verdict.parity_failures(),
                    verdict.candidate_failures(),
                    verdict.reference_failures()
                )));
            }

            checked += verdict.cells.len();
        }

        if facts
            .slots()
            .iter()
            .any(|slot| slot.stage() as usize >= self.stages.len())
        {
            return Err(invalid("workload packet published an undeclared stage"));
        }

        Ok(checked)
    }
}

struct Paths {
    request: PathBuf,
    outcome: PathBuf,
    maps: PathBuf,
    stderr: PathBuf,
}

impl Paths {
    fn new(directory: &Path, (stage, precision): (usize, &str)) -> Self {
        let prefix = format!("workload-oracle-stage{stage}-{precision}");
        Self {
            request: directory.join(format!("{prefix}.request.bin")),
            outcome: directory.join(format!("{prefix}.outcome.bin")),
            maps: directory.join(format!("{prefix}.maps.txt")),
            stderr: directory.join(format!("{prefix}.stderr.txt")),
        }
    }
}

fn decode_outcome(raw: &[u8], request: &CaseRequest) -> Result<WorkerOutcome, ValidationError> {
    let (kind, payload) = decode_frame_with(raw, LIMITS)?;

    if kind != MessageKind::Reply {
        return Err(invalid("workload oracle native outcome is not a reply"));
    }

    let (case_id, outcome) = WorkerOutcome::decode(payload, LIMITS)?;
    if case_id != request.case_id() {
        return Err(invalid("workload oracle native case identity differs"));
    }

    Ok(outcome)
}

fn packet(outcome: WorkerOutcome, count: usize, width: usize) -> Result<Vec<u8>, ValidationError> {
    let outputs: Vec<EncodedTensor> = match outcome {
        WorkerOutcome::Outputs(outputs) => outputs,
        WorkerOutcome::Checked { outputs, grads, .. }
            if grads
                .iter()
                .all(|gradient| matches!(gradient, GradSlot::Unused)) =>
        {
            outputs
        }
        _ => {
            return Err(invalid(
                "workload oracle native result is not a completed forward packet",
            ));
        }
    };

    let [output] = outputs.as_slice() else {
        return Err(invalid("workload oracle native output count differs"));
    };

    if output.shape() != [count as u64] || output.bytes().len() != count * width {
        return Err(invalid("workload oracle native packet metadata differs"));
    }

    Ok(output.bytes().to_vec())
}

fn bind_sources(directory: &Path, replay: bool) -> Result<(), ValidationError> {
    let root = crate::support_ledger::workspace_root();
    let mut paths = vec![
        root.join("crates/train-station-validation/src/benchmark/preflight/workload_oracle.rs"),
    ];
    let mut pending = vec![root.join("crates/train-station-validation/src/ml_workload")];

    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(directory).map_err(io_error)? {
            let path = entry.map_err(io_error)?.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                paths.push(path);
            }
        }
    }

    paths.sort();
    let mut identities = String::from("source\tsha256\n");
    for path in paths {
        identities.push_str(&format!(
            "{}\t{}\n",
            path.strip_prefix(&root)
                .expect("source is under the workspace")
                .display(),
            file_sha256(&path)?
        ));
    }

    let path = directory.join("workload-oracle-sources.tsv");
    if replay {
        if std::fs::read_to_string(path).map_err(io_error)? != identities {
            return Err(invalid("workload oracle source identities differ"));
        }
    } else {
        std::fs::write(path, identities).map_err(io_error)?;
    }

    Ok(())
}

fn input_dtype(name: &str) -> Result<u32, ValidationError> {
    match name {
        "f32" => Ok(1),
        "i64" => Ok(3),
        "bool" => Ok(2),
        _ => Err(invalid("workload fixture input dtype differs")),
    }
}
