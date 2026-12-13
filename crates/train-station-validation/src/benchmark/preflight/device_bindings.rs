//! Frozen device requests use the real providers and the ordinary terminal proof intake.

use std::io::Write;
use std::path::Path;

use train_station::runtime::CpuThreading;

use super::census::Census;
use super::frozen::{LIMITS, seed_fixture, staged, values_fixture, words};
use super::io_error;
use crate::ValidationError;
use crate::worker::stages::{Stage, StageSet};
use crate::worker::{
    CaseRequest, CompletedFacts, EncodedTensor, PublicationRole, TimingScope, TimingTicket,
};

pub(super) fn resolve(census: &mut Census) -> Result<(), ValidationError> {
    for request in requests()? {
        census.insert(&request, "optional-cuda")?;
    }

    let total = census
        .rows
        .values()
        .filter(|row| row.aliases.contains("optional-cuda"))
        .count();
    let completed = census
        .rows
        .values()
        .filter(|row| row.aliases.contains("optional-cuda") && (row.admitted || row.completed))
        .count();

    if completed != total && !census.is_comparison() {
        census.unresolved.insert("optional-cuda".into(), format!(
            "{completed}/{total} device descriptors have real three-role recipe/capability admission or completed terminal receipts; unavailable device admission is not an inferred device-absence disposition"
        ));
    }

    Ok(())
}

pub(super) fn requests() -> Result<Vec<CaseRequest>, ValidationError> {
    let mut requests = Vec::new();
    for count in [17, 65537] {
        for backward in [false, true] {
            requests.push(resident(
                (format!("add-v1-n{count}-{}", suffix(backward)), "add"),
                (vec![], vec![vec![count], vec![count]], vec![count]),
                backward,
            )?);
        }
    }

    for backward in [false, true] {
        requests.push(resident(
            (format!("matmul-v1-{}", suffix(backward)), "matmul"),
            (vec![], vec![vec![17, 33], vec![33, 19]], vec![17, 19]),
            backward,
        )?);
        requests.push(resident(
            (
                format!("resident-chain-v1-{}", suffix(backward)),
                "graph_probe",
            ),
            (words(&[9, 3, 7]), vec![vec![17]; 3], vec![17]),
            backward,
        )?);
    }

    for direction in [0, 1] {
        let name = if direction == 0 { "upload" } else { "download" };
        let attributes = words(&[35, 1, direction]);
        let stage = Stage::new(
            attributes.clone(),
            values_fixture(&[vec![17]], ("f32", 0), false),
            None,
        );

        let ticket = TimingTicket::new(TimingScope::ForwardWarm, 1, 1).with_tracking(0);
        let stages = StageSet::new(CpuThreading::CallerOnly, vec![stage]);

        let request = CaseRequest::new(
            format!("cuda-transfer-v1-{name}"),
            ("graph_probe", "1.0.0"),
            (attributes, stages.encode(ticket, LIMITS)?),
        )
        .with_run_kind(crate::worker::RunKind::DispatchProof)
        .with_timing(ticket)
        .with_force_path("cuda-transfer", "1.0.0");

        stages.validate_request(&request)?;
        requests.push(request);
    }

    let cold = resident(
        ("cold-load-v1".into(), "add"),
        (vec![], vec![vec![17]; 2], vec![17]),
        false,
    )?;

    let ticket = TimingTicket::new(TimingScope::ProcessCold, 1, 1).with_tracking(0);
    let stages = StageSet::decode(cold.fixture(), cold.timing().unwrap(), LIMITS)?;

    requests.push(
        CaseRequest::new(
            cold.case_id(),
            (cold.operation_name(), cold.semantic_version()),
            (cold.attributes().to_vec(), stages.encode(ticket, LIMITS)?),
        )
        .with_timing(ticket)
        .with_run_kind(crate::worker::RunKind::DispatchProof)
        .with_force_path("cuda-validation", "1.0.0"),
    );

    Ok(requests)
}

fn resident(
    (selector, operation): (String, &str),
    (attributes, shapes, output): (Vec<u8>, Vec<Vec<usize>>, Vec<usize>),
    backward: bool,
) -> Result<CaseRequest, ValidationError> {
    let tracking = if backward { 3 } else { 0 };
    let scope = if backward {
        TimingScope::ForwardBackward
    } else {
        TimingScope::ForwardWarm
    };

    let request = staged(
        (format!("cuda-{selector}"), operation),
        Stage::new(
            attributes,
            values_fixture(&shapes, ("f32", tracking), false),
            backward.then(|| seed_fixture(&output, "f32")),
        ),
        (
            CpuThreading::CallerOnly,
            TimingTicket::new(scope, 1, 1).with_tracking(tracking),
        ),
    )?;

    Ok(if operation == "graph_probe" {
        request
    } else {
        request.with_force_path("cuda-validation", "1.0.0")
    })
}

fn suffix(backward: bool) -> &'static str {
    if backward { "vjp" } else { "forward" }
}

pub(super) fn validate(
    request: &CaseRequest,
    facts: &CompletedFacts,
    publications: &[EncodedTensor],
) -> Result<(), ValidationError> {
    if !crate::developer::cuda::is_device(request) {
        return Ok(());
    }
    let direction = crate::developer::cuda::transfer_direction(request);
    for slot in facts.slots() {
        let expected = match (direction, slot.role()) {
            (Some(0), PublicationRole::InputGradient) | (Some(1), PublicationRole::Output) => "cpu",
            _ => "cuda:0",
        };
        if slot.device() != expected {
            return Err(ValidationError::setup(
                "device publication placement differs from the requested residency",
            ));
        }
    }

    if direction.is_some() {
        let ticket = request.timing().expect("admitted transfer lifecycle");

        if ticket.scope() != TimingScope::ForwardWarm
            || ticket.tracking() != 0
            || ticket.iterations() == 0
            || ticket.owners() > 1
        {
            return Err(ValidationError::setup(
                "transfer requires its distinct untracked warm invocation",
            ));
        }

        let stages = StageSet::decode(request.fixture(), ticket, LIMITS)?;
        let base = &stages.stages()[0].inputs().bases()[0];

        if publications.len() != 1 || publications[0].bytes() != base.bytes() {
            return Err(ValidationError::setup(
                "terminal transfer bytes differ from the immutable source",
            ));
        }
    }

    Ok(())
}

pub(super) fn publish(directory: &Path, census: &Census) -> Result<(), ValidationError> {
    let mut output = std::io::BufWriter::new(
        std::fs::File::create(directory.join("device-bindings.tsv")).map_err(io_error)?,
    );
    writeln!(output, "selector\tengine\tscope\trequest_binding\tcompletion_owner\tstatus\tcompleted_request_sha256").map_err(io_error)?;

    for row in census
        .rows
        .values()
        .filter(|row| row.aliases.contains("optional-cuda"))
    {
        for engine in ["candidate", "libtorch", "pytorch-python-eager"] {
            writeln!(output, "{}\t{engine}\t{}\t{}\tterminal-fence-and-natural-exit;strict-device-and-value-intake\t{}\t{}", row.case_id, row.scope, row.payload_sha256, if row.completed { "completed-protocol-smoke" } else if row.admitted { "admitted-recipe-and-runtime-capability;zero-completed-calls" } else { "unexecuted-capability-not-inferred" }, row.proof_sha256).map_err(io_error)?;
        }
    }

    output.flush().map_err(io_error)
}

#[cfg(test)]
mod tests;
