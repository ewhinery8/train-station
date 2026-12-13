//! A view route is an alias construction, never an invented kernel trace entry.

use train_station::{Tensor, no_grad};

use crate::ValidationError;
use crate::correctness::execute::CheckRow;
use crate::correctness::execute::helpers::SplitOutcome;
use crate::correctness::{CheckKind, CheckStatus, SeedCase};
use crate::worker::{CandidateCall, CandidateRegistry, EncodedTensor};

pub(super) fn row(case: &SeedCase, actual: &SplitOutcome) -> CheckRow {
    let result = verify(case, actual);
    let reason = result.as_ref().err().map(ToString::to_string);

    let evidence = format!(
        "semantic_alias_route={}@1.0.0 kernel_trace_entries={} alias_and_fixture_checked={}\n",
        case.path,
        actual.paths.len(),
        result.is_ok(),
    )
    .into_bytes();

    CheckRow::new(
        CheckKind::Dispatch,
        if result.is_ok() {
            CheckStatus::Pass
        } else {
            CheckStatus::Fail
        },
        evidence,
    )
    .with_paths(actual.paths.clone())
    .with_reason(reason)
}

fn verify(case: &SeedCase, actual: &SplitOutcome) -> Result<(), ValidationError> {
    let name = format!("{}_view", case.family);

    if !matches!(case.family.as_str(), "select" | "index" | "unfold")
        || case.path != name
        || case.contract.name() != case.family
        || case.contract.semantic_version() != "1.0.0"
        || case
            .force_path
            .as_ref()
            .is_some_and(|(path, version)| path != &name || version != "1.0.0")
        || !actual.paths.is_empty()
    {
        return Err(ValidationError::setup(
            "view semantic route or real kernel trace mismatch",
        ));
    }

    let _guard = no_grad();
    let inputs = case.fixture.import()?;
    let [input] = inputs.as_slice() else {
        return Err(ValidationError::setup(
            "view route requires one fixture input",
        ));
    };

    let registry = CandidateRegistry::seed()?;
    let mut outputs = registry.invoke(CandidateCall {
        name: case.contract.name(),
        version: case.contract.semantic_version(),
        attributes: &case.attributes,
        inputs: &inputs,
    })?;
    let [output] = outputs.as_mut_slice() else {
        return Err(ValidationError::setup("view route requires one output"));
    };

    if !aliases(input, output)? {
        return Err(ValidationError::setup(
            "view route returned independent storage",
        ));
    }

    let expected = EncodedTensor::new(
        output
            .shape()
            .iter()
            .map(|&dimension| dimension as u64)
            .collect(),
        crate::worker::process::encode_tensor_bytes(output)?,
    );

    if actual.outputs != [expected] {
        return Err(ValidationError::setup(
            "view receipt differs from its alias fixture",
        ));
    }

    Ok(())
}

fn aliases(input: &Tensor, output: &mut Tensor) -> Result<bool, ValidationError> {
    let fail = |error: train_station::TensorError| ValidationError::setup(error.to_string());
    if output.layout().numel() == 0 {
        // Empty slices have no addressable element. A live alias still prevents an
        // exclusive no-allocation write, while an independent empty buffer permits it.
        return Ok(output
            .try_write::<f32, _>(|_| ())
            .is_err_and(|error| error.kind() == train_station::ErrorKind::Allocation));
    }

    let origin = |tensor: &Tensor| -> Result<usize, ValidationError> {
        let mut first = tensor.clone();
        while first.rank() != 0 {
            first = first.select(0, 0).map_err(fail)?;
        }
        let read = first.host_read::<f32>().map_err(fail)?;
        Ok(read.as_slice().as_ptr() as usize - first.layout().byte_offset())
    };

    Ok(origin(input)? == origin(output)?)
}

#[cfg(test)]
mod tests;
