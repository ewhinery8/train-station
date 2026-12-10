//! Graph probes matched to LibTorch 2.14: no_grad, detach, retain_grad, and in-place rebind.

use train_station::Tensor;

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, operation_error};
use crate::{ValidationError, ValidationErrorKind};

mod deferred_chain;
mod functional_item;
mod handlers;
mod iteration;
pub(crate) use functional_item::{PreparedFunctional, validate_functional_recipe};
pub(crate) mod leaf_lifecycle;
mod owning_construction;
mod practical;
#[cfg(test)]
mod tests;
mod two_layer;
pub(crate) use practical::PreparedPractical;

const NO_GRAD: u32 = 1;
const DETACH: u32 = 2;
const RETAIN_GRAD: u32 = 3;
const UNUSED_INPUT: u32 = 4;
const REBIND: u32 = 5;
const FUSION: u32 = 6;
const OPTIMIZER: u32 = 7;
const PHYSICAL_FUSION: u32 = 8;
const COMPILED_FUSION: u32 = 9;
const STRUCTURED: u32 = 10;
const TRANSFER: u32 = 11;
const GRADIENT_BOUNDARY: u32 = 12;
const DEVICE_IDENTITY: u32 = 13;
const DEVICE_CHAIN: u32 = 14;
const HIGHER_BOUNDARY: u32 = 15;
const STORAGE: u32 = 16;
const JSON: u32 = 17;
const BINARY: u32 = 18;
const DIVISION_FUSION: u32 = 20;
const LEAF_GRADIENT_LIFECYCLE: u32 = 21;

/// Little-endian u32 words. Opcode, then the probe flag when the opcode needs one.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GraphWords {
    words: Vec<u32>,
}

impl GraphWords {
    /// Decodes whole little-endian u32 words, refusing empty or ragged input.
    pub fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        let (words, rest) = bytes.as_chunks::<4>();
        if words.is_empty() || !rest.is_empty() {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "graph probe attributes must be whole words",
            ));
        }

        Ok(Self {
            words: words
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect(),
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.words.len()
    }

    pub(crate) fn get(&self, index: usize) -> Result<u32, ValidationError> {
        self.words.get(index).copied().ok_or_else(|| {
            ValidationError::new(
                ValidationErrorKind::Setup,
                "graph probe attributes are truncated",
            )
        })
    }
}

/// Native graph recipes. Not a public catalog operation.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct GraphProbeValidation;

impl ValidationOperation for GraphProbeValidation {
    type Attributes = GraphWords;

    fn contract() -> OperationContract {
        OperationContract::new("graph_probe", "1.0.0")
            .reference("torch.no_grad/detach/retain_grad/add_/autograd.grad@2.14.0")
            .output_arity(1)
            .dtypes(&["f32", "f64"])
            .devices(CPU)
            .derivative_order(2)
    }

    fn candidate(
        attributes: &Self::Attributes,
        inputs: &[Tensor],
    ) -> Result<Vec<Tensor>, ValidationError> {
        apply(inputs, attributes).map(|tensor| vec![tensor])
    }
}

fn apply(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    match words.get(0)? {
        NO_GRAD => handlers::no_grad_probe(inputs),
        DETACH => handlers::detach_probe(inputs),
        RETAIN_GRAD => handlers::retain_grad_probe(inputs, words),
        UNUSED_INPUT => handlers::unused_input_probe(inputs),
        REBIND => handlers::rebind_probe(inputs, words),
        FUSION => handlers::fusion_probe(inputs, words),
        LEAF_GRADIENT_LIFECYCLE => handlers::leaf_gradient_lifecycle(inputs),
        leaf_lifecycle::OPCODE => leaf_lifecycle::apply(inputs, words),
        deferred_chain::OPCODE => deferred_chain::apply(inputs, words),
        two_layer::OPCODE => two_layer::apply(inputs, words),
        owning_construction::OPCODE => owning_construction::apply(inputs, words),
        31..=34 => practical::apply(inputs, words),
        35 => device_copy(inputs, words),
        29 => crate::benchmark::memory::proof(inputs, words),
        30 => crate::benchmark::handoff_probe(inputs, words),
        iteration::OPCODE => iteration::apply(inputs, words),
        functional_item::OPCODE => functional_item::apply(inputs, words),
        crate::developer::optimizer::frozen_adamw::OPCODE => {
            crate::developer::optimizer::frozen_adamw::apply(inputs, words)
        }
        DIVISION_FUSION => handlers::division_fusion_probe(inputs),
        OPTIMIZER => handlers::optimizer_probe(inputs, words),
        PHYSICAL_FUSION => handlers::physical_fusion_probe(inputs, words),
        COMPILED_FUSION => handlers::compiled_fusion_probe(inputs, words),
        STRUCTURED => handlers::structured_probe(inputs, words),
        TRANSFER => handlers::transfer_probe(inputs, words),
        crate::ml_workload::OPCODE => crate::ml_workload::apply(words, inputs),
        HIGHER_BOUNDARY => {
            handlers::higher_boundary(inputs, words.get(1)?, words.get(2)?).map_err(operation_error)
        }
        STORAGE => handlers::storage_probe(inputs, words),
        JSON => handlers::json_probe(inputs, words),
        BINARY => handlers::binary_probe(inputs, words),
        GRADIENT_BOUNDARY => handlers::gradient_boundary(inputs, words.get(1)?),
        DEVICE_CHAIN => handlers::device_chain_probe(inputs, words),
        DEVICE_IDENTITY => handlers::device_identity_probe(inputs, words),
        _ => Err(ValidationError::setup("unknown graph probe")),
    }
}

fn device_copy(inputs: &[Tensor], words: &GraphWords) -> Result<Tensor, ValidationError> {
    let [input] = inputs else {
        return Err(ValidationError::setup("device copy requires one input"));
    };

    if words.len() != 3
        || words.get(1)? != 1
        || words.get(2)? > 1
        || input.dtype().name() != "f32"
        || input.shape() != [17]
        || input.tracks_grad()
    {
        return Err(ValidationError::setup(
            "device copy requires revision1, direction0/1 and untracked F32[17]",
        ));
    }

    let runtime = train_station::default_runtime().map_err(operation_error)?;
    let upload = words.get(2)? == 0;
    let source_is_cpu = input.device().name() == "cpu";

    if source_is_cpu != upload {
        return Err(ValidationError::setup(
            "device copy source placement differs",
        ));
    }

    let destination = runtime
        .catalog()
        .devices()
        .iter()
        .find(|device| {
            if upload {
                device.name() == "cuda"
            } else {
                device.name() == "cpu"
            }
        })
        .ok_or_else(|| ValidationError::setup("device copy destination is not registered"))?;

    input.to_device(destination).map_err(operation_error)
}
