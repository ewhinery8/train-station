//! Recognition of the fusable region: a structural match on the bound region, never on a
//! name. Anything that is not exactly a strict linear Add/Mul chain over equal contiguous
//! F32 operands of this context is declined with a specific reason before any effect.
use crate::F32_DTYPE;
use crate::operation::{OperationIdentity, TensorSpec};
use crate::plan::{RegionNode, Slot};
use crate::runtime::DeviceIdentity;

use crate::cuda::fused::ptx::{FusedNode, FusedOp, MAX_INPUTS, MAX_NODES, Operand};
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
use crate::{
    operation::{Numerics, OutputAlias},
    plan::Region,
};

const ADD: OperationIdentity = OperationIdentity {
    name: "add",
    version: "1.0.0",
};
const MUL: OperationIdentity = OperationIdentity {
    name: "mul",
    version: "1.0.0",
};

/// The chain and the output element count of the bound region.
pub(crate) struct Chain {
    pub(crate) nodes: Vec<FusedNode>,
    pub(crate) elements: usize,
}

/// # Errors
/// The decline reason: numerics, effects or aliasing, node or operand count, operation
/// outside the table, a non-linear or branching chain, or any operand that is not an equal
/// shape contiguous F32 value of `device`.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_env = "gnu",
    target_pointer_width = "64"
))]
pub(crate) fn recognize(region: Region<'_>, device: DeviceIdentity) -> Result<Chain, &'static str> {
    if region.numerics() != Numerics::STRICT {
        return Err("numerics are not strict");
    }
    if !region.effects().is_pure() || region.aliases() != [OutputAlias::Fresh] {
        return Err("the region is not one pure fresh output");
    }
    recognize_metadata(
        (region.nodes(), region.inputs().len(), region.outputs()),
        (region.specs(), device),
    )
}

fn recognize_metadata(
    (nodes, inputs, outputs): (&[RegionNode], usize, &[Slot]),
    (specs, device): (&[TensorSpec], DeviceIdentity),
) -> Result<Chain, &'static str> {
    if nodes.is_empty() || nodes.len() > MAX_NODES {
        return Err("the chain is not one to eight nodes");
    }
    if inputs == 0 || inputs > MAX_INPUTS {
        return Err("the chain does not read one to four operands");
    }
    if outputs.len() != 1 || outputs[0].index() != inputs + nodes.len() - 1 {
        return Err("the output is not the last node");
    }

    let output = &specs[outputs[0].index()];
    if output.layout.numel() == 0 {
        return Err("empty outputs run unfused");
    }

    if specs.iter().any(|spec| {
        spec.device != device
            || spec.dtype != F32_DTYPE.identity()
            || spec.layout.element_stride() != 4
            || !spec.layout.is_contiguous()
            || spec.layout.shape() != output.layout.shape()
    }) {
        return Err("operands are not equal-shape contiguous F32 of this device");
    }

    let operand = |slot: Slot, node: usize| {
        if slot.index() < inputs {
            Some(Operand::Input(slot.index() as u8))
        } else if slot.index() == inputs + node - 1 && node > 0 {
            Some(Operand::Previous)
        } else {
            None
        }
    };

    let mut chain = Vec::with_capacity(nodes.len());
    let mut used = [false; MAX_INPUTS];
    for (index, node) in nodes.iter().enumerate() {
        let op = match node.identity() {
            identity if identity == ADD => FusedOp::Add,
            identity if identity == MUL => FusedOp::Mul,
            _ => return Err("an operation is outside the add/mul table"),
        };

        if node.inputs().len() != 2
            || node.outputs().len() != 1
            || node.outputs()[0].index() != inputs + index
        {
            return Err("a node is not a binary single-output step");
        }

        let (Some(left), Some(right)) = (
            operand(node.inputs()[0], index),
            operand(node.inputs()[1], index),
        ) else {
            return Err("the chain is not linear");
        };

        let previous = [left, right]
            .iter()
            .filter(|operand| **operand == Operand::Previous)
            .count();
        if previous != usize::from(index != 0) {
            return Err("the chain is not linear");
        }

        for operand in [left, right] {
            if let Operand::Input(input) = operand {
                used[usize::from(input)] = true;
            }
        }

        chain.push(FusedNode { op, left, right });
    }

    if used[..inputs].iter().any(|used| !used) {
        return Err("an operand is unused");
    }

    Ok(Chain {
        nodes: chain,
        elements: output.layout.numel(),
    })
}

#[cfg(test)]
mod tests;
