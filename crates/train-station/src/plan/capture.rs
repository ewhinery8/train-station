//! Data-free resolved source snapshots for ordinary AD and registered lowerings.
use std::rc::Rc;
use std::sync::Arc;

use crate::consist::Consist;
use crate::dtype::CatalogToken;
use crate::execution::{DeferredOutput, Value};
use crate::operation::{CatalogOpId, InvocationAttributes, TensorSpec};
use crate::plan::{
    Fusion, FusionLimits, RegionNode, Slot,
    definition::{DefinitionOperation, InputDeclaration},
};
use crate::{Runtime, Tensor, TensorError};

pub(super) struct CapturedOperation {
    pub descriptor: CatalogOpId,
    pub attributes: InvocationAttributes,
}

impl DefinitionOperation for CapturedOperation {
    fn attributes(&self) -> &dyn std::any::Any {
        self.attributes.as_any()
    }

    fn snapshot(&self) -> InvocationAttributes {
        self.attributes.clone()
    }

    fn validate_snapshot(&self) -> Result<(), TensorError> {
        Ok(())
    }

    fn duplicate(&self) -> Box<dyn DefinitionOperation> {
        Box::new(Self {
            descriptor: self.descriptor,
            attributes: self.attributes.clone(),
        })
    }

    fn retained_bytes(&self, catalog: &crate::runtime::Catalog) -> super::cache::Footprint {
        // Shared immutable attributes sit behind one Arc owned by this node.
        let inline = super::cache::rounded(size_of::<Self>());
        match super::cache::attributes_bytes(catalog, self.descriptor, self.attributes.as_any()) {
            Some(attributes) => super::cache::Footprint::proven(inline + attributes),
            None => super::cache::Footprint {
                bytes: inline,
                proven: false,
            },
        }
    }

    fn apply(&self, inputs: &[&Tensor], runtime: &Runtime) -> Result<Vec<Tensor>, TensorError> {
        let descriptor = runtime
            .catalog()
            .operation(self.descriptor)
            .expect("captured operation");
        let specs: Consist<_> = inputs
            .iter()
            .map(|input| {
                TensorSpec::new(
                    input.dtype().identity(),
                    input.layout(),
                    input.device().identity(),
                )
            })
            .collect();
        let inferred = descriptor.infer(self.attributes.as_any(), specs.as_ref())?;
        let resolved = crate::operation::resolve_outputs(
            runtime.catalog(),
            inferred,
            (specs.as_ref(), descriptor.aliases()),
        )?;
        let outputs: Consist<DeferredOutput> = resolved;

        let (execution, values) = Value::deferred_dispatch(
            (
                runtime,
                inputs
                    .iter()
                    .map(|input| Rc::clone(input.value()))
                    .collect(),
            ),
            outputs,
            (self.descriptor, self.attributes.clone(), runtime.numerics()),
        );

        // A call recorded for gradients is never replayed by tuning, however the
        // captured source reached it.
        if crate::gradtrack::is_highball() && inputs.iter().any(|input| input.track().is_some()) {
            execution.mark_tracked();
        }

        let mut outputs: Vec<_> = values.into_iter().map(Tensor::from_value).collect();
        if let Some(rule) = descriptor.differentiation() {
            crate::gradtrack::record_operation(
                (rule, self.attributes.clone().into_saved()),
                inputs,
                &mut outputs,
            );
        }

        Ok(outputs)
    }
}

pub(super) fn source(
    runtime: &Runtime,
    inputs: &[TensorSpec],
    nodes: &[super::tiled::TileNode],
) -> Result<Fusion, TensorError> {
    if inputs
        .iter()
        .any(|spec| spec.rank() > FusionLimits::DEFAULT.rank)
    {
        return Err(TensorError::catalog("fusion input rank budget exceeded"));
    }

    let mut attribute_bytes = 0usize;
    let owner = CatalogToken::next();
    let slot = |index| Slot { owner, index };
    let mut source = Vec::with_capacity(nodes.len());

    for (ordinal, node) in nodes.iter().enumerate() {
        let descriptor = runtime
            .catalog()
            .operation(node.operation)
            .expect("captured descriptor");
        let key = descriptor.key(node.attributes.as_any())?;
        let bytes = key.as_ref().map_or(0, |key| key.as_bytes().len());

        if bytes
            > FusionLimits::DEFAULT
                .attribute_bytes
                .saturating_sub(attribute_bytes)
        {
            return Err(TensorError::catalog("fusion attribute budget exceeded"));
        }

        attribute_bytes += bytes;
        source.push(RegionNode {
            descriptor: node.operation,
            identity: descriptor.identity(),
            inputs: node
                .inputs
                .iter()
                .map(|input| {
                    slot(match input {
                        super::TileInput::External(index) => *index,
                        super::TileInput::Previous => inputs.len() + ordinal - 1,
                    })
                })
                .collect(),
            outputs: Box::from([slot(inputs.len() + ordinal)]),
            key,
            operation: Box::new(CapturedOperation {
                descriptor: node.operation,
                attributes: node.attributes.clone(),
            }),
        });
    }

    let mut fusion = Fusion {
        catalog: Arc::clone(runtime.catalog()),
        limits: FusionLimits {
            nodes: 64,
            slots: 193,
            edges: 128,
            ..FusionLimits::DEFAULT
        },
        inputs: inputs
            .iter()
            .map(|spec| InputDeclaration {
                spec: spec.clone(),
                dimensions: None,
            })
            .collect(),
        nodes: source.into_boxed_slice(),
        outputs: Box::from([slot(inputs.len() + nodes.len() - 1)]),
        identity: None,
        training: None,
    };
    fusion.identity = super::region::identity(&fusion);

    Ok(fusion)
}
