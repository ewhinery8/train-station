//! Force-only single-contraction Linear adjoint; canonical Linear is unchanged.

use std::cell::Cell;

use train_station::gradtrack::{
    Differentiation, InputGradient, RequestedDifferentiation, RequestedInputs, RequestedVjp,
    SaveKind, SaveRequirements, SaveSet, SavedOrigin, SavedValue,
};
use train_station::kernel::{KernelIdentity, KernelSpec};
use train_station::kernels::LinearCpuScalarKernel;
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias,
};
use train_station::ops::Linear;
use train_station::runtime::{CPU_DEVICE, Provider as ProviderContract, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{F32_DTYPE, F64_DTYPE, ReduceOptions, RuntimeBuilder, Tensor, TensorError};

thread_local! {
    static FLAT: Cell<bool> = const { Cell::new(false) };
}

pub(crate) fn with_flat<T>(body: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FLAT.set(self.0);
        }
    }
    let _restore = Restore(FLAT.replace(true));
    body()
}

pub(crate) fn apply(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Tensor, TensorError> {
    if !FLAT.get() {
        return input.linear(weight, bias);
    }

    let bias = bias.ok_or_else(|| {
        TensorError::new(
            train_station::ErrorKind::Shape,
            "flat Linear trial requires bias",
        )
    })?;
    input.apply_inputs(FlatLinear, &[weight, bias])
}

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "validation_linear_flat_adjoint",
    version: "ascending-row-contraction-v1",
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
struct FlatLinear;

impl Operation for FlatLinear {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = Linear;
    type Output = Tensor;

    fn attributes(&self) -> &Linear {
        const ATTRIBUTES: Linear = Linear::new(false, Some(false));
        &ATTRIBUTES
    }

    fn infer(
        attributes: &Linear,
        inputs: &[train_station::operation::TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != 3
            || inputs[0].rank() != 2
            || inputs[1].rank() != 2
            || inputs[2].rank() != 1
            || inputs[2].shape() != [inputs[1].shape()[0]]
            || ![F32_DTYPE.identity(), F64_DTYPE.identity()].contains(&inputs[0].dtype)
            || inputs.iter().any(|input| input.device != CPU_DEVICE)
        {
            return Err(TensorError::new(
                train_station::ErrorKind::Shape,
                "flat Linear trial requires two real matrices and a bias vector",
            ));
        }

        Linear::infer(attributes, inputs)
    }

    fn key(attributes: &Linear) -> Option<OperationKey> {
        Linear::key(attributes)
    }
}

impl Differentiation for FlatLinear {
    const SAVE: SaveRequirements = SaveRequirements::new(SaveSet::all(3), SaveSet::none(1));
    const EDGES: SaveSet = SaveSet::all(3);
    const REQUESTED: Option<RequestedDifferentiation<Linear>> = Some(RequestedDifferentiation {
        save,
        vjp: requested,
    });

    fn vjp(
        attributes: &Linear,
        saved: &[SavedValue],
        cotangents: &[Tensor],
    ) -> Result<Vec<Tensor>, TensorError> {
        let input = saved[0].tensor()?;
        if input.shape()[0] <= 1 {
            return Linear::vjp(attributes, saved, cotangents);
        }

        let weight = saved[1].tensor()?;
        let seed = &cotangents[0];

        Ok(vec![
            seed.matmul(&weight)?,
            seed.transpose(0, 1)?.matmul(&input)?,
            seed.sum_dims(&ReduceOptions::new(vec![0], false))?,
        ])
    }
}

fn save(attributes: &Linear, demand: RequestedInputs<'_>, origin: SavedOrigin) -> SaveKind {
    let canonical = Linear::REQUESTED.expect("Linear declares requested differentiation");
    (canonical.save)(attributes, demand, origin)
}

fn requested(
    attributes: &Linear,
    request: RequestedVjp<'_>,
) -> Result<Vec<InputGradient>, TensorError> {
    let input = request.saved(SavedOrigin::input(0)).unwrap();
    if input.layout().shape()[0] <= 1 {
        // A one-term contraction is not a new reduction strategy. Keep Linear's
        // operand order, signed-zero reduction and dtype-specific NaN publication.
        let canonical = Linear::REQUESTED.expect("Linear declares requested differentiation");
        return (canonical.vjp)(attributes, request);
    }

    let seed = &request.cotangents()[0];
    let mut gradients = Vec::with_capacity(request.demand().len());
    for ordinal in request.demand().ordinals() {
        let gradient = match ordinal {
            0 => seed.matmul(&request.saved(SavedOrigin::input(1)).unwrap().tensor()?)?,
            1 => {
                let input = request.saved(SavedOrigin::input(0)).unwrap().tensor()?;
                seed.transpose(0, 1)?.matmul(&input)?
            }
            _ => seed.sum_dims(&ReduceOptions::new(vec![0], false))?,
        };

        gradients.push(InputGradient {
            input_ordinal: ordinal,
            gradient,
        });
    }

    Ok(gradients)
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct Provider;

impl ProviderContract for Provider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        builder.register_operation::<FlatLinear>(OperationSpec {
            identity: IDENTITY,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FlatLinear::FAILURE,
            input_arity: Arity::Exact(3),
            aliases: &[OutputAlias::Fresh],
        })?;
        builder.register_kernel(
            KernelSpec {
                operation: IDENTITY,
                identity: KernelIdentity {
                    name: "validation_linear_forward",
                    version: "1.0.0",
                },
                priority: 0,
                provider: ProviderIdentity::of::<Self>("1.0.0"),
            },
            LinearCpuScalarKernel,
        )?;

        builder.register_differentiation::<FlatLinear>()
    }
}

#[cfg(test)]
mod tests;
