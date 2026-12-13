//! Internal conjugate-Wirtinger pointwise adjoints; never a public Tensor family.

use crate::error::{ErrorKind, TensorError};
use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use crate::layout::Layout;
use crate::operation::{
    Arity, DeviceDomain, DtypeDomain, EffectSet, FailureBehavior, InferredOutputs, Operation,
    OperationDomain, OperationIdentity, OperationKey, OperationSpec, OutputAlias, RankConstraint,
    TensorSpec,
};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, ProviderIdentity, RuntimeBuilder};
use crate::tensor::Tensor;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct ComplexMap(u8);
const MAP: OperationIdentity = OperationIdentity {
    name: "complex_adjoint",
    version: "1.0.0",
};
const DTYPES: &[crate::dtype::DtypeIdentity] =
    &[crate::C64_DTYPE.identity(), crate::C128_DTYPE.identity()];
// Adjoint tags 5 to 10 are the `OP` numbers of the `complex::apply` body table; the tags from
// 19 up stay numeric, as the comment above `complex::Pointwise` lists them.
/// `grad * conj(factor)`.
const MUL_CONJUGATE: u8 = 5;
/// `grad / conj(divisor)`.
const DIV_CONJUGATE: u8 = 6;
/// The VJP of the complex square.
const SQUARE_VJP: u8 = 7;
/// `-grad`.
const NEGATE: u8 = 8;
/// `conj(grad)`.
const CONJUGATE: u8 = 9;
/// The right-operand VJP of a division.
const DIV_RIGHT_VJP: u8 = 10;

fn count(tag: u8) -> usize {
    match tag {
        NEGATE | CONJUGATE => 1,
        MUL_CONJUGATE..=SQUARE_VJP | 19..=31 | 38..=46 | 56 => 2,
        DIV_RIGHT_VJP => 3,
        _ => 0,
    }
}

impl Operation for ComplexMap {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = u8;
    type Output = Tensor;
    #[inline]
    fn attributes(&self) -> &u8 {
        &self.0
    }

    fn infer(tag: &u8, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        if inputs.len() != count(*tag) || inputs.is_empty() {
            return Err(TensorError::new(ErrorKind::Shape, "complex adjoint arity"));
        }

        let first = &inputs[0];
        let dtype = super::dtype(first.dtype).ok_or_else(|| {
            TensorError::new(ErrorKind::Dtype, "complex adjoint requires complex inputs")
        })?;

        if inputs
            .iter()
            .any(|input| input.dtype != first.dtype || input.device != CPU_DEVICE)
        {
            return Err(TensorError::new(
                ErrorKind::Dtype,
                "complex adjoint input mismatch",
            ));
        }

        let layout = crate::ops::shared::broadcast::infer_broadcast3(
            (
                first.shape(),
                inputs.get(1).map_or(&[], |input| input.shape()),
                inputs.get(2).map_or(&[], |input| input.shape()),
            ),
            dtype.width(),
        )?;

        Ok(InferredOutputs::one(TensorSpec::new(
            dtype.identity(),
            layout,
            CPU_DEVICE,
        )))
    }

    fn key(tag: &u8) -> Option<OperationKey> {
        Some(OperationKey::new([*tag]))
    }
}
// SAFETY: inference proves equal native encodings and broadcast geometry; shared bodies
// initialize every logical output and join all workers before publishing.
unsafe impl Kernel for ComplexMap {
    type Attributes = u8;
    fn supports(&self, tag: &u8, signature: KernelSignature<'_>) -> bool {
        super::supports(signature, count(*tag))
    }

    fn configurations(&self, _: &u8, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        super::configurations(query, 8)
    }

    fn run(&self, tag: &u8, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        match *tag {
            MUL_CONJUGATE => super::run::<MUL_CONJUGATE>(&mut call)?,
            DIV_CONJUGATE => super::run::<DIV_CONJUGATE>(&mut call)?,
            SQUARE_VJP => super::run::<SQUARE_VJP>(&mut call)?,
            NEGATE => super::run::<NEGATE>(&mut call)?,
            CONJUGATE => super::run::<CONJUGATE>(&mut call)?,
            DIV_RIGHT_VJP => super::run::<DIV_RIGHT_VJP>(&mut call)?,
            19 => super::run::<19>(&mut call)?,
            20 => super::run::<20>(&mut call)?,
            21 => super::run::<21>(&mut call)?,
            22 => super::run::<22>(&mut call)?,
            23 => super::run::<23>(&mut call)?,
            24 => super::run::<24>(&mut call)?,
            25 => super::run::<25>(&mut call)?,
            26 => super::run::<26>(&mut call)?,
            27 => super::run::<27>(&mut call)?,
            28 => super::run::<28>(&mut call)?,
            29 => super::run::<29>(&mut call)?,
            30 => super::run::<30>(&mut call)?,
            31 => super::run::<31>(&mut call)?,
            38 => super::run::<38>(&mut call)?,
            39 => super::run::<39>(&mut call)?,
            40 => super::run::<40>(&mut call)?,
            41 => super::run::<41>(&mut call)?,
            42 => super::run::<42>(&mut call)?,
            43 => super::run::<43>(&mut call)?,
            44 => super::run::<44>(&mut call)?,
            45 => super::run::<45>(&mut call)?,
            46 => super::run::<46>(&mut call)?,
            56 => super::run::<56>(&mut call)?,
            _ => unreachable!("inference validated adjoint tag"),
        }

        Ok(KernelOutcome::Ready)
    }
}

pub(crate) fn install(builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
    builder.register_operation::<ComplexMap>(OperationSpec {
        identity: MAP,
        domain: OperationDomain {
            dtypes: DtypeDomain::OneOf(DTYPES),
            devices: DeviceDomain::OneOf(&[CPU_DEVICE]),
            ranks: RankConstraint::Any,
        },
        effects: EffectSet::PURE,
        failure: FailureBehavior::ContentTotal,
        input_arity: Arity::AtLeast(1),
        aliases: &[OutputAlias::Fresh],
    })?;

    builder.register_kernel(
        KernelSpec {
            operation: MAP,
            identity: KernelIdentity {
                name: "complex_adjoint_cpu",
                version: "1.0.0",
            },
            priority: crate::kernel::DEFAULT_KERNEL_PRIORITY,
            provider: ProviderIdentity::of::<BuiltinCpuProvider>("1.0.0"),
        },
        ComplexMap(CONJUGATE),
    )
}

pub(crate) fn apply(source: &Tensor, others: &[&Tensor], tag: u8) -> Result<Tensor, TensorError> {
    let _guard = crate::gradtrack::no_grad();
    source.apply_inputs(ComplexMap(tag), others)
}

pub(crate) fn sum_to(source: &Tensor, target: &[usize]) -> Result<Tensor, TensorError> {
    if source.shape() == target {
        return Ok(source.detach());
    }

    let _guard = crate::gradtrack::no_grad();
    Ok(source.sum_to_size(target)?.detach())
}
