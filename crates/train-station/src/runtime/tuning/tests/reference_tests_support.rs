//! Counted source and replacement kernels for an independent compiled reference.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelIdentity, KernelOutcome,
    KernelSignature, KernelSpec,
};
use crate::kernels::SquareCpuScalarKernel;
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::ops::Square;
use crate::plan::{
    CompileOptions, Executable, Fusion, Lowering, LoweringIdentity, LoweringSpec, Plan, Region,
};
use crate::runtime::{
    CPU_DEVICE, ProviderIdentity, TuningPolicy, tuning::tests::kit_tests_support::fake_clock,
};
use crate::tensor::Layout;
use crate::{BuiltinCpuProvider, F32_DTYPE, Runtime, Tensor, TensorError};

const IDENTITY: OperationIdentity = OperationIdentity {
    name: "reference_square",
    version: "1",
};

#[derive(Debug, Default)]
pub(in super::super) struct Counts {
    pub(in super::super) runs: [AtomicUsize; 3],
    pub(in super::super) fail_source: AtomicBool,
    wrong: AtomicBool,
}

/// Zero is the source, one the correct compiled replacement, two the faulty trial.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct ReferenceSquare(u8);

impl Operation for ReferenceSquare {
    const FAILURE: FailureBehavior = FailureBehavior::ContentTotal;
    type Attributes = u8;
    type Output = Tensor;

    #[inline]
    fn attributes(&self) -> &u8 {
        &self.0
    }

    fn infer(_: &u8, inputs: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Square::infer(&(), inputs)
    }

    fn key(mode: &u8) -> Option<OperationKey> {
        Some(OperationKey::new([*mode]))
    }
}

struct CountedKernel(Arc<Counts>);

// SAFETY: support, configuration and initialization delegate to the scalar Square
// kernel. The fault changes only the first initialized element of its private output.
unsafe impl Kernel for CountedKernel {
    type Attributes = u8;

    fn supports(&self, _: &u8, signature: KernelSignature<'_>) -> bool {
        SquareCpuScalarKernel.supports(&(), signature)
            && signature.inputs[0].dtype == F32_DTYPE.identity()
    }

    fn configurations(&self, _: &u8, query: ConfigurationQuery<'_>) -> ConfigurationSet {
        SquareCpuScalarKernel.configurations(&(), query)
    }

    fn run(&self, mode: &u8, mut call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        self.0.runs[usize::from(*mode)].fetch_add(1, Ordering::Relaxed);

        if *mode == 0 && self.0.fail_source.load(Ordering::Relaxed) {
            return Err(TensorError::new(
                crate::ErrorKind::Execution,
                "injected reference failure",
            ));
        }

        let count = call.outputs()[0].spec().layout.numel();
        let target = call.outputs()[0].as_mut_ptr().cast::<f32>();
        let outcome = SquareCpuScalarKernel.run(&(), call)?;

        if *mode == 2 && count != 0 {
            // SAFETY: the delegated synchronous kernel initialized this exclusive
            // F32 output; the nonempty layout proves its first element exists.
            unsafe { target.write(target.read() + 1.0) };
        }

        Ok(outcome)
    }
}

struct SwitchedLowering(Arc<Counts>);

// SAFETY: this test-only injector matches exactly one source Square and preserves
// metadata, memory safety, effects and failure behavior. Mode two deliberately
// violates numerical equivalence so the independent checker must quarantine it.
unsafe impl Lowering for SwitchedLowering {
    fn lower(&self, region: Region<'_>, runtime: &Runtime) -> Result<Option<Plan>, TensorError> {
        let [node] = region.nodes() else {
            return Ok(None);
        };

        if node.identity() != IDENTITY
            || node.attributes::<u8>() != Some(&0)
            || region.inputs().len() != 1
            || node.inputs().len() != 1
            || node.inputs()[0].index() != 0
            || node.outputs() != region.outputs()
        {
            return Ok(None);
        }

        let mode = if self.0.wrong.load(Ordering::Relaxed) {
            2
        } else {
            1
        };

        // SAFETY: immutable scalar attributes and inert default discovery; the
        // intentional numeric fault is confined to the private trial above.
        unsafe { Plan::operation_for(runtime, ReferenceSquare(mode), region.inputs()).map(Some) }
    }
}

pub(in super::super) fn fixture(policy: TuningPolicy) -> (Runtime, Arc<Counts>, Arc<Executable>) {
    let counts = Arc::new(Counts::default());
    let provider = ProviderIdentity::of::<SwitchedLowering>("1");
    let mut builder = Runtime::builder()
        .fusion(true)
        .tuning(policy)
        .tuning_clock(fake_clock)
        .install(BuiltinCpuProvider)
        .unwrap();

    builder
        .register_operation::<ReferenceSquare>(OperationSpec {
            identity: IDENTITY,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentTotal,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .unwrap();
    builder
        .register_kernel(
            KernelSpec {
                operation: IDENTITY,
                identity: KernelIdentity {
                    name: "reference_square_cpu",
                    version: "1",
                },
                priority: 0,
                provider,
            },
            CountedKernel(Arc::clone(&counts)),
        )
        .unwrap();
    builder
        .register_lowering(
            LoweringSpec {
                identity: LoweringIdentity {
                    name: "reference_replacement",
                    version: "1",
                },
                provider,
                priority: 0,
            },
            SwitchedLowering(Arc::clone(&counts)),
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    let mut builder = Fusion::builder(&runtime);
    let input = builder
        .input(TensorSpec::new(
            F32_DTYPE.identity(),
            Layout::from_shape(&[4], 4).unwrap(),
            CPU_DEVICE,
        ))
        .unwrap();
    let output = builder.operation(ReferenceSquare(0), &[input]).unwrap()[0];
    let definition = builder.finish(&[output]).unwrap();
    let executable = runtime.compile(&definition, CompileOptions::new()).unwrap();

    assert_eq!(executable.report().unwrap().variants().len(), 1);
    assert_eq!(
        executable.report().unwrap().variants()[0].producer(),
        crate::plan::Producer::Lowering
    );

    // Compilation retains the correct plan. A later ordinary-policy application
    // sees the fault instead, including when it is asked to produce a reference.
    counts.wrong.store(true, Ordering::Relaxed);
    (runtime, counts, executable)
}
