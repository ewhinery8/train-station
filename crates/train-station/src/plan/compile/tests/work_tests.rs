//! Independent arithmetic/traffic controls for explained selected work.
use crate::kernel::{KernelInput, KernelOutput};
use crate::ops::{Add, Exp, Matmul, Mul, shared::tests::test_support::bits};
use crate::plan::{
    Applicability, Choice, CompileOptions, Dimension, Fusion, Generation, GenerationRequest,
    Generator, GeneratorIdentity, GeneratorSpec, NativeEntry, Operands, Specialization,
    compile::select::select,
    compile::tests::guard::transposed,
    compile::tests::lifetime::{Probe, native, runtime_with},
    compile::tests::{add_mul, ramp, runtime, spec, traced_runtime},
    compile::work::{RegionWork, gate},
    region::bind_nodes,
};
use crate::runtime::{CPU_DEVICE, CpuFeatures, CpuThreading, ProviderIdentity};
use crate::{F32_DTYPE, IndexSpec, Runtime, Tensor, TensorError};

fn repeated(runtime: &Runtime) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let input = builder
        .input_dimensions((F32_DTYPE.identity(), CPU_DEVICE), &[Dimension::Runtime(0)])
        .unwrap();
    let mut value = input;
    for ordinal in 0..8 {
        value = if ordinal % 2 == 0 {
            builder.operation(Add, &[value, input]).unwrap()[0]
        } else {
            builder.operation(Mul, &[value, input]).unwrap()[0]
        };
    }
    builder.finish(&[value]).unwrap()
}

#[derive(Debug)]
struct RepeatedEntry;

// SAFETY: generation admits exactly the eight-step one-input chain, and packed-only
// binding proves the borrowed spans. Each scalar follows the source's operation order;
// the entry initializes the entire fresh output, retains nothing and spawns no work.
unsafe impl NativeEntry for RepeatedEntry {
    fn run(
        &self,
        inputs: &[KernelInput<'_>],
        outputs: &mut [KernelOutput<'_>],
    ) -> Result<(), TensorError> {
        let input = inputs[0]
            .as_ptr()
            .wrapping_add(inputs[0].spec().layout.byte_offset())
            .cast::<f32>();
        let output = outputs[0]
            .as_mut_ptr()
            .wrapping_add(outputs[0].spec().layout.byte_offset())
            .cast::<f32>();

        for index in 0..outputs[0].spec().layout.numel() {
            // SAFETY: packed input and fresh output each contain this element.
            unsafe {
                let operand = input.add(index).read_unaligned();
                let mut value = operand;
                for _ in 0..4 {
                    value = (value + operand) * operand;
                }
                output.add(index).write_unaligned(value);
            }
        }

        Ok(())
    }

    fn code_bytes(&self) -> usize {
        0
    }
}

struct RepeatedGenerator;

impl Generator for RepeatedGenerator {
    fn generate(&self, request: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        let region = request.region();
        let catalog = request.runtime.catalog();
        let operations = [
            catalog.operation_for::<Add>().unwrap().id(),
            catalog.operation_for::<Mul>().unwrap().id(),
        ];

        if region.inputs().len() != 1
            || region.nodes().len() != 8
            || region
                .inputs()
                .iter()
                .any(|input| input.dtype != F32_DTYPE.identity() || !input.layout.is_contiguous())
            || region.outputs() != region.nodes()[7].outputs()
            || region.nodes().iter().enumerate().any(|(ordinal, node)| {
                let [left, right] = node.inputs() else {
                    return true;
                };
                let previous = if ordinal == 0 {
                    *right
                } else {
                    region.nodes()[ordinal - 1].outputs()[0]
                };
                node.operation_id() != operations[ordinal % 2]
                    || node.outputs().len() != 1
                    || right.index() != 0
                    || *left != previous
            })
        {
            return Ok(Generation::Declined("not the repeated chain"));
        }

        request
            .native(RepeatedEntry, Applicability { packed_only: true })
            .map(Generation::Built)
    }
}

fn generated_repeated() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |builder| {
        builder
            .register_generator(
                GeneratorSpec {
                    identity: GeneratorIdentity {
                        name: "repeated-work",
                        version: "1",
                    },
                    provider: ProviderIdentity::of::<RepeatedGenerator>("1"),
                    priority: 0,
                },
                RepeatedGenerator,
            )
            .unwrap();
    });

    runtime.enter(|| {
        let definition = repeated(&runtime);
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();

        for count in [1025, 2049] {
            let input = ramp(&[count], 0.0001);
            let explanation = compiled.explain(&[&input]).unwrap();
            assert!(matches!(explanation.choice(), Choice::Variant(_)));
            assert_eq!(explanation.operations(), Some(8 * count as u64));
            assert_eq!(
                explanation.logical_bytes_estimate(),
                Some(8 * 3 * 4 * count as u64)
            );
            assert_eq!(
                explanation.issued_bytes_estimate(),
                None,
                "native traffic is undeclared"
            );
            assert_eq!(explanation.scratch_bytes(), None);
            assert_eq!(explanation.launches(), None);
            assert_eq!(explanation.cold_preparation_bytes(), None);
            assert!(explanation.binding_pending());

            let set = compiled.plan.compiled().unwrap();
            let selected = select(set, &runtime, &[&input]).unwrap();
            assert_eq!(
                gate(set, &selected),
                (8 * count as u64, 8 * count as u64, 1)
            );

            assert_eq!(
                bits(&compiled.apply(&[&input]).unwrap()[0]),
                bits(&definition.apply_unfused(&runtime, &[&input]).unwrap()[0])
            );
        }
    });
}

fn tiled_repeated() {
    let runtime = runtime();
    runtime.enter(|| {
        let definition = repeated(&runtime);
        let packed = ramp(&[2049], 0.0001);
        let reversed = packed
            .index(&[IndexSpec::Slice {
                start: None,
                end: None,
                step: -1,
            }])
            .unwrap();

        for input in [&packed, &reversed] {
            let compiled = runtime
                .compile(
                    &definition,
                    CompileOptions::new()
                        .specialize(Specialization::Exact(Box::from([spec(input)]))),
                )
                .unwrap();

            let explanation = compiled.explain(&[input]).unwrap();
            let gathered = usize::from(!input.layout().is_contiguous());
            let configuration = explanation.configuration().unwrap();

            assert_eq!(
                explanation.operands(),
                if gathered == 0 {
                    Operands::Packed
                } else {
                    Operands::Gathered(1)
                }
            );
            assert_eq!(explanation.operations(), Some(8 * 2049));
            assert_eq!(explanation.logical_bytes(), 8 * 3 * 4 * 2049);

            // Eight binary bodies: no unary pair hook applies. The reversed input is
            // copied once per tile, even though all eight bodies read it.
            assert_eq!(explanation.staging_bytes(), gathered as u64 * 8 * 2049);
            assert_eq!(
                explanation.issued_bytes_estimate(),
                Some((8 * 3 * 4 + gathered as u64 * 8) * 2049)
            );
            assert_eq!(
                explanation.scratch_bytes(),
                Some(
                    u64::from(configuration.tile_n())
                        * 4
                        * (2 + gathered as u64)
                        * u64::from(configuration.workers())
                )
            );
            assert_eq!(
                explanation.launches(),
                Some(2049usize.div_ceil(usize::from(configuration.tile_n())) as u64 * 8)
            );

            assert_eq!(
                bits(&compiled.apply(&[input]).unwrap()[0]),
                bits(&definition.apply_unfused(&runtime, &[input]).unwrap()[0])
            );
        }
    });
}

fn provider_transpose() {
    let probe = Probe::default();
    let runtime = runtime_with(CpuThreading::CallerOnly, native(&probe, false));
    runtime.enter(|| {
        let definition = add_mul(&runtime, 2, false);
        let x = transposed([40, 41], 0.0001);
        let y = ramp(&[40, 41], 0.0002);
        let z = ramp(&[40, 41], 0.0003);
        let inputs = [&x, &y, &z];
        let compiled = runtime
            .compile(
                &definition,
                CompileOptions::new().specialize(Specialization::Exact(
                    inputs.iter().map(|input| spec(input)).collect(),
                )),
            )
            .unwrap();
        let explanation = compiled.explain(&inputs).unwrap();

        assert_eq!(explanation.operands(), Operands::ProviderDefined(1));
        assert_eq!(explanation.staging_bytes(), 0);
        assert_eq!(explanation.operations(), Some(2 * 40 * 41));
        assert_eq!(explanation.logical_bytes(), 2 * 3 * 4 * 40 * 41);

        assert_eq!(
            bits(&compiled.apply(&inputs).unwrap()[0]),
            bits(&definition.apply_unfused(&runtime, &inputs).unwrap()[0])
        );
    });
}

fn pair(runtime: &Runtime, (left, right): (&Tensor, &Tensor)) -> Fusion {
    let mut builder = Fusion::builder(runtime);
    let left = builder.input(spec(left)).unwrap();
    let right = builder.input(spec(right)).unwrap();
    let first = builder
        .operation(Matmul::new(false, false), &[left, right])
        .unwrap()[0];
    let second = builder
        .operation(Matmul::new(false, false), &[left, right])
        .unwrap()[0];
    let output = builder.operation(Add, &[first, second]).unwrap()[0];
    builder.finish(&[output]).unwrap()
}

fn physical_region() {
    let runtime = traced_runtime(CpuFeatures::none(), 1, true);
    runtime.enter(|| {
        let left = ramp(&[3, 19], 0.001);
        let right = ramp(&[19, 17], 0.002);
        let definition = pair(&runtime, (&left, &right));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let explanation = compiled.explain(&[&left, &right]).unwrap();

        assert_eq!(explanation.operations(), Some(2 * 2 * 3 * 19 * 17 + 3 * 17));
        assert_eq!(
            explanation.logical_bytes(),
            2 * 4 * (3 * 19 + 19 * 17 + 3 * 17) + 3 * 17 * 12
        );
        assert_eq!(
            explanation.issued_bytes_estimate(),
            Some(2 * (2 * 3 * 19 * 17 * 4 + 3 * 17 * 4) + 3 * 17 * 12)
        );
        assert_eq!(explanation.operands(), Operands::Packed);
        assert_eq!(explanation.scratch_bytes(), Some(512));
        assert_eq!(explanation.launches(), Some(3));
        assert_eq!(explanation.cold_preparation_bytes(), Some(0));
        assert_eq!(explanation.transfer_bytes(), Some(0));

        assert_eq!(
            bits(&compiled.apply(&[&left, &right]).unwrap()[0]),
            bits(
                &definition
                    .apply_unfused(&runtime, &[&left, &right])
                    .unwrap()[0]
            )
        );

        let right = transposed([19, 17], 0.002);
        let definition = pair(&runtime, (&left, &right));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let explanation = compiled.explain(&[&left, &right]).unwrap();

        assert_eq!(explanation.operands(), Operands::StridedDirect(1));
        assert_eq!(explanation.staging_bytes(), 0);
        assert_eq!(explanation.cold_preparation_bytes(), Some(0));

        assert_eq!(
            explanation.issued_bytes_estimate(),
            Some(2 * (2 * 3 * 19 * 17 * 4 + 3 * 17 * 4) + 3 * 17 * 12)
        );
    });
}

fn physical_preparation() {
    let features = CpuFeatures::detect();
    let runtime = traced_runtime(features, 1, true);
    runtime.enter(|| {
        let left = ramp(&[65, 65], 0.001);
        let right = transposed([65, 65], 0.002);
        let definition = pair(&runtime, (&left, &right));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let explanation = compiled.explain(&[&left, &right]).unwrap();

        // The scalar/SSE incumbent does not pay a private pack for this shape.
        if features.avx2() {
            assert_eq!(
                explanation.cold_preparation_bytes(),
                Some(65 * 65 * 4 + 65 * 80 * 4)
            );
            assert_eq!(explanation.operands(), Operands::Prepared(1));
            assert_eq!(explanation.launches(), Some(4));
            assert_eq!(explanation.resident_launches(), Some(3));
            assert_eq!(explanation.resident_preparation_bytes(), Some(0));
            assert_eq!(
                explanation.scratch_bytes(),
                None,
                "input pack retention binds later"
            );
        } else {
            assert_eq!(explanation.cold_preparation_bytes(), Some(0));
            assert_eq!(explanation.operands(), Operands::StridedDirect(1));
        }

        assert!(explanation.binding_pending());
    });
}

struct UnknownMatmul;

// SAFETY: admission and execution delegate to the built-in scalar kernel. Only its
// optional configuration/work declaration is omitted, as allowed for providers.
unsafe impl crate::kernel::Kernel for UnknownMatmul {
    type Attributes = Matmul;

    fn supports(&self, attributes: &Matmul, signature: crate::kernel::KernelSignature<'_>) -> bool {
        crate::kernel::Kernel::supports(
            &crate::kernels::MatmulCpuScalarKernel,
            attributes,
            signature,
        )
    }

    fn run(
        &self,
        attributes: &Matmul,
        call: crate::kernel::KernelCall<'_>,
    ) -> Result<crate::kernel::KernelOutcome, TensorError> {
        crate::kernel::Kernel::run(&crate::kernels::MatmulCpuScalarKernel, attributes, call)
    }
}

#[test]
fn explained_unknown_physical_work_remains_unknown() {
    let runtime = runtime_with(CpuThreading::CallerOnly, |builder| {
        builder
            .register_kernel(
                crate::kernel::KernelSpec {
                    operation: crate::operation::OperationIdentity {
                        name: "matmul",
                        version: "1.0.0",
                    },
                    identity: crate::kernel::KernelIdentity {
                        name: "unknown-matmul-work",
                        version: "1",
                    },
                    provider: ProviderIdentity::of::<UnknownMatmul>("1"),
                    priority: i32::MIN,
                },
                UnknownMatmul,
            )
            .unwrap();
    });
    runtime.enter(|| {
        let left = ramp(&[3, 19], 0.001);
        let right = ramp(&[19, 17], 0.002);
        let definition = pair(&runtime, (&left, &right));
        let compiled = runtime.compile(&definition, CompileOptions::new()).unwrap();
        let explanation = compiled.explain(&[&left, &right]).unwrap();

        assert_eq!(explanation.operations(), Some(2 * 2 * 3 * 19 * 17 + 3 * 17));
        assert_eq!(explanation.launches(), Some(3));
        assert_eq!(explanation.issued_bytes_estimate(), None);
        assert_eq!(explanation.scratch_bytes(), None);
        assert_eq!(explanation.configuration().unwrap().work().dtype_bytes(), 0);

        let set = compiled.plan.compiled().unwrap();
        let selected = select(set, &runtime, &[&left, &right]).unwrap();

        assert_eq!(
            gate(set, &selected),
            (
                explanation.logical_bytes(),
                explanation.operations().unwrap(),
                explanation.workers()
            )
        );

        assert_eq!(
            bits(&compiled.apply(&[&left, &right]).unwrap()[0]),
            bits(
                &definition
                    .apply_unfused(&runtime, &[&left, &right])
                    .unwrap()[0]
            )
        );
    });
}

#[test]
fn explained_region_work_matches_selected_steps() {
    generated_repeated();
    tiled_repeated();
    provider_transpose();
    physical_region();
    physical_preparation();

    let runtime = runtime();
    runtime.enter(|| {
        let input = ramp(&[7], 0.001);
        let mut builder = Fusion::builder(&runtime);
        let slot = builder.input(spec(&input)).unwrap();
        let output = builder.operation(Exp, &[slot]).unwrap()[0];
        let definition = builder.finish(&[output]).unwrap();
        let binding = bind_nodes(&definition, vec![spec(&input)]).unwrap();
        let work = RegionWork::new(binding.region(&definition));

        assert_eq!(
            work.operations, None,
            "no core scalar arithmetic count for exp"
        );
        assert_eq!(work.facts.logical_bytes(), 7 * 8);
    });
}
