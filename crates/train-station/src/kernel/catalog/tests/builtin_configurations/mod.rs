//! Metadata-only regression coverage of the installed CPU schedules.

use std::any::Any;
use std::rc::Rc;

use crate::dtype::{Dtype, NumericKind};
use crate::kernel::{
    ConfigurationParts, ConfigurationQuery, KernelConfiguration, KernelDescriptor, KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{Arity, InvocationAttributes, OperationDescriptor, TensorSpec};
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, CpuFeatures, DeferralPolicy, Runtime};

mod fixtures;

#[test]
fn every_builtin_kernel_configuration_constructs() {
    for features in [
        CpuFeatures::NONE,
        CpuFeatures::NONE.with_sse2(true),
        CpuFeatures::NONE
            .with_sse2(true)
            .with_avx2(true)
            .with_fma(true),
        CpuFeatures::ALL,
    ] {
        let runtime = Runtime::builder()
            .cpu_features(features)
            .install(BuiltinCpuProvider)
            .expect("builtin registration")
            .build()
            .expect("builtin catalog freezes");

        // These fixtures capture large recipes for metadata, without executing them.
        runtime.set_deferral_policy(DeferralPolicy::unbounded());
        let fixtures = runtime.enter(|| fixtures::attributes(&runtime));
        let catalog = runtime.catalog();
        let mut seen = vec![false; catalog.kernels().len()];
        let mut count = 0;

        for operation in catalog.operations() {
            let matching: Vec<_> = fixtures
                .iter()
                .filter(|fixture| {
                    fixture.attributes.as_any().type_id() == operation.attributes_type()
                })
                .collect();
            assert!(
                !matching.is_empty(),
                "missing attributes: {:?}",
                operation.identity()
            );

            for fixture in matching {
                for dtype in catalog.dtypes() {
                    if fixture.bound_inputs.as_ref().is_some_and(Vec::is_empty)
                        && dtype.identity() != catalog.dtypes()[0].identity()
                    {
                        continue;
                    }

                    for inputs in fixture.inputs(operation, dtype) {
                        let inputs: Vec<_> = inputs.iter().map(TensorSpec::as_borrowed).collect();
                        let Ok(outputs) = operation.infer(fixture.attributes.as_any(), &inputs)
                        else {
                            continue;
                        };
                        let outputs = outputs.into_consist();
                        let outputs: Vec<_> = outputs
                            .as_ref()
                            .iter()
                            .map(TensorSpec::as_borrowed)
                            .collect();

                        for &index in operation.all_candidates() {
                            let kernel = &catalog.kernels()[index as usize];
                            if !kernel.features_enabled(catalog.disabled_kernel_features()) {
                                continue;
                            }

                            let signature = KernelSignature {
                                inputs: &inputs,
                                outputs: &outputs,
                                numerics: kernel.required_numerics(),
                            };

                            if !kernel.supports(fixture.attributes.as_any(), signature) {
                                continue;
                            }

                            seen[index as usize] = true;
                            count += check_queries(kernel, fixture.attributes.as_any(), signature);
                        }
                    }
                }
            }
        }

        let missing: Vec<_> = catalog
            .kernels()
            .iter()
            .zip(seen)
            .filter_map(|(kernel, seen)| {
                (!seen && kernel.features_enabled(catalog.disabled_kernel_features()))
                    .then_some((kernel.operation(), kernel.identity()))
            })
            .collect();
        assert!(
            missing.is_empty(),
            "kernels without a supported fixture: {missing:?}"
        );
        assert!(count > 0, "configuration coverage must be nonempty");
    }
}

fn check_queries(
    kernel: &KernelDescriptor,
    attributes: &dyn Any,
    signature: KernelSignature<'_>,
) -> usize {
    let mut count = 0;

    for workers in [1, 4] {
        // No hardware cap: even a one-core verification host checks team metadata.
        let query = ConfigurationQuery::new(signature, None, workers);
        let seed = kernel.configurations(attributes, query);

        for &configuration in seed.as_slice() {
            check_configuration(configuration, workers, kernel);
            count += 1;
        }

        // Opaque kernels advertise no schedules; their serial fallback is checked too.
        if seed.is_empty() {
            check_configuration(KernelConfiguration::OPAQUE, workers, kernel);
            count += 1;
        }

        for page in 0..=u8::MAX {
            let proposed = kernel.configurations(attributes, query.proposing(page));
            for &configuration in proposed.as_slice() {
                check_configuration(configuration, workers, kernel);
                count += 1;
            }

            if proposed.omitted() == 0 {
                break;
            }
            assert_ne!(page, u8::MAX, "finite proposals: {:?}", kernel.identity());
        }
    }

    count
}

fn check_configuration(
    configuration: KernelConfiguration,
    workers: u32,
    kernel: &KernelDescriptor,
) {
    let parts = configuration_parts(configuration);
    assert_eq!(
        usize::from(parts.work.lane_width()),
        parts.isa.lanes(usize::from(parts.work.dtype_bytes())),
        "lane width: {:?}: {configuration:?}",
        kernel.identity(),
    );
    assert!(
        configuration.workers() <= workers,
        "{:?}: {configuration:?}",
        kernel.identity()
    );

    let rebuilt = KernelConfiguration::try_new(parts)
        .unwrap_or_else(|error| panic!("{:?}: {configuration:?}: {error}", kernel.identity()));
    assert_eq!(rebuilt.parameters(), configuration.parameters());
    assert_eq!(rebuilt.work(), configuration.work());
    assert_eq!(rebuilt.resources(), configuration.resources());
}

fn configuration_parts(configuration: KernelConfiguration) -> ConfigurationParts {
    let parameters = configuration.parameters();
    ConfigurationParts {
        identity: configuration.identity(),
        resources: configuration.resources(),
        isa: configuration.isa(),
        tail: configuration.tail(),
        packing: configuration.packing(),
        traversal: configuration.traversal(),
        replay: configuration.replay(),
        tiles: (
            parameters.tile_m(),
            parameters.tile_n(),
            parameters.tile_k(),
        ),
        mr: parameters.mr(),
        nr: parameters.nr(),
        partition: parameters.partition(),
        work: configuration.work(),
    }
}

#[test]
fn configuration_construction_rejects_an_injected_lane_width() {
    let mut parts = configuration_parts(KernelConfiguration::OPAQUE);
    parts.work = crate::kernel::WorkFacts::analytical((0, 0, 0, 0), (8, 2, 2), false);
    parts.isa = crate::kernel::IsaLane::Avx2;

    let error = KernelConfiguration::try_new(parts).unwrap_err();
    assert_eq!(error.kind(), crate::ErrorKind::Catalog);
    assert_eq!(error.to_string(), "lane width does not match the isa");

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin registration")
        .build()
        .expect("builtin catalog");

    let invalid = KernelConfiguration::OPAQUE.with_work(parts.work);
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        check_configuration(invalid, 1, &runtime.catalog().kernels()[0]);
    }));

    assert!(
        rejected.is_err(),
        "the enumeration checker must reject the fault"
    );
}

struct Fixture {
    attributes: InvocationAttributes,
    bound_inputs: Option<Vec<TensorSpec>>,
}

impl Fixture {
    fn new<A: Clone + Send + Sync + 'static>(attributes: A) -> Self {
        Self {
            attributes: InvocationAttributes::capture(&attributes),
            bound_inputs: None,
        }
    }

    fn captured(runtime: &Runtime, tensor: crate::Tensor) -> Self {
        let mut value = Rc::clone(tensor.value());

        loop {
            let execution = value.execution().expect("deferred operation");
            if execution.dispatched_operation().is_some() {
                let executable = runtime
                    .capture_executable(execution, false)
                    .expect("capture fixture");
                return Self {
                    attributes: executable.plan().attributes.clone(),
                    bound_inputs: Some(executable.plan().inputs().to_vec()),
                };
            }

            // Shape-preserving VJP reductions can return a view of the private operation.
            let mut inputs = Vec::new();
            assert!(value.defer_inputs(&mut inputs, 1), "one pure view input");
            assert_eq!(inputs.len(), 1, "one pure view input");
            value = inputs.pop().unwrap();
        }
    }

    fn inputs(&self, operation: &OperationDescriptor, dtype: &Dtype) -> Vec<Vec<TensorSpec>> {
        let mut fixtures = Vec::new();

        if let Some(bound) = &self.bound_inputs {
            fixtures.push(
                bound
                    .iter()
                    .map(|spec| {
                        let mut spec = spec.clone();
                        // Preserve index/mask operands while varying the value dtype.
                        if bound.first().is_some_and(|first| first.dtype == spec.dtype) {
                            spec.dtype = dtype.identity();
                            spec.layout =
                                Layout::from_shape(spec.shape(), dtype.element_stride()).unwrap();
                        }
                        spec
                    })
                    .collect(),
            );
            if bound.is_empty() {
                return fixtures;
            }
        }

        let counts = match operation.input_arity() {
            Arity::Exact(count) => usize::from(count)..=usize::from(count),
            // Affine normalizations and masked attention need three/four operands.
            Arity::AtLeast(count) => usize::from(count)..=usize::from(count).max(4),
        };

        for count in counts {
            for shape in [
                &[][..],
                &[0][..],
                &[3][..],
                &[0, 3][..],
                &[3, 0][..],
                &[2, 2][..],
                &[3, 3][..],
                &[65_536, 3][..],
                &[2048, 2048][..],
                &[2, 3, 3][..],
                &[4, 64, 64][..],
                &[1, 4, 64, 64][..],
            ] {
                fixtures.extend(shaped_inputs(shape, dtype, count));
            }
        }

        if operation.identity().name != "cast"
            && let Some(&axis) = self.attributes.as_any().downcast_ref::<usize>()
        {
            // Public axis methods wrap the dimension before recording the operation.
            fixtures.retain(|inputs| {
                let rank = inputs[0].rank();
                if operation.identity().name == "stack" {
                    axis <= rank
                } else {
                    axis < rank.max(1)
                }
            });
        }
        fixtures
    }
}

fn shaped_inputs(shape: &[usize], dtype: &Dtype, count: usize) -> Vec<Vec<TensorSpec>> {
    let dense = |shape, dtype: &Dtype| {
        TensorSpec::new(
            dtype.identity(),
            Layout::from_shape(shape, dtype.element_stride()).unwrap(),
            CPU_DEVICE,
        )
    };

    let base = dense(shape, dtype);
    let mut fixtures = vec![vec![base.clone(); count]];

    if count > 1 {
        let trailing = &shape[shape.len().saturating_sub(1)..];

        for auxiliary in [NumericKind::Bool.dtype(), NumericKind::I64.dtype(), dtype] {
            for auxiliary_shape in [
                shape,
                &shape[..shape.len().saturating_sub(1)],
                trailing,
                &[],
            ] {
                let mut inputs = vec![base.clone(); count];
                inputs[1] = dense(auxiliary_shape, auxiliary);
                fixtures.push(inputs);
            }
        }

        let mut inputs = vec![base.clone(); count];
        inputs[0] = dense(&[], dtype);
        fixtures.push(inputs);

        if count > 2 {
            let mut inputs = vec![base.clone(); count];
            inputs[1..].fill(dense(trailing, dtype));
            fixtures.push(inputs);
            let mut inputs = vec![base.clone(); count];
            inputs[2] = dense(trailing, dtype);
            fixtures.push(inputs.clone());
            inputs[1] = dense(
                &shape[..shape.len().saturating_sub(1)],
                NumericKind::I64.dtype(),
            );
            fixtures.push(inputs);
        }
    }

    if shape.len() == 2 {
        let strides = [
            dtype.element_stride() as isize,
            (shape[0] * dtype.element_stride()) as isize,
        ];
        let strided = TensorSpec::new(
            dtype.identity(),
            Layout::with_offset_strides(shape, 0, &strides, dtype.element_stride()).unwrap(),
            CPU_DEVICE,
        );
        fixtures.push(vec![strided; count]);
    }

    fixtures
}
