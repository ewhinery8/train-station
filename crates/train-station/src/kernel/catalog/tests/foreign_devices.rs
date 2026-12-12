//! Check the actual frozen CPU descriptors independently of per-operation inference.

use crate::dtype::F32_DTYPE;
use crate::kernel::catalog::eligible::{eligible_kernels, is_eligible};
use crate::kernel::{ConfigurationQuery, KernelSignature};
use crate::layout::Layout;
use crate::operation::{Arity, Numerics, TensorSpec};
use crate::runtime::{
    BuiltinCpuProvider, CPU_DEVICE, CpuExecutionOptions, CpuThreading, MemoryDomain, Runtime,
};

#[test]
fn every_builtin_kernel_rejects_foreign_input_and_output_specs() {
    let runtime = Runtime::builder()
        .cpu_execution(CpuExecutionOptions::new().with_threading(CpuThreading::CallerOnly))
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let catalog = runtime.catalog();
    assert!(!catalog.operations().is_empty());
    assert!(!catalog.kernels().is_empty());
    assert!(catalog.kernels().iter().all(|kernel| kernel.requires_cpu()));

    let mut checked = 0;
    for shape in [&[][..], &[0][..], &[2][..]] {
        let layout = Layout::from_shape(shape, 4).unwrap();
        let cpu = TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE);
        for memory_domain in [
            MemoryDomain::Host,
            MemoryDomain::Device,
            MemoryDomain::Managed,
        ] {
            let foreign = TensorSpec {
                device: (CPU_DEVICE)
                    .with_context("foreign-context")
                    .with_memory_domain(memory_domain),
                ..cpu
            };

            for operation in catalog.operations() {
                let minimum = match operation.input_arity() {
                    Arity::Exact(count) | Arity::AtLeast(count) => count as usize,
                };
                let maximum = minimum
                    + if matches!(operation.input_arity(), Arity::AtLeast(_)) {
                        2
                    } else {
                        0
                    };

                for count in minimum..=maximum {
                    let mut inputs = vec![cpu; count];
                    let mut outputs = vec![cpu; operation.aliases().len()];

                    for position in 0..inputs.len() + outputs.len() {
                        if position < inputs.len() {
                            inputs[position] = foreign;
                        } else {
                            outputs[position - inputs.len()] = foreign;
                        }

                        let signature = KernelSignature {
                            inputs: &inputs,
                            outputs: &outputs,
                            numerics: Numerics::STRICT,
                        };

                        for &index in operation.all_candidates() {
                            let kernel = &catalog.kernels()[index as usize];
                            assert!(
                                !kernel.devices_permitted(signature),
                                "{:?}",
                                kernel.identity()
                            );
                            assert!(
                                !is_eligible(catalog, kernel, (&(), signature)),
                                "{:?}",
                                kernel.identity()
                            );
                            checked += 1;
                        }

                        assert!(
                            eligible_kernels(catalog, (operation.id(), &()), signature).is_empty()
                        );

                        if position < inputs.len() {
                            inputs[position] = cpu;
                        } else {
                            outputs[position - inputs.len()] = cpu;
                        }
                    }
                }
            }
        }
    }

    assert!(checked > 0);
}

#[test]
fn missing_kernel_classifies_foreign_inputs_and_outputs_as_device_errors() {
    // A catalog without kernels: only the CPU device is registered.
    let mut builder = Runtime::builder();
    builder.register_device(CPU_DEVICE).unwrap();
    let runtime = builder.build().unwrap();
    let layout = Layout::from_shape(&[1], 4).unwrap();
    let cpu = TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE);
    let foreign = TensorSpec {
        device: (CPU_DEVICE)
            .with_name("cuda")
            .with_memory_domain(MemoryDomain::Device),
        ..cpu
    };

    for (input, output, kind) in [
        (cpu, cpu, crate::ErrorKind::Catalog),
        (foreign, cpu, crate::ErrorKind::Device),
        (cpu, foreign, crate::ErrorKind::Device),
    ] {
        let inputs = [input];
        let outputs = [output];
        let query = ConfigurationQuery::new(
            KernelSignature {
                inputs: &inputs,
                outputs: &outputs,
                numerics: Numerics::STRICT,
            },
            None,
            1,
        );

        let error =
            super::super::rank_candidates(runtime.catalog(), (&[], &[], &(), query), |_| false)
                .err()
                .expect("a missing device implementation is refused");

        assert_eq!(error.kind(), kind);
        assert_eq!(error.message(), "no eligible kernel");
    }
}
