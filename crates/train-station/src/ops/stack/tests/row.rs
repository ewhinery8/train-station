//! Admission and prelaunch-failure controls for the explicitly selected Stack row schedule.

use crate::kernel::{
    ConfigurationQuery, ConfigurationSet, Kernel, KernelCall, KernelInput, KernelOutput,
    KernelSignature,
};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::stack::{StackCpuKernel, rows};
use crate::runtime::CPU_DEVICE;
use crate::{F32_DTYPE, I32_DTYPE};

fn candidates(layout: &Layout, dim: usize, mixed: bool) -> ConfigurationSet {
    let mut shape = layout.shape().to_vec();
    shape.insert(dim, 2);
    let output = Layout::from_shape(&shape, 4).unwrap();

    let inputs = [
        TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE),
        TensorSpec::new(
            if mixed {
                I32_DTYPE.identity()
            } else {
                F32_DTYPE.identity()
            },
            layout,
            CPU_DEVICE,
        ),
    ];

    let outputs = [TensorSpec::new(F32_DTYPE.identity(), &output, CPU_DEVICE)];
    let signature = KernelSignature {
        inputs: &inputs,
        outputs: &outputs,
        numerics: Numerics::STRICT,
    };
    let query = ConfigurationQuery::new(signature, None, 8);
    StackCpuKernel::<0>.configurations(&dim, query)
}

#[test]
fn stack_row_band_admission_bounds_the_pilot_domain() {
    for (shape, dim) in [
        ([2048, 256], 1),
        ([2049, 257], 1),
        ([3, 16385], 1),
        ([2, 16384], 1),
        ([1024, 16], 1),
        ([2048, 17], 1),
    ] {
        let layout = Layout::from_shape(&shape, 4).unwrap();
        let set = candidates(&layout, dim, false);
        let bands: Vec<_> = set
            .as_slice()
            .iter()
            .filter(|configuration| rows::is_row_band(configuration.identity().name()))
            .collect();

        assert!(!bands.is_empty());
        for configuration in bands {
            assert!(configuration.force_only());
            assert!(configuration.workers() as usize <= shape[0]);
            assert_eq!(configuration.resources().scratch_bytes(), 0);
            assert_eq!(configuration.work().flops(), 0);
        }
    }

    for (shape, dim) in [
        ([2048, 256], 0),
        ([2048, 256], 2),
        ([1, 65536], 1),
        ([2, 3], 1),
        ([1023, 16], 1),
        ([2048, 15], 1),
        ([65536, 1], 1),
        ([0, 65536], 1),
    ] {
        let layout = Layout::from_shape(&shape, 4).unwrap();
        assert!(
            candidates(&layout, dim, false)
                .as_slice()
                .iter()
                .all(|configuration| { !rows::is_row_band(configuration.identity().name()) })
        );
    }

    let packed = Layout::from_shape(&[2048, 256], 4).unwrap();
    let transposed = Layout::with_offset_strides(&[2048, 256], 0, &[4, 8192], 4).unwrap();
    for set in [
        candidates(&packed, 1, true),
        candidates(&transposed, 1, false),
    ] {
        assert!(
            set.as_slice()
                .iter()
                .all(|configuration| { !rows::is_row_band(configuration.identity().name()) })
        );
    }
}

#[test]
fn stack_row_band_denied_team_does_not_write() {
    let layout = Layout::from_shape(&[3, 16385], 4).unwrap();
    let output_layout = Layout::from_shape(&[3, 2, 16385], 4).unwrap();
    let configurations = candidates(&layout, 1, false);
    let configuration = configurations
        .as_slice()
        .iter()
        .copied()
        .find(|configuration| configuration.identity().name() == "stack-row-bands-team2")
        .unwrap();

    let source = vec![0u8; layout.numel() * 4];
    let mut destination = vec![0xa5; output_layout.numel() * 4];
    let input = TensorSpec::new(F32_DTYPE.identity(), &layout, CPU_DEVICE);
    let output = TensorSpec::new(F32_DTYPE.identity(), &output_layout, CPU_DEVICE);

    // SAFETY: initialized packed source, exclusive destination, exact capacities;
    // both input slots borrow the same read-only allocation for the joined call.
    let (inputs, mut outputs) = unsafe {
        (
            [KernelInput::new(input, source.as_ptr(), source.len()); 2],
            [KernelOutput::new(
                output,
                destination.as_mut_ptr(),
                destination.len(),
            )],
        )
    };

    let call =
        KernelCall::new(&inputs, &mut outputs, Numerics::STRICT).with_configuration(configuration);
    let error = StackCpuKernel::<0>.run(&1, call).unwrap_err();

    assert_eq!(error.kind(), crate::ErrorKind::Catalog);
    assert!(destination.iter().all(|byte| *byte == 0xa5));
    assert!(source.iter().all(|byte| *byte == 0));
}
