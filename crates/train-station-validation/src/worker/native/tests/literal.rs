//! Actual native C ABI literal-input import/export and tracking gates.

use super::super::super::ffi::ConfigurationDescriptor;
use super::super::{
    ABI_VERSION, CaseDescriptor, NativeContext, RunDescriptor, export_tensor, owned_literal_inputs,
    size_of,
};
#[test]
fn literal_timed_descriptor_import_preserves_bits_and_ticket_tracking() {
    let (request, ticket, expected) = super::super::super::timed::literal_test_request();
    let fixture = super::super::super::timed::literal_matmul_fixture(&request, ticket)
        .unwrap()
        .unwrap();

    let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(1)).unwrap();
    for tracking in [0u8, 1, 2, 3] {
        let owned = owned_literal_inputs(&fixture, tracking).unwrap();
        for (index, descriptor) in owned.descriptors.iter().enumerate() {
            let tracked = tracking & (1 << index) != 0;
            assert_eq!(descriptor.requires_grad, u32::from(tracked));
            assert_eq!(
                descriptor.leaf_key,
                if tracked { index as u32 + 1 } else { 0 }
            );

            // Existing Copy recipe takes destination and source; both bind this source
            // for a raw native import/clone/export transport probe, without arithmetic.
            let inputs = [*descriptor, *descriptor];
            let case = context
                .prepare(&CaseDescriptor {
                    abi_version: ABI_VERSION,
                    struct_size: size_of::<CaseDescriptor>() as u32,
                    recipe_id: super::super::super::RecipeId::Copy.as_u32(),
                    input_count: 2,
                    inputs: inputs.as_ptr(),
                    attributes: std::ptr::null(),
                    attributes_bytes: 0,
                })
                .unwrap();

            let result = case.run(&RunDescriptor::forward()).unwrap();
            let (shape, bytes) = export_tensor(&result, 0).unwrap();

            assert_eq!(shape, [2, 2]);
            assert_eq!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|bytes| u32::from_le_bytes(*bytes))
                    .collect::<Vec<_>>(),
                expected[index]
            );
        }
    }
}

#[test]
fn literal_mlp_imports_more_than_eight_untracked_native_inputs() {
    let (request, _) = super::super::super::timed::literal_mlp_request();
    let fixture =
        super::super::super::timed::literal_workload_fixture(&request, request.timing().unwrap())
            .unwrap()
            .unwrap();
    let owned = owned_literal_inputs(&fixture, 0).unwrap();
    assert_eq!(owned.descriptors.len(), 20);

    for (descriptor, base) in owned.descriptors.iter().zip(fixture.bases()) {
        assert_eq!((descriptor.requires_grad, descriptor.leaf_key), (0, 0));
        assert_eq!(descriptor.storage_bytes as usize, base.bytes().len());

        // SAFETY: owned retains every initialized input buffer for this comparison.
        let bytes = unsafe {
            std::slice::from_raw_parts(descriptor.storage, descriptor.storage_bytes as usize)
        };
        assert_eq!(bytes, base.bytes());
    }

    let tracked = owned_literal_inputs(&fixture, u8::MAX).unwrap();
    for (ordinal, descriptor) in tracked.descriptors.iter().enumerate() {
        assert_eq!(descriptor.requires_grad, u32::from(ordinal < 8));
    }
}
