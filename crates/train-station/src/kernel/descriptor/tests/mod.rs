use std::mem::{align_of, offset_of, size_of};

use crate::kernel::descriptor::KernelDescriptor;

/// Selection reads `kernel`, `features`, `priority`, `requirements` and `op_index` of every
/// candidate: they share the first cache line of an aligned, three-line descriptor.
#[test]
fn the_kernel_descriptor_keeps_its_selection_fields_in_the_first_cache_line() {
    assert_eq!(align_of::<KernelDescriptor>(), 64);
    assert_eq!(size_of::<KernelDescriptor>(), 192);
    assert!(
        offset_of!(KernelDescriptor, kernel)
            + size_of::<Box<dyn crate::kernel::erased::ErasedKernel>>()
            <= 64
    );
    assert!(
        offset_of!(KernelDescriptor, features) + size_of::<Box<[crate::kernel::KernelFeature]>>()
            <= 64
    );
    assert!(offset_of!(KernelDescriptor, priority) + 4 <= 64);
    assert!(offset_of!(KernelDescriptor, op_index) + 4 <= 64);
    assert!(
        offset_of!(KernelDescriptor, requirements)
            + size_of::<(
                crate::operation::Numerics,
                crate::kernel::KernelDomain,
                bool,
                bool
            )>()
            <= 64
    );
}
