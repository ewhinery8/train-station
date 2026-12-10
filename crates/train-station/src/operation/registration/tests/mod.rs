pub(super) mod complex;

use crate::operation::registration::OperationDescriptor;

/// The catalog indexes descriptors by their size: three cache lines, and the domain split
/// stores its position in padding the descriptor already had.
#[test]
fn the_operation_descriptor_is_three_aligned_cache_lines() {
    assert_eq!(std::mem::size_of::<OperationDescriptor>(), 192);
    assert_eq!(std::mem::align_of::<OperationDescriptor>(), 64);
}
