//! Raw-bit native gather across forward weight channels into canonical B panels.

use super::{Kind, Task};

impl Task<'_> {
    /// # Safety
    /// `destination` owns `count` F32 slots, every requested weight column is in
    /// bounds, and the caller captured actual permitted AVX2 support.
    pub unsafe fn pack_native_right(
        self,
        (group, k): (usize, [usize; 3]),
        (column, count, destination): (usize, usize, *mut f32),
    ) -> bool {
        if self.kind != Kind::Forward {
            return false;
        }

        let coordinates = [
            group * (self.geometry.weight[0] / self.geometry.groups) + column,
            k[0],
            k[1],
            k[2],
        ];
        let offset = coordinates.into_iter().zip(self.right.strides).fold(
            0isize,
            |offset, (coordinate, stride)| {
                offset.wrapping_add((coordinate as isize).wrapping_mul(stride))
            },
        );
        let source = self.right.address.wrapping_offset(offset);

        // SAFETY: the forward weight window and exclusive destination prefix
        // cover every active gather lane; partial panels never read padding.
        unsafe {
            crate::ops::shared::native_pack::copy(
                source,
                destination,
                (count, self.right.strides[0]),
            )
        }
    }
}
