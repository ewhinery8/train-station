//! Checked logical index-to-storage maps.
//!
//! Axis arrays are fields of this heap-resident object when a `Value` stores
//! the layout. They are not the calling thread's stack. Rank ≤ 8 stays in the
//! object so millions of typical tensors do not each allocate.

mod axes;
mod cursor;
mod slice_range;
mod strided;
mod views;
mod walk;

pub use slice_range::SliceRange;
pub use strided::Layout;

pub(crate) use cursor::LogicalCursor;
pub(crate) use views::{wrap_dim, wrap_dim_for};
pub(crate) use walk::{LogicalCopy, copy_logical, visit_logical_offsets};

#[cfg(test)]
mod tests;
