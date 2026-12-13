//! Native reference C ABI tags and `#[repr(C)]` descriptor mirrors.

use std::mem::size_of;

pub const ABI_VERSION: u32 = 6;
pub const STATUS_OK: i32 = 0;
pub const STATUS_INVALID: i32 = 1;
pub const STATUS_UNSUPPORTED: i32 = 2;
pub const STATUS_EXCEPTION: i32 = 3;
pub const PART_METADATA: u32 = 1;
pub const PART_VALUES: u32 = 2;
#[cfg(test)]
pub const PART_TIMED_OBSERVATION: u32 = 3;
pub const DTYPE_F32: u32 = 1;
pub const DTYPE_BOOL: u32 = 2;
pub const DTYPE_I64: u32 = 3;
pub const DTYPE_F64: u32 = 4;
pub const DTYPE_I8: u32 = 5;
pub const DTYPE_U8: u32 = 6;
pub const DTYPE_I16: u32 = 7;
pub const DTYPE_U16: u32 = 8;
pub const DTYPE_I32: u32 = 9;
pub const DTYPE_U32: u32 = 10;
pub const DTYPE_U64: u32 = 11;
/// Reserved: LibTorch has no 128-bit integer. The shim answers a descriptor naming these
/// `STATUS_UNSUPPORTED`; the exact oracle covers the rows.
pub const DTYPE_I128: u32 = 12;
pub const DTYPE_U128: u32 = 13;
pub const DTYPE_F16: u32 = 14;
pub const DTYPE_BF16: u32 = 15;
pub const DTYPE_C64: u32 = 16;
pub const DTYPE_C128: u32 = 17;
pub const DEVICE_CPU: u32 = 1;
pub const DEVICE_CUDA: u32 = 2;
pub const MATH_STRICT: u32 = 1;
pub const RUN_FORWARD: u32 = 1;
pub const RUN_VJP: u32 = 2;
/// Forward on prepared inputs with no per-run clone or host copy.
pub const RUN_FORWARD_TIMED: u32 = 3;
pub const RUN_PREPARE_TRACKED: u32 = 4;
pub const RUN_FORWARD_BACKWARD_TIMED: u32 = 5;
pub const RUN_BACKWARD_PREPARE: u32 = 6;
pub const RUN_BACKWARD_TIMED: u32 = 7;
pub const RUN_RETAINED_PREPARE: u32 = 8;
pub const RUN_RETAINED_TIMED: u32 = 9;
#[cfg(test)]
pub const RUN_TIMED_OBSERVATION: u32 = 10;
pub const RUN_MIXED_FLOOR_COMPLETED: u32 = 11;
#[cfg(test)]
pub const RUN_MIXED_FLOOR_OBSERVATION: u32 = 12;
#[cfg(test)]
pub const RUN_DIV_TRUNC_ACCUMULATE: u32 = 13;
pub const RUN_DIV_TRUNC_COMPLETED: u32 = 14;
pub const RUN_PREPARE_TRACKED_SEEDED: u32 = 19;
pub const RUN_BACKWARD_PREPARE_SEEDED: u32 = 20;
pub const RUN_RETAINED_PREPARE_SEEDED: u32 = 21;
pub const RUN_FORWARD_CAPTURE: u32 = 22;
pub const RUN_FORWARD_BACKWARD_CAPTURE: u32 = 23;
pub const RUN_BACKWARD_CAPTURE: u32 = 24;
pub const RUN_RETAINED_CAPTURE: u32 = 25;
pub const RUN_FORWARD_COMPLETED: u32 = 26;
pub const RUN_FORWARD_BACKWARD_COMPLETED: u32 = 27;
pub const RUN_BACKWARD_COMPLETED: u32 = 28;
pub const RUN_RETAINED_COMPLETED: u32 = 29;
pub const RUN_PREPARE_FORWARD_TRACKED: u32 = 30;
pub const RUN_STATEFUL_RESET: u32 = 31;
pub const RUN_STATEFUL_INVOKE: u32 = 32;
pub const RUN_STATEFUL_CAPTURE: u32 = 33;
pub const RUN_STATEFUL_OBSERVE: u32 = 34;
#[cfg(test)]
pub const RUN_DIV_TRUNC_OBSERVATION: u32 = 15;
/// Wire tag. `u32::MAX` means the shim did not set a kind.
pub const KIND_UNSET: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ErrorBuffer {
    pub(super) bytes: *mut u8,
    pub(super) capacity: u64,
    pub(super) written: u64,
    pub(super) required: u64,
    pub(super) kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConfigurationDescriptor {
    pub abi_version: u32,
    pub struct_size: u32,
    pub device_kind: u32,
    pub thread_count: u32,
    pub math_mode: u32,
}

impl ConfigurationDescriptor {
    /// F32 CUDA Add/Matmul on ordinal zero; completed-work native calls fence.
    #[inline]
    pub const fn cuda_threads(thread_count: u32) -> Self {
        Self {
            device_kind: DEVICE_CUDA,
            ..Self::cpu_threads(thread_count)
        }
    }

    #[inline]
    pub const fn cpu() -> Self {
        Self::cpu_threads(1)
    }

    /// CPU context whose `at::set_num_threads` equals `thread_count` (≥ 1).
    #[inline]
    pub const fn cpu_threads(thread_count: u32) -> Self {
        Self {
            abi_version: ABI_VERSION,
            struct_size: size_of::<Self>() as u32,
            device_kind: DEVICE_CPU,
            thread_count,
            math_mode: MATH_STRICT,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TensorDescriptor {
    pub(in crate::worker) abi_version: u32,
    pub(in crate::worker) struct_size: u32,
    pub(in crate::worker) dtype: u32,
    pub(in crate::worker) rank: u32,
    pub(in crate::worker) shape: *const i64,
    pub(in crate::worker) byte_strides: *const i64,
    pub(in crate::worker) byte_offset: u64,
    pub(in crate::worker) storage: *const u8,
    pub(in crate::worker) storage_bytes: u64,
    pub(in crate::worker) requires_grad: u32,
    /// Identical keys share one cloned storage buffer (views / aliases).
    pub(in crate::worker) storage_key: u32,
    /// Identical keys share one autograd leaf for VJP accumulation.
    pub(in crate::worker) leaf_key: u32,
    /// Rank of the storage leaf. Views are rebuilt on this shape.
    pub(in crate::worker) base_rank: u32,
    /// Row-major storage-leaf shape. Null only when `base_rank` is 0.
    pub(in crate::worker) base_shape: *const i64,
    /// Zero keeps the generic strided import; one preserves a recorded Expand recipe.
    pub(in crate::worker) view_kind: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct CaseDescriptor {
    pub(in crate::worker) abi_version: u32,
    pub(in crate::worker) struct_size: u32,
    pub(in crate::worker) recipe_id: u32,
    pub(in crate::worker) input_count: u32,
    pub(in crate::worker) inputs: *const TensorDescriptor,
    pub(in crate::worker) attributes: *const u8,
    pub(in crate::worker) attributes_bytes: u64,
}
