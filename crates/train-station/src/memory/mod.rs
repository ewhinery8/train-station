//! Host memory: allocation policy, pools and memory statistics.

mod headers;
pub(crate) mod packed;
mod policy;
mod pool;
mod scratch;
mod storage;
#[cfg(test)]
pub(crate) mod tests;
pub(crate) mod vm;
pub(crate) use scratch::RipTrack;
pub use vm::HostAllocatorKind;

pub use headers::Block;
pub use packed::{AllocationPlacement, NumaLocation, PackedCacheStats};
pub use policy::{MemoryPolicy, MemoryStats, PoolDiagnostics, RetentionMode};
pub use pool::AllocationRequest;
pub(crate) use pool::payload_alignment;
pub use pool::{DeviceFrame, Pool};
pub(crate) use storage::{Allocation, StorageBody, StorageLease};
