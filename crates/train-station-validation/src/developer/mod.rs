//! Timed workloads for the public extension and I/O surface: fusion providers, generators,
//! optimizers, structured fusion, persistence, device queues and CUDA kernels.

pub(crate) mod binary;
pub(crate) mod cuda;
pub(crate) mod device;
pub mod fusion;
pub mod generator;
pub(crate) mod json;
pub mod optimizer;
pub(crate) mod storage;
pub mod structured;
