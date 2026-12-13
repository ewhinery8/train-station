//! Every path and setup the failing examples below use compiles without the violating line:
//!
//! ```no_run
//! use std::rc::Rc;
//! use train_station::runtime::{CpuExecutionOptions, CpuExecutor, ExecutionGrant};
//! use train_station::{GradGuard, Runtime, Tensor};
//!
//! fn require_send<T: Send>() {}
//! fn require_sync<T: Sync>() {}
//! fn named<T>() {}
//! named::<Tensor>();
//! named::<Runtime>();
//! named::<GradGuard>();
//! named::<ExecutionGrant>();
//! require_send::<CpuExecutionOptions>();
//! require_sync::<CpuExecutionOptions>();
//!
//! let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
//! let local = Rc::new(1usize);
//! let value = *local;
//! executor
//!     .scoped(2, |parent| {
//!         let child = parent.exact_team(parent.client(), 2).unwrap();
//!         child.run(|_| {}).unwrap();
//!         let child = parent.exact_team(parent.client(), 1).unwrap();
//!         child.place_serial(|| 42usize).unwrap();
//!         child.place_serial(move || value).unwrap()
//!     })
//!     .unwrap();
//! ```
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<train_station::Tensor>();
//! ```
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<train_station::Runtime>();
//! ```
//!
//! ```compile_fail
//! fn require_sync<T: Sync>() {}
//! require_sync::<train_station::Tensor>();
//! ```
//!
//! ```compile_fail
//! fn require_sync<T: Sync>() {}
//! require_sync::<train_station::Runtime>();
//! ```
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<train_station::GradGuard>();
//! ```
//!
//! ```compile_fail
//! fn require_send<T: Send>() {}
//! require_send::<train_station::runtime::ExecutionGrant>();
//! ```
//!
//! ```compile_fail
//! fn require_sync<T: Sync>() {}
//! require_sync::<train_station::runtime::ExecutionGrant>();
//! ```
//!
//! ```compile_fail
//! use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
//! let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
//! let child = executor
//!     .scoped(2, |parent| parent.exact_team(parent.client(), 2))
//!     .unwrap()
//!     .unwrap();
//! child.run(|_| {});
//! ```
//!
//! ```compile_fail
//! use std::rc::Rc;
//! use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
//! let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
//! executor
//!     .scoped(2, |parent| {
//!         let child = parent.exact_team(parent.client(), 1).unwrap();
//!         child.place_serial(|| Rc::new(42usize))
//!     })
//!     .unwrap()
//!     .unwrap();
//! ```
//!
//! ```compile_fail
//! use std::rc::Rc;
//! use train_station::runtime::{CpuExecutionOptions, CpuExecutor};
//! let executor = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(2)).unwrap();
//! let local = Rc::new(1usize);
//! executor
//!     .scoped(2, |parent| {
//!         let child = parent.exact_team(parent.client(), 1).unwrap();
//!         child.place_serial(move || *local)
//!     })
//!     .unwrap()
//!     .unwrap();
//! ```
