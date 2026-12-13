//! External provider schedules are constructed, forced, and executed.

use train_station::kernel::{
    CandidateAdmission, ConfigurationIdentity, ConfigurationParts, ConfigurationSet, IsaLane,
    KernelConfiguration, PackingChoice, PartitionMode, ResourceRequirements, TailStrategy,
    Traversal, WorkFacts,
};

#[cfg(feature = "parallel")]
mod parallel_support;
#[cfg(feature = "parallel")]
pub use parallel_support::*;
#[cfg(feature = "parallel")]
pub use std::sync::atomic::Ordering;
#[cfg(feature = "parallel")]
pub use train_station::kernel::DispatchMode;
#[cfg(feature = "parallel")]
pub use train_station::runtime::{AffinityPolicy, CpuExecutionOptions};
#[cfg(feature = "parallel")]
pub use train_station::{BuiltinCpuProvider, Runtime, Tensor};

#[cfg(feature = "parallel")]
mod exact_replay;
mod requirements;
#[cfg(feature = "parallel")]
mod selection;
mod teams;

#[test]
fn device_identity_builders_preserve_distinct_context_instances() {
    use train_station::ErrorKind;
    use train_station::runtime::{DeviceIdentity, MemoryDomain};

    let identity = DeviceIdentity::new("placeholder", "0", "placeholder")
        .with_name("external-device")
        .with_version("1")
        .with_context("runtime-context")
        .with_memory_domain(MemoryDomain::Device)
        .with_context_instance(41);

    assert_eq!(identity.name(), "external-device");
    assert_eq!(identity.version(), "1");
    assert_eq!(identity.context(), "runtime-context");
    assert_eq!(identity.memory_domain(), MemoryDomain::Device);
    assert_eq!(identity.context_instance(), 41);

    let mut builder = train_station::Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap();
    let first = builder.register_device(identity).unwrap();
    let second_identity = identity.with_context_instance(42);
    let second = builder.register_device(second_identity).unwrap();
    assert_ne!(first, second);
    assert_eq!(first.identity(), identity);
    assert_eq!(second.identity(), second_identity);
    assert_eq!(
        builder.register_device(identity).unwrap_err().kind(),
        ErrorKind::Catalog
    );

    let runtime = builder.build().unwrap();
    assert!(runtime.catalog().devices().contains(&first));
    assert!(runtime.catalog().devices().contains(&second));
}
