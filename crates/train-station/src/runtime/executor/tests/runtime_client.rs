//! Runtime registration authority and provider constraints through public handles.

use std::sync::{Arc, Barrier};
use std::thread;

use crate::error::{ErrorKind, TensorError};
use crate::runtime::admission::clients::CLIENT_CHUNK;
use crate::runtime::{
    AdmissionPriority, AdmissionRequest, BuiltinCpuProvider, CpuExecutionOptions, CpuExecutor,
    CpuPreparation, CpuThreading, Provider, Runtime, RuntimeBuilder,
};
use crate::tensor::Tensor;

struct NeedsHelpers;

impl Provider for NeedsHelpers {
    fn install(&self, _builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        Ok(())
    }

    fn requires_library_helpers(&self) -> bool {
        true
    }
}

fn options(workers: u32) -> CpuExecutionOptions {
    CpuExecutionOptions::new().with_max_workers(workers)
}

fn executor() -> Arc<CpuExecutor> {
    Arc::new(CpuExecutor::try_new(options(2)).expect("executor"))
}

fn runtime(executor: &Arc<CpuExecutor>, requires_helpers: bool) -> Runtime {
    let mut builder = Runtime::builder()
        .cpu_executor(Arc::clone(executor))
        .cpu_execution(options(2))
        .install(BuiltinCpuProvider)
        .expect("builtin");
    if requires_helpers {
        builder = builder.install(NeedsHelpers).expect("helpers");
    }
    builder.build().expect("runtime")
}

fn assert_catalog_error(result: Result<(), TensorError>) {
    assert_eq!(result.expect_err("refused").kind(), ErrorKind::Catalog);
}

fn assert_usable(owner: &Runtime) {
    owner.enter(|| {
        let input = Tensor::from_slice(&[2.0f32, 3.0]).expect("input");
        assert_eq!(input.square().unwrap().to_vec::<f32>().unwrap(), [4.0, 9.0]);
    });
}

#[cfg(feature = "parallel")]
#[test]
fn a_provider_that_needs_helpers_refuses_caller_only_reconfiguration() {
    let executor = executor();
    let owner = runtime(&executor, true);
    let fork = owner.fork();
    let client = owner.cpu_client();
    let before = executor.client_worker_limit(client);
    let serial = options(1)
        .with_threading(CpuThreading::CallerOnly)
        .with_preparation(CpuPreparation::Disabled);

    for result in [
        owner.reconfigure_cpu_execution(&serial),
        fork.reconfigure_cpu_execution(&serial),
        executor.reconfigure_client(client, &serial),
        executor.unregister_client(client),
    ] {
        assert_catalog_error(result);
        assert_eq!(executor.client_worker_limit(client), before);
        assert!(executor.client_prepares(client));
        assert!(executor.inner.admission.client_permits_helpers(client));
        assert_eq!(executor.client_preparation_epoch(client), 0);
        assert_usable(&owner);
        assert_usable(&fork);
    }

    executor
        .reconfigure_client(
            client,
            &options(1).with_preparation(CpuPreparation::Disabled),
        )
        .expect("legal executor change");
    assert_eq!(executor.client_worker_limit(fork.cpu_client()), 1);
    assert!(!executor.client_prepares(fork.cpu_client()));
    assert_usable(&fork);
    fork.reconfigure_cpu_execution(&options(2))
        .expect("legal runtime change");

    assert_eq!(executor.client_worker_limit(client), before);
    assert!(executor.client_prepares(client));
}

#[test]
fn runtime_client_constraints_survive_executor_access() {
    let executor = executor();
    let owner = runtime(&executor, cfg!(feature = "parallel"));
    let client = owner.cpu_client();
    let fork = owner.fork();
    assert_eq!(fork.cpu_client(), client);
    assert_catalog_error(executor.unregister_client(client));
    assert_usable(&owner);

    let serial = options(1)
        .with_threading(CpuThreading::CallerOnly)
        .with_preparation(CpuPreparation::Disabled);
    let independent = executor.register_client(options(2)).expect("independent");
    executor
        .reconfigure_client(independent, &serial)
        .expect("independent policy");
    assert_eq!(executor.client_worker_limit(independent), 1);
    assert!(!executor.client_prepares(independent));
    executor
        .unregister_client(independent)
        .expect("independent release");
    assert!(executor.client_prepares(client));
    assert_usable(&owner);

    // A runtime without helper requirements can also use caller-only execution,
    // while its registration is still protected against public release.
    let ordinary = runtime(&executor, false);
    ordinary
        .reconfigure_cpu_execution(&serial)
        .expect("caller only");
    assert_eq!(executor.client_worker_limit(ordinary.cpu_client()), 1);
    assert_catalog_error(executor.unregister_client(ordinary.cpu_client()));
    assert_usable(&ordinary);
    drop(ordinary);

    drop(owner);
    assert_catalog_error(executor.unregister_client(client));
    assert_usable(&fork);
    drop(fork);
    assert_eq!(executor.client_worker_limit(client), 0);
    assert_catalog_error(executor.reconfigure_client(client, &options(2)));

    let replacement = executor.register_client(options(2)).expect("replacement");
    assert_eq!(replacement.index(), client.index());
    assert_ne!(replacement.generation(), client.generation());
    assert_catalog_error(executor.unregister_client(client));

    executor
        .reconfigure_client(replacement, &serial)
        .expect("reused slot policy");
    executor
        .unregister_client(replacement)
        .expect("reused slot release");
}

#[test]
fn shared_runtime_registrations_keep_their_constraints() {
    let executor = executor();
    let source = runtime(&executor, cfg!(feature = "parallel"));
    let shared = Runtime::from_shared(
        Arc::clone(source.catalog()),
        Arc::clone(source.pool()),
        options(2),
    )
    .expect("shared runtime");
    let fork = shared.fork();
    let executor = Arc::clone(shared.cpu_executor());
    let client = shared.cpu_client();
    assert_catalog_error(executor.unregister_client(client));

    if cfg!(feature = "parallel") {
        assert_catalog_error(
            executor
                .reconfigure_client(client, &options(1).with_threading(CpuThreading::CallerOnly)),
        );
    }

    drop(shared);
    assert_catalog_error(executor.unregister_client(client));
    assert_usable(&fork);
    drop(fork);
    assert_eq!(executor.client_worker_limit(client), 0);
}

#[test]
fn runtime_client_constraints_cover_later_slab_chunks() {
    let executor = executor();
    let independent: Vec<_> = (0..2 * CLIENT_CHUNK)
        .map(|_| executor.register_client(options(1)).expect("client"))
        .collect();

    let owner = runtime(&executor, cfg!(feature = "parallel"));
    let client = owner.cpu_client();
    assert!(client.index() as usize > 2 * CLIENT_CHUNK);
    assert_catalog_error(executor.unregister_client(client));

    if cfg!(feature = "parallel") {
        assert_catalog_error(
            executor
                .reconfigure_client(client, &options(1).with_threading(CpuThreading::CallerOnly)),
        );
    }

    assert_usable(&owner);
    drop(owner);

    let replacement = executor.register_client(options(1)).expect("replacement");
    assert_eq!(replacement.index(), client.index());

    executor
        .reconfigure_client(
            replacement,
            &options(1).with_threading(CpuThreading::CallerOnly),
        )
        .expect("independent replacement");

    executor
        .unregister_client(replacement)
        .expect("replacement release");

    for client in independent {
        executor
            .unregister_client(client)
            .expect("independent release");
    }
}

#[test]
fn concurrent_runtime_client_updates_have_per_field_visibility() {
    let executor = executor();
    let owner = runtime(&executor, cfg!(feature = "parallel"));
    let fork = owner.fork();
    let client = owner.cpu_client();
    let barrier = Barrier::new(2);

    thread::scope(|scope| {
        let writer = scope.spawn(|| {
            barrier.wait();
            for _ in 0..32 {
                executor
                    .reconfigure_client(
                        client,
                        &options(1).with_preparation(CpuPreparation::Disabled),
                    )
                    .expect("narrow");
                assert_catalog_error(executor.unregister_client(client));

                if cfg!(feature = "parallel") {
                    assert_catalog_error(executor.reconfigure_client(
                        client,
                        &options(1).with_threading(CpuThreading::CallerOnly),
                    ));
                }

                executor
                    .reconfigure_client(client, &options(2))
                    .expect("restore");
            }
        });
        barrier.wait();

        for _ in 0..32 {
            // Each read is independent; no pairing of worker limit and preparation
            // is promised while the writer is running.
            let observed = (
                executor.client_worker_limit(client),
                executor.client_prepares(client),
            );
            assert!([(1, false), (1, true), (2, false), (2, true)].contains(&observed));

            assert_eq!(
                executor.inner.admission.client_permits_helpers(client),
                cfg!(feature = "parallel")
            );

            executor
                .scoped_with(
                    AdmissionRequest::new(client, 1, AdmissionPriority::Production),
                    |grant| {
                        grant
                            .run(|worker| assert_eq!(worker, 0))
                            .expect("held team")
                    },
                )
                .expect("admitted during update");
        }

        writer.join().expect("writer");
    });

    assert_eq!(
        executor.client_worker_limit(fork.cpu_client()),
        if cfg!(feature = "parallel") { 2 } else { 1 }
    );
    assert!(executor.client_prepares(fork.cpu_client()));
    assert_eq!(executor.client_preparation_epoch(client), 64);
    assert_usable(&fork);
}
