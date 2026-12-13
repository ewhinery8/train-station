//! Client identity controls with deterministic executor storage reuse.

use std::ptr;
use std::sync::Arc;
use std::thread;

use crate::error::ErrorKind;
use crate::runtime::admission::{register_admission, unregister_admission};
use crate::runtime::executor::CpuExecutor;
use crate::runtime::{AdmissionPriority, AdmissionRequest, ClientId, CpuExecutionOptions};

fn production(client: ClientId) -> AdmissionRequest {
    AdmissionRequest::new(client, 1, AdmissionPriority::Production)
}

fn restart_in_same_storage(executor: &mut CpuExecutor) {
    let mut fresh = CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1))
        .expect("fresh executor");
    unregister_admission(ptr::from_ref(&fresh.inner.admission));
    let fresh = Arc::get_mut(&mut fresh.inner).expect("unique fresh state");
    let destination = Arc::get_mut(&mut executor.inner).expect("unique old state");
    unregister_admission(ptr::from_ref(&destination.admission));

    // Replace at exactly the old address without relying on allocator reuse;
    // the fresh owner retires the old dormant state. Bind at the final address.
    std::mem::swap(destination, fresh);
    destination.admission.bind().expect("new instance identity");
    register_admission(ptr::from_ref(&destination.admission)).expect("publish replacement");
}

#[test]
fn client_id_cannot_revive_across_executor_lifetimes() {
    let options = CpuExecutionOptions::new().with_max_workers(1);
    let mut executor =
        CpuExecutor::try_new(CpuExecutionOptions::new().with_max_workers(1)).expect("executor");
    let stale = executor
        .register_client(options.clone())
        .expect("old client");
    let storage = Arc::as_ptr(&executor.inner);
    restart_in_same_storage(&mut executor);
    assert_eq!(Arc::as_ptr(&executor.inner), storage);

    let current = executor
        .register_client(options.clone())
        .expect("current client");
    assert_eq!(stale.index(), current.index());
    assert_eq!(stale.generation(), current.generation());
    assert_ne!(stale.executor_key(), current.executor_key());
    assert_ne!(current.executor_key(), 0);
    assert_eq!(
        executor
            .scoped_with(production(stale), |_| panic!("stale client reached body"))
            .expect_err("stale scope")
            .kind(),
        ErrorKind::Catalog
    );
    assert_eq!(
        executor
            .reconfigure_client(stale, &options)
            .unwrap_err()
            .kind(),
        ErrorKind::Catalog
    );
    assert_eq!(
        executor.unregister_client(stale).unwrap_err().kind(),
        ErrorKind::Catalog
    );

    executor
        .reconfigure_client(current, &options)
        .expect("current configuration");

    executor
        .scoped(1, |grant| {
            assert_eq!(grant.client(), ClientId::HOME);
            assert!(executor.scoped_with(production(stale), |_| ()).is_err());
        })
        .expect("home scope");

    assert!(
        executor
            .reconfigure_client(ClientId::HOME, &options)
            .is_err()
    );
    assert!(executor.unregister_client(ClientId::HOME).is_err());

    executor
        .scoped_with(production(current), |grant| {
            thread::scope(|scope| {
                scope
                    .spawn(|| executor.unregister_client(current))
                    .join()
                    .expect("release thread")
                    .expect("current release");
            });
            assert!(executor.scoped_with(production(stale), |_| ()).is_err());
            assert!(executor.scoped_with(production(current), |_| ()).is_err());
            grant.run(|_| {}).expect("issued grant survives release");
        })
        .expect("current scope");

    let replacement = executor
        .register_client(options)
        .expect("replacement client");
    assert_eq!(replacement.index(), current.index());
    assert_ne!(replacement.generation(), current.generation());
    assert!(executor.unregister_client(stale).is_err());
    executor
        .scoped_with(production(replacement), |_| ())
        .expect("replacement scope");
    executor
        .unregister_client(replacement)
        .expect("replacement release");
    executor.scoped(1, |_| ()).expect("home remains live");
}
