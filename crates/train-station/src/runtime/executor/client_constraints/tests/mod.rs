use std::sync::Barrier;
use std::thread;

use crate::runtime::ClientId;
use crate::runtime::admission::clients::CLIENT_CHUNK;
use crate::runtime::executor::client_constraints::ClientConstraints;

#[test]
fn runtime_constraints_publish_concurrent_slab_extensions() {
    let constraints = ClientConstraints::new();
    let barrier = Barrier::new(4);

    thread::scope(|scope| {
        for offset in 0..4 {
            let constraints = &constraints;
            let barrier = &barrier;
            scope.spawn(move || {
                let client = ClientId::from_parts(1, (2 * CLIENT_CHUNK + offset) as u32, 1);
                barrier.wait();
                constraints.install(client, offset.is_multiple_of(2));
            });
        }
    });

    for offset in 0..4 {
        let index = (2 * CLIENT_CHUNK + offset) as u32;
        let client = ClientId::from_parts(1, index, 1);

        assert!(constraints.runtime_owned(client));
        assert_eq!(
            constraints.requires_helpers(client),
            offset.is_multiple_of(2)
        );
        let next = ClientId::from_parts(1, index, 2);
        assert!(!constraints.runtime_owned(next));
        assert!(!constraints.requires_helpers(next));

        constraints.install(next, false);
        assert!(!constraints.runtime_owned(client));
        assert!(constraints.runtime_owned(next));
        assert!(!constraints.requires_helpers(next));
    }
}
