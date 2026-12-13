use std::sync::Arc;

use crate::dtype::DtypeSpec;
use crate::runtime::{CPU_DEVICE, CpuExecutionOptions, CpuThreading};
use crate::{
    BuiltinCpuProvider, Dtype, ErrorKind, F32_DTYPE, Runtime, SliceRange, Tensor, Transfer, no_grad,
};

fn options() -> CpuExecutionOptions {
    CpuExecutionOptions::new().with_max_workers(2)
}

fn owner() -> Runtime {
    Runtime::builder()
        .cpu_execution(options())
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn send_sync_packet_outlives_sender_owner_and_pool_without_copying() {
    let (packet, address, weak_pool, read) = {
        let runtime = owner();
        runtime.enter(|| {
            let tensor = Tensor::from_slice(&[-0.0f32, f32::INFINITY, 3.0]).unwrap();
            let read = tensor.host_read::<f32>().unwrap();
            (
                tensor.transfer().unwrap(),
                read.as_ref().as_ptr().addr(),
                Arc::downgrade(runtime.pool()),
                read,
            )
        })
    };

    assert!(weak_pool.upgrade().is_none());

    let handles: Vec<_> = (0..3)
        .map(|_| {
            let packet = packet.clone();
            std::thread::spawn(move || {
                let tensor = packet.receive().unwrap();
                let observed = tensor.host_read::<f32>().unwrap();

                assert_eq!(observed.as_ref().as_ptr().addr(), address);
                assert_eq!(observed.as_ref()[0].to_bits(), (-0.0f32).to_bits());
                assert_eq!(observed.as_ref()[1], f32::INFINITY);
                assert_eq!(observed.as_ref()[2], 3.0);
                assert!(tensor.track().is_none());
                assert_eq!(
                    tensor.add(&tensor).unwrap().to_vec::<f32>().unwrap()[2],
                    6.0
                );

                drop(packet);
                let view = tensor.slice(0, SliceRange::new(1, 3)).unwrap();
                drop(tensor);
                assert_eq!(view.to_vec::<f32>().unwrap(), [f32::INFINITY, 3.0]);
                assert_eq!(observed.as_ref()[2], 3.0);
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }

    drop(packet);
    assert_eq!(read.as_ref()[0].to_bits(), (-0.0f32).to_bits());
}

#[test]
fn deferred_values_views_empty_and_literal_bits_keep_their_mapping() {
    let runtime = owner();
    runtime.enter(|| {
        let source = Tensor::from_iter(0..12i64, &[3, 4]).unwrap();
        let views = [
            source.transpose(0, 1).unwrap(),
            source.slice(1, SliceRange::new(1, 3)).unwrap(),
            Tensor::scalar(7i64).unwrap().expand(&[4, 3]).unwrap(),
            Tensor::from_iter([] as [i64; 0], &[0, 3]).unwrap(),
        ];

        for view in views {
            let expected = view.to_vec::<i64>().unwrap();
            let packet = view.transfer().unwrap();
            let layout = view.layout().clone();

            assert_eq!(packet.dtype(), view.dtype());
            assert_eq!(packet.layout(), &layout);
            assert_eq!(packet.device(), view.device());

            std::thread::spawn(move || {
                let received = packet.receive().unwrap();
                assert_eq!(received.layout(), &layout);
                assert_eq!(received.to_vec::<i64>().unwrap(), expected);
            })
            .join()
            .unwrap();
        }

        let leaf = Tensor::from_slice(&[2f32, -3.0]).unwrap();
        let pending = leaf.square().unwrap();
        assert!(!pending.value().is_ready());
        let packet = pending.transfer().unwrap();
        assert!(pending.value().is_ready());
        assert_eq!(
            packet.receive().unwrap().to_vec::<f32>().unwrap(),
            [4.0, 9.0]
        );

        let bits = [0x7fc0_1234u32, 0xffc0_5678, 0x8000_0000, 1];
        let exact = Tensor::from_iter(bits.map(f32::from_bits), &[4]).unwrap();
        assert_eq!(
            exact
                .transfer()
                .unwrap()
                .receive()
                .unwrap()
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            bits
        );
    });
}

#[test]
fn tracked_handoff_is_explicit_and_content_failure_does_not_publish() {
    let runtime = owner();
    runtime.enter(|| {
        let leaf = Tensor::scalar(2f32).unwrap().requires_grad(true).unwrap();
        let pending = leaf.square().unwrap();

        for tracked in [&leaf, &pending] {
            assert_eq!(tracked.transfer().unwrap_err().kind(), ErrorKind::Transfer);
        }
        assert!(!pending.value().is_ready());

        let received = pending.detach().transfer().unwrap().receive().unwrap();
        assert!(received.track().is_none());
        assert_eq!(received.to_vec::<f32>().unwrap(), [4.0]);

        pending.backward().unwrap();
        assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [4.0]);

        let indices = Tensor::from_slice(&[2i64]).unwrap();
        let invalid = Tensor::ones(&[2]).unwrap().gather(0, &indices).unwrap();
        assert_eq!(invalid.transfer().unwrap_err().kind(), ErrorKind::Index);
    });
}

#[test]
fn incompatible_full_descriptors_and_concrete_devices_fail_at_receive() {
    let packet = owner().enter(|| Tensor::scalar(3f32).unwrap().transfer().unwrap());

    for mismatch in 0..6 {
        let mut builder = Runtime::builder();
        let mut spec = DtypeSpec {
            identity: F32_DTYPE.identity(),
            width: 4,
            alignment: 4,
            element_stride: 4,
            caps: F32_DTYPE.caps(),
            zero: &[0; 4],
        };
        let mut device = CPU_DEVICE;

        match mismatch {
            0 => spec.identity.version = "different",
            1 => {
                spec.width = 8;
                spec.alignment = 8;
                spec.element_stride = 8;
                spec.zero = &[0; 8];
            }
            2 => spec.caps.host_native = false,
            3 => spec.zero = &[1; 4],
            4 => device.version = "different",
            5 => device.context = "other-instance",
            _ => unreachable!(),
        }

        builder
            .register_dtype(Dtype::try_new(spec).unwrap())
            .unwrap();
        builder.register_device(device).unwrap();
        let incompatible = builder.build().unwrap();
        incompatible.enter(|| {
            assert_eq!(packet.receive().err().unwrap().kind(), ErrorKind::Transfer);
        });
    }

    assert_eq!(packet.receive().unwrap().to_vec::<f32>().unwrap(), [3.0]);
}

#[test]
fn received_snapshot_and_host_read_survive_independent_mutations_and_retransfer() {
    let runtime = owner();
    runtime.enter(|| {
        let mut source = Tensor::from_slice(&[1f32, 2.0]).unwrap();
        let packet = source.transfer().unwrap();
        let read = source.host_read::<f32>().unwrap();
        let mut received = packet.receive().unwrap();

        {
            let _guard = no_grad();
            assert_eq!(
                source.try_write::<f32, _>(|_| ()).unwrap_err().kind(),
                ErrorKind::Allocation
            );
            source
                .host_write::<f32, _>(|values| values[0] = 9.0)
                .unwrap();
            received
                .host_write::<f32, _>(|values| values[1] = 8.0)
                .unwrap();
        }

        assert_eq!(
            packet.receive().unwrap().to_vec::<f32>().unwrap(),
            [1.0, 2.0]
        );
        assert_eq!(read.as_ref(), [1.0, 2.0]);
        assert_eq!(source.to_vec::<f32>().unwrap(), [9.0, 2.0]);

        let next = received.transfer().unwrap();
        std::thread::spawn(move || {
            assert_eq!(next.receive().unwrap().to_vec::<f32>().unwrap(), [1.0, 8.0]);
        })
        .join()
        .unwrap();
    });
}

#[test]
fn checked_shared_owners_keep_resources_and_join_the_default_scheduler() {
    let source = owner();
    let catalog = Arc::clone(source.catalog());
    let pool = Arc::clone(source.pool());
    let executor = Arc::clone(source.cpu_executor());
    let packet = source.enter(|| Tensor::ones(&[262_145]).unwrap().transfer().unwrap());
    let mut handles = Vec::new();

    for threading in [CpuThreading::HelpersAllowed, CpuThreading::CallerOnly] {
        let catalog = Arc::clone(&catalog);
        let pool = Arc::clone(&pool);
        let executor = Arc::clone(&executor);
        let packet = packet.clone();

        handles.push(std::thread::spawn(move || {
            let receiver = Runtime::from_shared(
                Arc::clone(&catalog),
                Arc::clone(&pool),
                options().with_threading(threading),
            )
            .unwrap();

            assert!(Arc::ptr_eq(receiver.catalog(), &catalog));
            assert!(Arc::ptr_eq(receiver.pool(), &pool));
            assert!(Arc::ptr_eq(receiver.cpu_executor(), &executor));

            receiver.enter(|| {
                let tensor = packet.receive().unwrap();
                assert!(tensor.value().runtime().same_owner(&receiver));

                let sum = tensor
                    .square()
                    .unwrap()
                    .sum()
                    .unwrap()
                    .to_vec::<f32>()
                    .unwrap();

                assert_eq!(sum, [262_145.0]);
            });
        }));
    }

    drop(source);
    for handle in handles {
        handle.join().unwrap();
    }

    assert!(Runtime::from_shared(catalog, pool, options().with_allowed_cpus(&[u32::MAX])).is_err());
}

#[test]
fn shared_owner_requires_a_registered_host_domain() {
    let mut builder = Runtime::builder();
    builder.register_dtype(F32_DTYPE).unwrap();
    let source = builder.build().unwrap();
    assert_eq!(
        Runtime::from_shared(
            Arc::clone(source.catalog()),
            Arc::clone(source.pool()),
            options()
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Catalog
    );
}

#[test]
fn packet_is_send_sync() {
    fn assert_traits<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_traits::<Transfer>();
}

#[cfg(feature = "parallel")]
#[test]
fn shared_catalog_cannot_bypass_a_providers_helper_requirement() {
    struct NeedsHelpers;
    impl crate::runtime::Provider for NeedsHelpers {
        fn install(&self, _builder: &mut crate::RuntimeBuilder) -> Result<(), crate::TensorError> {
            Ok(())
        }

        fn requires_library_helpers(&self) -> bool {
            true
        }
    }

    let source = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .install(NeedsHelpers)
        .unwrap()
        .build()
        .unwrap();

    let catalog = Arc::clone(source.catalog());
    let pool = Arc::clone(source.pool());

    assert_eq!(
        Runtime::from_shared(
            catalog,
            pool,
            options().with_threading(CpuThreading::CallerOnly)
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Catalog
    );

    assert!(
        Runtime::builder()
            .install(BuiltinCpuProvider)
            .unwrap()
            .install(NeedsHelpers)
            .unwrap()
            .cpu_execution(options().with_threading(CpuThreading::CallerOnly))
            .build()
            .is_err()
    );
}
