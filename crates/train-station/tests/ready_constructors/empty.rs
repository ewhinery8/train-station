//! Empty backing cannot reach safe typed reads before valid element initialization.

use std::num::NonZeroU32;
use std::sync::OnceLock;

use train_station::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
use train_station::runtime::CPU_DEVICE;
use train_station::{Dtype, Element, ErrorKind, Runtime, Tensor, TensorOptions, no_grad};

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Offset(NonZeroU32);

// SAFETY: transparent fixed-width representation; the descriptor's encoded numeric
// zero is the valid NonZeroU32 value 1. No destructor or interior mutability.
unsafe impl Element for Offset {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        static ZERO: [u8; 4] = 1u32.to_ne_bytes();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "offset-zero",
                    version: "1.0.0",
                },
                width: 4,
                alignment: 4,
                element_stride: 4,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: false,
                    complex: false,
                    integer: false,
                    boolean: false,
                },
                zero: &ZERO,
            })
            .unwrap()
        })
    }
}

#[test]
fn empty_uses_the_installed_valid_zero_encoding_for_restricted_element_types() {
    let mut builder = Runtime::builder();
    builder.register_dtype(*Offset::descriptor()).unwrap();
    builder.register_device(CPU_DEVICE).unwrap();

    builder.build().unwrap().enter(|| {
        for shape in [&[][..], &[0, 3], &[1], &[17], &[2, 3], &[1; 9]] {
            let empty =
                Tensor::empty_with(shape, TensorOptions::new(Offset::descriptor())).unwrap();
            let expected = vec![Offset(NonZeroU32::new(1).unwrap()); empty.numel()];
            assert_eq!(empty.to_vec::<Offset>().unwrap(), expected);
            assert_eq!(empty.host_read::<Offset>().unwrap().as_slice(), expected);

            let mut fresh = empty.empty_like().unwrap();
            let _guard = no_grad();
            let mut callbacks = 0;
            let error = fresh
                .try_write::<Offset, _>(|_| callbacks += 1)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert_eq!(callbacks, 0);

            // Observation initializes valid elements but holds shared storage.
            let read = fresh.host_read::<Offset>().unwrap();
            assert_eq!(read.as_slice(), expected);
            let error = fresh
                .try_write::<Offset, _>(|_| callbacks += 1)
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Allocation);
            assert_eq!(callbacks, 0);
            assert_eq!(read.as_slice(), expected);
            drop(read);

            let replacement = Offset(NonZeroU32::new(2).unwrap());
            fresh
                .try_write::<Offset, _>(|values| {
                    callbacks += 1;
                    assert_eq!(values, expected);
                    values.fill(replacement);
                })
                .unwrap();
            assert_eq!(callbacks, 1);
            assert_eq!(
                fresh.to_vec::<Offset>().unwrap(),
                vec![replacement; fresh.numel()]
            );
            assert_eq!(empty.to_vec::<Offset>().unwrap(), expected);
        }
    });
}

#[test]
fn empty_views_consumers_transfers_and_host_mutation_publish_initialized_values() {
    let empty = Tensor::empty(&[2, 3]).unwrap();
    let view = empty.transpose(0, 1).unwrap();
    assert_eq!(view.to_vec::<f32>().unwrap(), [0.0; 6]);
    let copied = empty.transfer().unwrap().receive().unwrap();
    assert_eq!(copied.to_vec::<f32>().unwrap(), [0.0; 6]);
    let fresh = Tensor::empty(&[17]).unwrap();
    assert_eq!(fresh.square().unwrap().to_vec::<f32>().unwrap(), [0.0; 17]);
    let mut fresh = Tensor::empty(&[3]).unwrap();

    {
        let _guard = no_grad();
        fresh
            .host_write::<f32, _>(|values| values[1] = 7.0)
            .unwrap();
    }

    assert_eq!(fresh.to_vec::<f32>().unwrap(), [0.0, 7.0, 0.0]);

    let foreign = *Runtime::builder()
        .install(train_station::BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
        .cpu_device()
        .unwrap();
    let options = TensorOptions::default().with_device(foreign);
    let error = Tensor::empty_with(&[0], options).err().unwrap();
    assert_eq!(error.kind(), ErrorKind::Device);
}
