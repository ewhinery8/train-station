#![cfg(feature = "io")]

//! Critical extension, limit, initialization and failure-lifetime boundaries.
use std::io::{self, Read, Write};
use std::sync::OnceLock;

use train_station::io::{
    Codec, CodecIdentity, CodecRegistry, F32Codec, IoError, IoErrorKind, Limits, LimitsSpec,
    LoadContext, WriteOptions,
};
use train_station::{
    BuiltinCpuProvider, Dtype, DtypeCaps, DtypeIdentity, DtypeSpec, Element, MemoryPolicy, Runtime,
    TensorBuilder, default_runtime,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Padded {
    tag: u8,
    value: u32,
}
// SAFETY: repr(C) Copy value, native descriptor includes Rust's internal
// padding, valid zero initializes every field, stable unique representation.
unsafe impl Element for Padded {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "test-padded",
                    version: "1",
                },
                width: 8,
                alignment: 4,
                element_stride: 8,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: false,
                    complex: false,
                    integer: false,
                    boolean: false,
                },
                zero: &[0; 8],
            })
            .unwrap()
        })
    }
}

struct PaddedCodec;
impl Codec for PaddedCodec {
    type Element = Padded;
    const ID: CodecIdentity = CodecIdentity {
        name: "fields-padded",
        version: "1",
        wire_width: 5,
    };
    fn encode(value: Padded, bytes: &mut [u8]) -> Result<(), IoError> {
        bytes[0] = value.tag;
        bytes[1..].copy_from_slice(&value.value.to_le_bytes());
        Ok(())
    }

    fn decode(bytes: &[u8]) -> Result<Padded, IoError> {
        if bytes[0] == 255 {
            return Err(IoError::new(IoErrorKind::MalformedData, "late bad tag"));
        }
        if bytes[0] == 254 {
            panic!("intentional codec unwind");
        }
        Ok(Padded {
            tag: bytes[0],
            value: u32::from_le_bytes(bytes[1..].try_into().unwrap()),
        })
    }
}

fn runtime(backing: usize) -> Runtime {
    let mut builder = Runtime::builder().memory_policy(MemoryPolicy::bounded(backing, 0).unwrap());
    builder.register_dtype(*Padded::descriptor()).unwrap();
    builder
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
}

#[test]
fn custom_padded_fields_are_explicit_and_never_leak_padding() {
    let runtime = runtime(4096);
    let mut builder = TensorBuilder::<Padded>::try_new(&runtime, &[2]).unwrap();

    builder
        .extend(&[
            Padded {
                tag: 1,
                value: 0x12345678,
            },
            Padded {
                tag: 2,
                value: 0x89abcdef,
            },
        ])
        .unwrap();

    let source = builder.finish().unwrap();

    assert!(
        CodecRegistry::builtins()
            .for_dtype(Padded::descriptor().identity())
            .is_err()
    );

    let mut registry = CodecRegistry::new();
    registry.register::<PaddedCodec>().unwrap();
    let registration = registry.for_dtype(Padded::descriptor().identity()).unwrap();

    let mut bytes = vec![];
    let work = registration
        .encode(&source, (&mut bytes, Limits::default()))
        .unwrap();

    assert_eq!(
        bytes,
        [1, 0x78, 0x56, 0x34, 0x12, 2, 0xef, 0xcd, 0xab, 0x89]
    );
    assert_eq!(work.converted_elements, 2);
    assert_eq!(work.native_bytes, 16);
    assert_eq!(work.peak_staging_bytes, 10);

    let context = LoadContext::new(&runtime).with_registry(&registry);
    let (loaded, work) = context
        .session(Limits::default())
        .load((registration, &[2]), (&mut bytes.as_slice(), 10))
        .unwrap();

    assert_eq!(
        loaded.to_vec::<Padded>().unwrap(),
        source.to_vec::<Padded>().unwrap()
    );
    assert_eq!(work.copied_native_bytes, 16);
    assert!(work.peak_staging_bytes <= 64 << 10);

    let builtin_context = LoadContext::new(&runtime);
    assert_eq!(
        builtin_context
            .session(Limits::default())
            .load((registration, &[2]), (&mut bytes.as_slice(), 10))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::UnsupportedCodec
    );
}

#[test]
fn late_decode_error_and_unwind_drop_unpublished_allocation_and_rollback_budget() {
    let runtime = runtime(4096);
    let mut registry = CodecRegistry::new();
    registry.register::<PaddedCodec>().unwrap();
    let registration = registry.for_dtype(Padded::descriptor().identity()).unwrap();

    let limits = Limits::try_new(LimitsSpec {
        chunk_bytes: 13,
        ..LimitsSpec::default()
    })
    .unwrap();
    let context = LoadContext::new(&runtime)
        .with_registry(&registry)
        .with_limits(limits);
    let mut session = context.session(Limits::default());
    let bytes = [1, 0, 0, 0, 0, 255, 0, 0, 0, 0];

    assert!(
        session
            .load((registration, &[2]), (&mut bytes.as_slice(), 10))
            .is_err()
    );
    assert_eq!(session.selected_bytes(), 0);
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);

    let bytes = [1, 0, 0, 0, 0, 254, 0, 0, 0, 0];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || session.load((registration, &[2]), (&mut bytes.as_slice(), 10))
        ))
        .is_err()
    );
    assert_eq!(session.selected_bytes(), 0);
    assert_eq!(runtime.memory_stats().backing_charge(), 0);

    let mut builder = TensorBuilder::<Padded>::try_new(&runtime, &[2]).unwrap();
    builder.extend(&[Padded { tag: 1, value: 0 }]).unwrap();
    drop(builder);
    assert_eq!(runtime.memory_stats().requested_live_bytes(), 0);
}

#[test]
fn aggregate_native_padding_and_reader_intersection_precede_allocation() {
    let runtime = runtime(4096);
    let mut registry = CodecRegistry::new();
    registry.register::<PaddedCodec>().unwrap();
    let entry = registry.for_dtype(Padded::descriptor().identity()).unwrap();

    let limits = Limits::try_new(LimitsSpec {
        selected_bytes: 8,
        ..LimitsSpec::default()
    })
    .unwrap();
    let context = LoadContext::new(&runtime).with_registry(&registry);
    let mut session = context.session(limits);

    assert_eq!(session.limits().spec().selected_bytes, 8);

    let bytes = [1, 0, 0, 0, 0];
    let (first, _) = session
        .load((entry, &[]), (&mut bytes.as_slice(), 5))
        .unwrap();

    assert_eq!(session.selected_bytes(), 8);
    let charge = runtime.memory_stats().requested_live_bytes();
    assert_eq!(
        session
            .load((entry, &[]), (&mut bytes.as_slice(), 5))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );
    assert_eq!(runtime.memory_stats().requested_live_bytes(), charge);
    drop(first);

    let narrow_context = context.with_limits(limits);
    assert_eq!(
        narrow_context
            .session(Limits::default())
            .limits()
            .spec()
            .selected_bytes,
        8
    );

    let padded = Dtype::try_new(DtypeSpec {
        identity: DtypeIdentity {
            name: "stride-padded",
            version: "1",
        },
        width: 5,
        alignment: 4,
        element_stride: 8,
        caps: Padded::descriptor().caps(),
        zero: &[0; 5],
    })
    .unwrap();

    let extent = Limits::default().tensor_extent(&[3], (&padded, 5)).unwrap();
    assert_eq!(extent.native_bytes(), 21);
    assert_eq!(extent.wire_bytes(), 15);

    assert_eq!(
        Limits::default()
            .tensor_extent(&[4], (f32::descriptor(), 4))
            .unwrap()
            .native_bytes(),
        16
    );

    assert_eq!(
        Limits::default()
            .tensor_extent(&[0, 3], (f32::descriptor(), 4))
            .unwrap()
            .native_bytes(),
        0
    );
}

#[test]
fn unknown_conflicting_invalid_codecs_and_all_limit_dimensions() {
    let mut registry = CodecRegistry::new();
    registry.register::<F32Codec>().unwrap();
    assert!(registry.register::<F32Codec>().is_err());
    assert!(
        registry
            .resolve(("missing", "1"), ("missing", "1", 4))
            .is_err()
    );
    assert_eq!(
        registry
            .resolve(("f32", "2"), ("le-f32", "1.0.0", 4))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::UnsupportedVersion
    );
    assert!(
        registry
            .resolve(("f32", "1.0.0"), ("le-f32", "1.0.0", 8))
            .is_err()
    );

    struct Zero;
    impl Codec for Zero {
        type Element = f32;
        const ID: CodecIdentity = CodecIdentity {
            name: "zero",
            version: "1",
            wire_width: 0,
        };
        fn encode(_: f32, _: &mut [u8]) -> Result<(), IoError> {
            Ok(())
        }

        fn decode(_: &[u8]) -> Result<f32, IoError> {
            Ok(0.0)
        }
    }
    assert!(CodecRegistry::new().register::<Zero>().is_err());

    let limits = Limits::try_new(LimitsSpec {
        rank: 1,
        entries: 1,
        name_bytes: 2,
        metadata_bytes: 4,
        tensor_bytes: 8,
        selected_bytes: 8,
        encoded_bytes: 16,
        chunk_bytes: 8,
        depth: 1,
    })
    .unwrap();

    assert!(limits.check_document(17, (0, 0)).is_err());
    assert!(limits.check_document(0, (5, 0)).is_err());
    assert!(limits.check_document(0, (0, 2)).is_err());
    assert!(limits.check_name("abc").is_err());
    assert!(limits.check_depth(2).is_err());
    assert!(limits.check_range((usize::MAX, 2), 16).is_err());
    assert!(limits.check_range((15, 2), 16).is_err());
    assert!(
        limits
            .tensor_extent(&[1, 1], (f32::descriptor(), 4))
            .is_err()
    );
    assert!(limits.tensor_extent(&[3], (f32::descriptor(), 4)).is_err());
    assert!(
        limits
            .tensor_extent(&[2], (f32::descriptor(), usize::MAX))
            .is_err()
    );
    assert!(
        Limits::try_new(LimitsSpec {
            chunk_bytes: 0,
            ..LimitsSpec::default()
        })
        .is_err()
    );
    assert!(WriteOptions::new(limits).check_manifest(0, (5, 0)).is_err());
}

struct InspectRead<'a>(&'a [u8]);
impl Read for InspectRead<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let _initialized_checksum = bytes.iter().fold(0u8, |sum, &byte| sum.wrapping_add(byte));
        self.0.read(bytes)
    }
}

#[test]
fn short_excess_invalid_bool_chunk_too_small_and_pool_failure() {
    let owner = default_runtime().unwrap();
    let context = LoadContext::new(&owner);
    let entry = CodecRegistry::builtins()
        .for_dtype(f32::descriptor().identity())
        .unwrap();

    assert!(
        context
            .session(Limits::default())
            .load((entry, &[2]), (&mut [0u8; 4].as_slice(), 8))
            .is_err()
    );
    assert_eq!(
        context
            .session(Limits::default())
            .load((entry, &[1]), (&mut [0u8; 8].as_slice(), 8))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::MalformedData
    );

    let bool_entry = CodecRegistry::builtins()
        .for_dtype(train_station::Bool::descriptor().identity())
        .unwrap();
    assert!(
        context
            .session(Limits::default())
            .load((bool_entry, &[2]), (&mut [0u8, 2].as_slice(), 2))
            .is_err()
    );

    let tiny = Limits::try_new(LimitsSpec {
        chunk_bytes: 3,
        ..LimitsSpec::default()
    })
    .unwrap();
    assert_eq!(
        context
            .session(tiny)
            .load((entry, &[1]), (&mut [0u8; 4].as_slice(), 4))
            .err()
            .unwrap()
            .kind(),
        IoErrorKind::Limit
    );

    let mut inspect = InspectRead(&[0, 0, 128, 63]);
    let (tensor, _) = context
        .session(Limits::default())
        .load((entry, &[]), (&mut inspect, 4))
        .unwrap();
    assert_eq!(tensor.to_vec::<f32>().unwrap(), [1.0]);

    let bounded = runtime(0);
    assert!(TensorBuilder::<f32>::try_new(&bounded, &[1]).is_err());
    assert_eq!(bounded.memory_stats().backing_charge(), 0);
}

#[test]
fn writer_failure_preserves_source_and_unknown_owner_dtype_is_rejected() {
    struct FailedWriter;
    impl Write for FailedWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("writer fault"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let source = train_station::Tensor::from_slice(&[1.0f32]).unwrap();
    let entry = CodecRegistry::builtins()
        .for_dtype(f32::descriptor().identity())
        .unwrap();

    let failure = entry
        .encode(&source, (&mut FailedWriter, Limits::default()))
        .unwrap_err();
    assert_eq!(failure.kind(), IoErrorKind::Io);
    assert!(std::error::Error::source(&failure).is_some());

    let commit = IoError::with_source(IoErrorKind::FileCommit, io::Error::other("commit fault"));
    assert_eq!(commit.kind(), IoErrorKind::FileCommit);
    let cause = std::error::Error::source(&commit).unwrap();
    assert_eq!(
        cause.downcast_ref::<io::Error>().unwrap().kind(),
        io::ErrorKind::Other
    );
    assert_eq!(cause.to_string(), "commit fault");
    assert_eq!(source.to_vec::<f32>().unwrap(), [1.0]);

    let mut builder = Runtime::builder();
    builder.register_device(train_station::CPU_DEVICE).unwrap();
    let missing = builder.build().unwrap();
    assert!(TensorBuilder::<f32>::try_new(&missing, &[1]).is_err());
}

#[test]
fn explicit_runtime_builder_uploads_to_default_device_and_preserves_owner() {
    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let opaque = builder
        .register_device_backend(
            train_station::DeviceIdentity::new("opaque", "1", "test")
                .with_memory_domain(train_station::MemoryDomain::Device),
            RejectDevice,
        )
        .unwrap();
    let owner = builder.default_device(opaque).build().unwrap();

    let mut output = TensorBuilder::<f32>::try_new(&owner, &[2]).unwrap();
    output.extend(&[1.0, 2.0]).unwrap();

    // The builder requires an explicit upload on finish, using its owner even
    // when another runtime is current. A rejected upload cannot publish host data.
    let failure = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap()
        .enter(|| output.finish())
        .err()
        .unwrap();

    assert_eq!(failure.kind(), train_station::ErrorKind::Device);
    assert_eq!(failure.message(), "unexpected device allocation");
    assert_eq!(owner.memory_stats().requested_live_bytes(), 0);
}

#[derive(Debug)]
struct RejectDevice;
// SAFETY: every allocation/copy request fails before starting any access.
unsafe impl train_station::Device for RejectDevice {
    fn allocate(
        &self,
        _: &train_station::AllocationRequest,
    ) -> Result<train_station::AllocationHandle, train_station::TensorError> {
        Err(train_station::TensorError::new(
            train_station::ErrorKind::Device,
            "unexpected device allocation",
        ))
    }

    /// # Safety
    /// The `Device::copy` contract: the caller has exclusive destination access, initialized source
    /// bytes, and retains both until completion.
    unsafe fn copy(
        &self,
        _: &mut train_station::AllocationHandle,
        _: &train_station::AllocationHandle,
        _: usize,
    ) -> Result<train_station::KernelOutcome, train_station::TensorError> {
        Err(train_station::TensorError::new(
            train_station::ErrorKind::Device,
            "unexpected device copy",
        ))
    }

    fn synchronize(&self) -> Result<(), train_station::TensorError> {
        Ok(())
    }
}
