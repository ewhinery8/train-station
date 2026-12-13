//! Candidate partition (`Kernel::DOMAIN`): integer-domain kernels are never offered to a
//! real floating first input, `Any` kernels serve every call, and kernels that do not set the
//! domain behave as before. Selection is observed through the kernel that ran: each test
//! kernel fills its output with its marker byte.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use train_station::dtype::{DtypeCaps, DtypeIdentity, DtypeSpec};
use train_station::kernel::{
    DEFAULT_KERNEL_PRIORITY, DispatchMode, Kernel, KernelCall, KernelDomain, KernelIdentity,
    KernelOutcome, KernelSignature, KernelSpec,
};
use train_station::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use train_station::runtime::{Provider, ProviderIdentity};
use train_station::tensor::Layout;
use train_station::{
    BuiltinCpuProvider, Dtype, Element, ErrorKind, Runtime, RuntimeBuilder, Tensor, TensorError,
};

/// A downstream real floating dtype: only the capability fallback can classify it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(transparent)]
struct Quarter(u8);

// SAFETY: `Quarter` is one byte with no destructor; the descriptor says width 1, alignment 1,
// stride 1 and a zero byte.
unsafe impl Element for Quarter {
    fn descriptor() -> &'static Dtype {
        static DTYPE: OnceLock<Dtype> = OnceLock::new();
        DTYPE.get_or_init(|| {
            Dtype::try_new(DtypeSpec {
                identity: DtypeIdentity {
                    name: "quarter",
                    version: "1.0.0",
                },
                width: 1,
                alignment: 1,
                element_stride: 1,
                caps: DtypeCaps {
                    host_native: true,
                    real_float: true,
                    complex: false,
                    integer: false,
                    boolean: false,
                },
                zero: &[0],
            })
            .expect("quarter dtype")
        })
    }
}

/// Same-shape, same-dtype operation; `N` makes one Rust type per registered operation.
struct Probe<const N: u8>;

impl<const N: u8> Operation for Probe<N> {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &Self::Attributes {
        &()
    }

    fn infer(
        _attributes: &Self::Attributes,
        inputs: &[TensorSpec<&Layout>],
    ) -> Result<InferredOutputs, TensorError> {
        let input = inputs
            .first()
            .ok_or_else(|| TensorError::new(ErrorKind::Shape, "probe requires one input"))?;
        Ok(InferredOutputs::one(TensorSpec::new(
            input.dtype,
            Layout::from_shape(input.shape(), input.layout_ref().element_stride())?,
            input.device,
        )))
    }

    fn key(_attributes: &Self::Attributes) -> Option<OperationKey> {
        None
    }
}

const fn op(name: &'static str) -> OperationIdentity {
    OperationIdentity {
        name,
        version: "1.0.0",
    }
}

const MIXED: OperationIdentity = op("partition_mixed");
const ANY_ONLY: OperationIdentity = op("partition_any_only");
const INTEGRAL_ONLY: OperationIdentity = op("partition_integral_only");
const LEGACY: OperationIdentity = op("partition_legacy");
const CLASH: OperationIdentity = op("partition_clash");

/// Fills every output byte with `marker`; admits every dtype, so only the partition (never
/// `supports`) can keep it from a call. Counts its `supports` consultations.
struct Marker<const INTEGRAL: bool> {
    marker: u8,
    consulted: Arc<AtomicUsize>,
}

// SAFETY: the kernel writes only fresh output bytes inside each output's logical extent.
unsafe impl<const INTEGRAL: bool> Kernel for Marker<INTEGRAL> {
    type Attributes = ();
    const DOMAIN: KernelDomain = if INTEGRAL {
        KernelDomain::Integral
    } else {
        KernelDomain::Any
    };

    fn supports(&self, _attributes: &(), _signature: KernelSignature<'_>) -> bool {
        self.consulted.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn run(&self, _attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        fill(call, self.marker)
    }
}

/// A kernel written before the domain existed: it does not set `DOMAIN`.
struct Legacy {
    marker: u8,
    consulted: Arc<AtomicUsize>,
}

// SAFETY: as `Marker`.
unsafe impl Kernel for Legacy {
    type Attributes = ();
    fn supports(&self, _attributes: &(), _signature: KernelSignature<'_>) -> bool {
        self.consulted.fetch_add(1, Ordering::Relaxed);
        true
    }

    fn run(&self, _attributes: &(), call: KernelCall<'_>) -> Result<KernelOutcome, TensorError> {
        fill(call, self.marker)
    }
}

fn fill(mut call: KernelCall<'_>, marker: u8) -> Result<KernelOutcome, TensorError> {
    for output in call.outputs() {
        let spec = output.spec();
        let bytes = spec.layout.numel() * spec.layout.element_stride();
        // SAFETY: the output is fresh storage for `numel` elements of `element_stride` bytes.
        unsafe { output.as_mut_ptr().write_bytes(marker, bytes) };
    }

    Ok(KernelOutcome::Ready)
}

fn operation<const N: u8>(
    builder: &mut RuntimeBuilder,
    identity: OperationIdentity,
) -> Result<(), TensorError> {
    builder
        .register_operation::<Probe<N>>(OperationSpec {
            identity,
            domain: OperationDomain::ANY,
            effects: EffectSet::PURE,
            failure: FailureBehavior::ContentFallible,
            input_arity: Arity::Exact(1),
            aliases: &[OutputAlias::Fresh],
        })
        .map(|_| ())
}

fn spec(operation: OperationIdentity, name: &'static str, priority: i32) -> KernelSpec {
    KernelSpec {
        operation,
        identity: KernelIdentity {
            name,
            version: "1.0.0",
        },
        priority,
        provider: ProviderIdentity::of::<PartitionProvider>("1.0.0"),
    }
}

/// Counters of the kernels whose `supports` consultations the tests read.
#[derive(Clone, Default)]
struct Counters {
    mixed_any: Arc<AtomicUsize>,
    mixed_integral: Arc<AtomicUsize>,
    legacy_low: Arc<AtomicUsize>,
    legacy_high: Arc<AtomicUsize>,
}

struct PartitionProvider(Counters);

impl Provider for PartitionProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        let counters = &self.0;
        builder.register_dtype(*Quarter::descriptor())?;

        // One Any kernel and one higher-priority Integral kernel, both admitting everything.
        operation::<0>(builder, MIXED)?;
        builder.register_kernel(
            spec(MIXED, "mixed_any", DEFAULT_KERNEL_PRIORITY),
            Marker::<false> {
                marker: 1,
                consulted: Arc::clone(&counters.mixed_any),
            },
        )?;
        builder.register_kernel(
            spec(MIXED, "mixed_integral", 5),
            Marker::<true> {
                marker: 2,
                consulted: Arc::clone(&counters.mixed_integral),
            },
        )?;

        operation::<1>(builder, ANY_ONLY)?;
        builder.register_kernel(
            spec(ANY_ONLY, "any_only", DEFAULT_KERNEL_PRIORITY),
            Marker::<false> {
                marker: 3,
                consulted: Arc::default(),
            },
        )?;

        operation::<2>(builder, INTEGRAL_ONLY)?;
        builder.register_kernel(
            spec(INTEGRAL_ONLY, "integral_only", DEFAULT_KERNEL_PRIORITY),
            Marker::<true> {
                marker: 4,
                consulted: Arc::default(),
            },
        )?;

        // Two kernels that never set the domain, registered high priority first.
        operation::<3>(builder, LEGACY)?;
        builder.register_kernel(
            spec(LEGACY, "legacy_high", 7),
            Legacy {
                marker: 6,
                consulted: Arc::clone(&counters.legacy_high),
            },
        )?;
        builder.register_kernel(
            spec(LEGACY, "legacy_low", DEFAULT_KERNEL_PRIORITY),
            Legacy {
                marker: 5,
                consulted: Arc::clone(&counters.legacy_low),
            },
        )
    }
}

fn runtime(counters: &Counters) -> Runtime {
    Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(PartitionProvider(counters.clone()))
        .expect("partition")
        .build()
        .expect("freeze")
}

fn count(counter: &Arc<AtomicUsize>) -> usize {
    counter.swap(0, Ordering::Relaxed)
}

fn f32_marker<const N: u8>() -> Result<u32, TensorError> {
    let out = Tensor::from_slice(&[0.5f32, 1.5, 2.5])?.apply(Probe::<N>)?;

    Ok(out.to_vec::<f32>()?[0].to_bits())
}

fn i64_marker<const N: u8>() -> Result<i64, TensorError> {
    let out = Tensor::from_slice(&[1i64, 2, 3])?.apply(Probe::<N>)?;

    Ok(out.to_vec::<i64>()?[0])
}

#[test]
fn an_integral_kernel_is_never_offered_to_a_real_float_call_and_is_offered_to_integer_calls() {
    let counters = Counters::default();
    runtime(&counters).enter(|| {
        // F32: the Any kernel runs and the Integral kernel's `supports` is never consulted,
        // although it admits every dtype and outranks the Any kernel.
        assert_eq!(f32_marker::<0>().unwrap(), 0x0101_0101);
        assert_eq!(count(&counters.mixed_integral), 0);
        assert!(count(&counters.mixed_any) > 0);

        // A downstream real float is classified by its capabilities: also excluded.
        let quarter = Tensor::from_slice(&[Quarter(9), Quarter(9)]).unwrap();
        let out = quarter
            .apply(Probe::<0>)
            .unwrap()
            .to_vec::<Quarter>()
            .unwrap();
        assert_eq!(out, [Quarter(1), Quarter(1)]);
        assert_eq!(count(&counters.mixed_integral), 0);

        // I64 and I8 are offered the Integral kernel, which outranks the Any kernel.
        assert_eq!(i64_marker::<0>().unwrap(), 0x0202_0202_0202_0202);
        assert!(count(&counters.mixed_integral) > 0);
        assert!(count(&counters.mixed_any) > 0);

        let small = Tensor::from_slice(&[1i8, 2]).unwrap();
        assert_eq!(
            small.apply(Probe::<0>).unwrap().to_vec::<i8>().unwrap(),
            [2, 2]
        );
        assert!(count(&counters.mixed_integral) > 0);
    });
}

#[test]
fn an_any_kernel_serves_both_and_an_integral_only_operation_rejects_floats() {
    let counters = Counters::default();
    runtime(&counters).enter(|| {
        assert_eq!(f32_marker::<1>().unwrap(), 0x0303_0303);
        assert_eq!(i64_marker::<1>().unwrap(), 0x0303_0303_0303_0303);

        assert_eq!(i64_marker::<2>().unwrap(), 0x0404_0404_0404_0404);
        let error = f32_marker::<2>().expect_err("no kernel is offered to a float");
        assert_eq!(error.kind(), ErrorKind::Catalog);
    });
}

#[test]
fn a_kernel_that_does_not_set_the_domain_is_ranked_as_before_for_every_dtype() {
    let counters = Counters::default();
    runtime(&counters).enter(|| {
        // Both kernels are consulted by every call, once per selection, whatever the dtype.
        assert_eq!(f32_marker::<3>().unwrap(), 0x0606_0606);
        let (high, low) = (count(&counters.legacy_high), count(&counters.legacy_low));
        assert!(high > 0 && high == low);
        assert_eq!(i64_marker::<3>().unwrap(), 0x0606_0606_0606_0606);
        assert_eq!(count(&counters.legacy_high), high);
        assert_eq!(count(&counters.legacy_low), low);
    });

    assert_eq!(<Marker<false> as Kernel>::DOMAIN, KernelDomain::Any);
    assert_eq!(<Legacy as Kernel>::DOMAIN, KernelDomain::Any);
    assert_eq!(KernelDomain::default(), KernelDomain::Any);
}

#[test]
fn forcing_a_kernel_by_name_searches_the_whole_candidate_list() {
    let counters = Counters::default();

    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .expect("builtin")
        .install(PartitionProvider(counters.clone()))
        .expect("partition")
        .dispatch_mode(DispatchMode::force("mixed_integral", "1.0.0"))
        .build()
        .expect("freeze");

    runtime.enter(|| {
        assert_eq!(f32_marker::<0>().unwrap(), 0x0202_0202);
    });
}

/// Registers `kernels` of the CLASH operation as `(name, priority, integral)`.
struct ClashProvider(&'static [(&'static str, i32, bool)]);

impl Provider for ClashProvider {
    fn install(&self, builder: &mut RuntimeBuilder) -> Result<(), TensorError> {
        operation::<4>(builder, CLASH)?;

        for &(name, priority, integral) in self.0 {
            let spec = KernelSpec {
                provider: ProviderIdentity::of::<ClashProvider>("1.0.0"),
                ..spec(CLASH, name, priority)
            };
            let consulted = Arc::default();
            if integral {
                builder.register_kernel(
                    spec,
                    Marker::<true> {
                        marker: 1,
                        consulted,
                    },
                )?;
            } else {
                builder.register_kernel(
                    spec,
                    Marker::<false> {
                        marker: 1,
                        consulted,
                    },
                )?;
            }
        }

        Ok(())
    }
}

fn clash_build(kernels: &'static [(&'static str, i32, bool)]) -> Result<Runtime, TensorError> {
    Runtime::builder().install(ClashProvider(kernels))?.build()
}

#[test]
fn priority_validation_still_rejects_equal_priorities_across_the_partition() {
    for kernels in [
        // Two Integral kernels at one priority.
        &[("a", 5, true), ("b", 5, true)][..],
        // Two Any kernels at one priority.
        &[("a", 5, false), ("b", 5, false)][..],
        // One of each at one priority: the partition does not create a second band.
        &[("a", 5, false), ("b", 5, true)][..],
        // Two defaults, one per domain.
        &[
            ("a", DEFAULT_KERNEL_PRIORITY, false),
            ("b", DEFAULT_KERNEL_PRIORITY, true),
        ][..],
    ] {
        let error = clash_build(kernels).err().expect("ambiguous priorities");
        assert_eq!(error.kind(), ErrorKind::Catalog, "{kernels:?}");
    }

    // Distinct priorities in either domain order build.
    for kernels in [
        &[("a", 5, false), ("b", 7, true)][..],
        &[("a", 7, false), ("b", 5, true)][..],
    ] {
        clash_build(kernels).expect("distinct priorities");
    }
}
