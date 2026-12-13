//! Metadata fixtures deliberately have no CUDA context, allocation or launch path.

use crate::cuda::kernel_signature::{
    require_supported_operations, supports_binary, supports_matmul,
};
use crate::kernel::KernelSignature;
use crate::operation::{
    Arity, EffectSet, FailureBehavior, InferredOutputs, Numerics, Operation, OperationDomain,
    OperationIdentity, OperationKey, OperationSpec, OutputAlias, TensorSpec,
};
use crate::ops::{Add, Matmul, Mul};
use crate::runtime::{CPU_DEVICE, DeviceIdentity, MemoryDomain};
use crate::tensor::Layout;
use crate::{
    BuiltinCpuProvider, ErrorKind, F16_DTYPE, F32_DTYPE, F64_DTYPE, I32_DTYPE, Runtime,
    RuntimeBuilder, SliceRange, Tensor, TensorError,
};

const DEVICE: DeviceIdentity =
    DeviceIdentity::new("cuda", "1.0.0", "signature-test").with_memory_domain(MemoryDomain::Device);

fn spec(layout: &Layout) -> TensorSpec<&Layout> {
    TensorSpec::new(F32_DTYPE.identity(), layout, DEVICE)
}

fn signature<'a>(
    inputs: &'a [TensorSpec<&'a Layout>],
    outputs: &'a [TensorSpec<&'a Layout>],
) -> KernelSignature<'a> {
    KernelSignature {
        inputs,
        outputs,
        numerics: Numerics::STRICT,
    }
}

fn binary(layouts: [&Layout; 3], vector: bool) -> bool {
    supports_binary(
        DEVICE,
        signature(&[spec(layouts[0]), spec(layouts[1])], &[spec(layouts[2])]),
        vector,
    )
}

fn matmul(layouts: [&Layout; 3]) -> bool {
    supports_matmul(
        DEVICE,
        signature(&[spec(layouts[0]), spec(layouts[1])], &[spec(layouts[2])]),
    )
}

#[test]
fn cuda_registration_and_binding_reject_unsupported_signatures() {
    registration_requires_the_canonical_operations();
    binary_shapes_and_empty_geometry();
    matmul_shapes_and_empty_geometry();
    dtype_device_width_and_arity();
    offset_and_strided_views();
}

#[test]
fn tall_matmul_grid_boundaries() {
    for rows in [2_097_120, 2_097_121] {
        for inner in [0, 1] {
            for columns in [0, 1] {
                let left = Layout::from_shape(&[rows, inner], 4).unwrap();
                let right = Layout::from_shape(&[inner, columns], 4).unwrap();
                let output = Layout::from_shape(&[rows, columns], 4).unwrap();

                assert_eq!(
                    matmul([&left, &right, &output]),
                    columns == 0 || rows == 2_097_120,
                    "M={rows}, K={inner}, N={columns}"
                );

                let wrong_inner = Layout::from_shape(&[inner + 1, columns], 4).unwrap();
                assert!(!matmul([&left, &wrong_inner, &output]));

                let wrong_output = Layout::from_shape(&[rows + 1, columns], 4).unwrap();
                assert!(!matmul([&left, &right, &wrong_output]));
            }
        }
    }

    // The X limit is also irrelevant when M=0; exercise it without allocations.
    #[cfg(target_pointer_width = "64")]
    for rows in [0, 1] {
        for columns in [i32::MAX as usize * 32, i32::MAX as usize * 32 + 1] {
            let left = Layout::from_shape(&[rows, 0], 4).unwrap();
            let right = Layout::from_shape(&[0, columns], 4).unwrap();
            let output = Layout::from_shape(&[rows, columns], 4).unwrap();

            assert_eq!(
                matmul([&left, &right, &output]),
                rows == 0 || columns == i32::MAX as usize * 32
            );
        }
    }
}

/// A different Rust operation that shares a canonical public name and attribute type.
struct Impostor<const SLOT: u8>;

impl<const SLOT: u8> Operation for Impostor<SLOT> {
    type Attributes = ();
    type Output = Tensor;

    fn attributes(&self) -> &() {
        &()
    }

    fn infer(_: &(), _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Err(TensorError::new(
            ErrorKind::Device,
            "fixture has no inference",
        ))
    }

    fn key(_: &()) -> Option<OperationKey> {
        None
    }
}

struct MatmulImpostor;

impl Operation for MatmulImpostor {
    type Attributes = Matmul;
    type Output = Tensor;

    fn attributes(&self) -> &Matmul {
        const ATTRIBUTES: Matmul = Matmul::new(false, false);
        &ATTRIBUTES
    }

    fn infer(_: &Matmul, _: &[TensorSpec<&Layout>]) -> Result<InferredOutputs, TensorError> {
        Err(TensorError::new(
            ErrorKind::Device,
            "fixture has no inference",
        ))
    }

    fn key(_: &Matmul) -> Option<OperationKey> {
        None
    }
}

fn operation_spec(name: &'static str, failure: FailureBehavior) -> OperationSpec {
    OperationSpec {
        identity: OperationIdentity {
            name,
            version: "1.0.0",
        },
        domain: OperationDomain::ANY,
        effects: EffectSet::PURE,
        failure,
        input_arity: Arity::Exact(2),
        aliases: &[OutputAlias::Fresh],
    }
}

/// Registers add, mul and matmul, substituting a same-named impostor where `fake` is set.
fn operations(fake: [bool; 3]) -> RuntimeBuilder {
    let mut builder = Runtime::builder();
    let failure = FailureBehavior::ContentTotal;
    let fallible = FailureBehavior::ContentFallible;

    let results = [
        if fake[0] {
            builder.register_operation::<Impostor<0>>(operation_spec("add", fallible))
        } else {
            builder.register_operation::<Add>(operation_spec("add", failure))
        },
        if fake[1] {
            builder.register_operation::<Impostor<1>>(operation_spec("mul", fallible))
        } else {
            builder.register_operation::<Mul>(operation_spec("mul", failure))
        },
        if fake[2] {
            builder.register_operation::<MatmulImpostor>(operation_spec("matmul", fallible))
        } else {
            builder.register_operation::<Matmul>(operation_spec("matmul", failure))
        },
    ];

    for result in results {
        result.unwrap();
    }

    builder
}

fn registration_requires_the_canonical_operations() {
    let installed = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    require_supported_operations(&installed).unwrap();
    require_supported_operations(&operations([false; 3])).unwrap();

    for (slot, name) in ["add", "mul", "matmul"].into_iter().enumerate() {
        let mut fake = [false; 3];
        fake[slot] = true;
        let message = require_supported_operations(&operations(fake))
            .expect_err("a distinct operation sharing the public name is refused")
            .to_string();
        assert!(message.contains(name), "{message}");
    }

    let missing = Runtime::builder();
    assert!(require_supported_operations(&missing).is_err());
}

fn binary_shapes_and_empty_geometry() {
    for shape in [&[][..], &[0], &[0, 3], &[1], &[4], &[257], &[3, 5]] {
        let layout = Layout::from_shape(shape, 4).unwrap();
        assert!(binary([&layout; 3], false), "{shape:?}");
        assert_eq!(binary([&layout; 3], true), layout.numel() >= 4);
    }

    let matrix = Layout::from_shape(&[2, 3], 4).unwrap();
    for shape in [&[6][..], &[3, 2], &[2, 4], &[0, 3]] {
        let wrong = Layout::from_shape(shape, 4).unwrap();
        for vector in [false, true] {
            assert!(!binary([&matrix, &matrix, &wrong], vector));
            assert!(!binary([&matrix, &wrong, &matrix], vector));
            assert!(!binary([&wrong, &matrix, &matrix], vector));
        }
    }

    let empty = Layout::from_shape(&[0, 3], 4).unwrap();
    let other_empty = Layout::from_shape(&[3, 0], 4).unwrap();
    assert!(!binary([&empty, &empty, &other_empty], false));
    #[cfg(target_pointer_width = "64")]
    {
        let too_long = Layout::from_shape(&[i32::MAX as usize * 256 + 1], 4).unwrap();
        assert!(!binary([&too_long; 3], false));
        assert!(!binary([&too_long; 3], true));
    }
}

fn matmul_shapes_and_empty_geometry() {
    for (rows, inner, columns) in [(2, 3, 5), (0, 3, 5), (2, 3, 0), (2, 0, 5), (0, 0, 0)] {
        let left = Layout::from_shape(&[rows, inner], 4).unwrap();
        let right = Layout::from_shape(&[inner, columns], 4).unwrap();
        let output = Layout::from_shape(&[rows, columns], 4).unwrap();
        assert!(matmul([&left, &right, &output]));

        let wrong_inner = Layout::from_shape(&[inner + 1, columns], 4).unwrap();
        assert!(!matmul([&left, &wrong_inner, &output]));

        let wrong_output = Layout::from_shape(&[rows + 1, columns], 4).unwrap();
        assert!(!matmul([&left, &right, &wrong_output]));

        let wrong_output = Layout::from_shape(&[rows, columns + 1], 4).unwrap();
        assert!(!matmul([&left, &right, &wrong_output]));
    }

    let matrix = Layout::from_shape(&[2, 2], 4).unwrap();
    for shape in [&[][..], &[4], &[1, 2, 2]] {
        let wrong_rank = Layout::from_shape(shape, 4).unwrap();
        for index in 0..3 {
            let mut layouts = [&matrix; 3];
            layouts[index] = &wrong_rank;
            assert!(!matmul(layouts));
        }
    }

    let tall = Layout::from_shape(&[65535 * 32 + 1, 2], 4).unwrap();
    assert!(!matmul([&tall, &matrix, &tall]));
    #[cfg(target_pointer_width = "64")]
    {
        let wide = Layout::from_shape(&[2, i32::MAX as usize * 32 + 1], 4).unwrap();
        assert!(!matmul([&matrix, &wide, &wide]));
    }
}

fn dtype_device_width_and_arity() {
    for dtype in [&F64_DTYPE, &F16_DTYPE, &I32_DTYPE] {
        let layout = Layout::from_shape(&[2, 2], dtype.element_stride()).unwrap();
        let specs = [TensorSpec::new(dtype.identity(), &layout, DEVICE); 3];
        let signature = signature(&specs[..2], &specs[2..]);

        assert!(!supports_binary(DEVICE, signature, false));
        assert!(!supports_binary(DEVICE, signature, true));
        assert!(!supports_matmul(DEVICE, signature));
    }

    let matrix = Layout::from_shape(&[2, 2], 4).unwrap();
    let wide = Layout::from_shape(&[2, 2], 8).unwrap();
    for index in 0..3 {
        let mut specs = [spec(&matrix); 3];
        for bad in [
            TensorSpec {
                dtype: F64_DTYPE.identity(),
                ..spec(&matrix)
            },
            TensorSpec {
                device: CPU_DEVICE,
                ..spec(&matrix)
            },
            TensorSpec {
                device: DEVICE.with_context("another-context"),
                ..spec(&matrix)
            },
            spec(&wide),
        ] {
            specs[index] = bad;
            let signature = signature(&specs[..2], &specs[2..]);
            assert!(!supports_binary(DEVICE, signature, false));
            assert!(!supports_binary(DEVICE, signature, true));
            assert!(!supports_matmul(DEVICE, signature));
        }
    }

    let specs = [spec(&matrix); 3];
    for count in [0, 1, 3] {
        let signature = signature(&specs[..count], &specs[..1]);
        assert!(!supports_binary(DEVICE, signature, false));
        assert!(!supports_matmul(DEVICE, signature));
    }
    for count in [0, 2, 3] {
        let signature = signature(&specs[..2], &specs[..count]);
        assert!(!supports_binary(DEVICE, signature, false));
        assert!(!supports_matmul(DEVICE, signature));
    }
}

fn offset_and_strided_views() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();

    runtime.enter(|| {
        let base = Tensor::from_iter([0.0f32; 32], &[32]).unwrap();
        let dense = Layout::from_shape(&[4], 4).unwrap();
        for start in [0, 1, 4] {
            let view = base.slice(0, SliceRange::new(start, start + 4)).unwrap();
            assert!(binary([view.layout(), view.layout(), &dense], false));
            assert_eq!(
                binary([view.layout(), view.layout(), &dense], true),
                start % 4 == 0
            );
            assert_eq!(binary([&dense, &dense, view.layout()], false), start == 0);
            assert_eq!(binary([&dense, &dense, view.layout()], true), start == 0);
        }

        let matrix = base.reshape(&[8, 4]).unwrap();
        let offset = matrix.slice(0, SliceRange::new(1, 5)).unwrap();
        let strided = offset.slice(1, SliceRange::new(1, 3)).unwrap();
        let transpose = strided.transpose(0, 1).unwrap();
        let output = Layout::from_shape(&[4, 4], 4).unwrap();
        assert_eq!(strided.layout().address_span(), Some((20, 76)));
        assert!(matmul([strided.layout(), transpose.layout(), &output]));

        let output = Layout::from_shape(&[2, 2], 4).unwrap();
        assert!(matmul([transpose.layout(), strided.layout(), &output]));
        assert!(!matmul([
            transpose.layout(),
            strided.layout(),
            strided.layout()
        ]));

        let compact = base.reshape(&[8, 4]).unwrap();
        let expanded = compact.narrow(0, 0, 1).unwrap().expand(&[8, 4]).unwrap();
        assert!(!expanded.layout().is_contiguous());
        for vector in [false, true] {
            assert!(!binary(
                [expanded.layout(), compact.layout(), compact.layout()],
                vector
            ));
        }

        let offset_output = compact.slice(0, SliceRange::new(1, 5)).unwrap();
        assert!(offset_output.layout().is_contiguous());
        assert!(!matmul([
            strided.layout(),
            transpose.layout(),
            offset_output.layout()
        ]));
        assert!(!binary([strided.layout(); 3], false));

        let transposed_output = compact.transpose(0, 1).unwrap();
        let left = Layout::from_shape(&[4, 2], 4).unwrap();
        let right = Layout::from_shape(&[2, 8], 4).unwrap();
        assert!(!matmul([&left, &right, transposed_output.layout()]));
    });
}
