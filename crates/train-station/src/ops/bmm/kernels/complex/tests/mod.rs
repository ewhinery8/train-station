use crate::operation::{Operation, TensorSpec};
use crate::ops::bmm::Bmm;
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{BackwardOptions, C64, C128, ErrorKind, Tensor};

fn empty_shapes<C: crate::dtype::Complex>() {
    for (left_shape, right_shape, output_shape) in [
        ([0, 2, 3], [0, 3, 4], [0, 2, 4]),
        ([2, 3, 0], [2, 0, 4], [2, 3, 4]),
    ] {
        let left = Tensor::from_iter(Vec::<C>::new(), &left_shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();
        let right = Tensor::from_iter(Vec::<C>::new(), &right_shape)
            .unwrap()
            .requires_grad(true)
            .unwrap();

        let output = left.bmm(&right).unwrap();

        assert_eq!(output.shape(), output_shape);
        assert_eq!(output.dtype(), C::descriptor());
        assert!(
            output
                .to_vec::<C>()
                .unwrap()
                .iter()
                .all(|value| value.parts() == (0.0, 0.0))
        );

        let seed = Tensor::from_iter(
            (0..output.numel()).map(|index| C::from_parts(index as f64 + 1.0, -0.5)),
            &output_shape,
        )
        .unwrap();

        output
            .backward_with(BackwardOptions {
                seed: Some(seed),
                retain: false,
            })
            .unwrap();

        for primal in [&left, &right] {
            let gradient = primal.grad().unwrap();
            assert_eq!(gradient.dtype(), C::descriptor());
            assert_eq!(gradient.shape(), primal.shape());
            assert!(gradient.to_vec::<C>().unwrap().is_empty());
        }
    }
}

#[test]
fn empty_complex_batches_and_contractions_preserve_seeded_gradient_geometry() {
    empty_shapes::<C64>();
    empty_shapes::<C128>();
}

#[test]
fn complex_bmm_rejects_batch_broadcast_and_wrong_dtype_or_device() {
    for dtype in [&crate::C64_DTYPE, &crate::C128_DTYPE] {
        let left = Layout::from_shape(&[1, 2, 3], dtype.width()).unwrap();
        let right = Layout::from_shape(&[1, 3, 4], dtype.width()).unwrap();
        let mut inputs = [
            TensorSpec::new(dtype.identity(), &left, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &right, CPU_DEVICE),
        ];

        assert!(Bmm::infer(&Bmm, &inputs).is_ok());

        inputs[1].dtype = crate::F64_DTYPE.identity();
        assert_eq!(
            Bmm::infer(&Bmm, &inputs).unwrap_err().kind(),
            ErrorKind::Dtype
        );

        inputs[1].dtype = dtype.identity();
        inputs[1].device.context = "foreign-bmm";
        assert_eq!(
            Bmm::infer(&Bmm, &inputs).unwrap_err().kind(),
            ErrorKind::Device
        );

        inputs[1].device = CPU_DEVICE;
        let broadcast = Layout::from_shape(&[2, 3, 4], dtype.width()).unwrap();
        inputs[1].layout = &broadcast;

        assert_eq!(
            Bmm::infer(&Bmm, &inputs).unwrap_err().kind(),
            ErrorKind::Shape
        );
    }
}
