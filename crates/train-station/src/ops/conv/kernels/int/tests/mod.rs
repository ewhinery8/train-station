use crate::operation::{Operation, TensorSpec};
use crate::ops::conv::{Conv, ConvOptions};
use crate::runtime::CPU_DEVICE;
use crate::tensor::Layout;
use crate::{ErrorKind, Tensor};

#[test]
fn integer_convolutions_match_widened_oracles_and_preserve_empty_batches() {
    macro_rules! check {
        ($scalar:ty) => {{
            let input_values: [$scalar; 4] = [1, 2, 3, 4];
            let weight_values: [$scalar; 2] = [2, 1];
            let bias_values: [$scalar; 1] = [1];
            let input = Tensor::from_iter(input_values, &[1, 1, 4]).unwrap();
            let weight = Tensor::from_iter(weight_values, &[1, 1, 2]).unwrap();
            let bias = Tensor::from_iter(bias_values, &[1]).unwrap();
            let expected = [1i128, 2, 3].map(|value| (2 * value + value + 1 + 1) as $scalar);

            let output = input
                .conv1d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();

            assert_eq!(output.shape(), &[1, 1, 3]);
            assert_eq!(output.dtype(), input.dtype());
            assert_eq!(output.to_vec::<$scalar>().unwrap(), expected);
            assert!(!output.tracks_grad());

            let input = input.reshape(&[1, 1, 1, 4]).unwrap();
            let weight = weight.reshape(&[1, 1, 1, 2]).unwrap();
            let output = input
                .conv2d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();

            assert_eq!(output.shape(), &[1, 1, 1, 3]);
            assert_eq!(output.to_vec::<$scalar>().unwrap(), expected);

            let empty = Tensor::from_iter(Vec::<$scalar>::new(), &[0, 1, 4]).unwrap();
            let weight = weight.reshape(&[1, 1, 2]).unwrap();

            let output = empty
                .conv1d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();

            assert_eq!(output.shape(), &[0, 1, 3]);
            assert!(output.to_vec::<$scalar>().unwrap().is_empty());

            let output = empty
                .reshape(&[0, 1, 1, 4])
                .unwrap()
                .conv2d(
                    &weight.reshape(&[1, 1, 1, 2]).unwrap(),
                    Some(&bias),
                    ConvOptions::default(),
                )
                .unwrap();

            assert_eq!(output.shape(), &[0, 1, 1, 3]);
            assert!(output.to_vec::<$scalar>().unwrap().is_empty());

            assert_eq!(
                input.requires_grad(true).err().unwrap().kind(),
                ErrorKind::Dtype
            );
        }};
    }
    check!(i8);
    check!(u8);
    check!(i16);
    check!(i32);
    check!(i64);
}

#[test]
fn integer_convolution_wraps_after_widened_products_and_bias() {
    macro_rules! check {
        ($scalar:ty) => {{
            let input = Tensor::from_iter([<$scalar>::MAX; 2], &[1, 1, 2]).unwrap();
            let weight_values: [$scalar; 2] = [2; 2];
            let bias_values: [$scalar; 1] = [1];
            let weight = Tensor::from_iter(weight_values, &[1, 1, 2]).unwrap();
            let bias = Tensor::from_iter(bias_values, &[1]).unwrap();
            let expected = ((<$scalar>::MAX as i128) * 4 + 1) as $scalar;

            let one = input
                .conv1d(&weight, Some(&bias), ConvOptions::default())
                .unwrap();

            assert_eq!(one.to_vec::<$scalar>().unwrap(), [expected]);

            let two = input
                .reshape(&[1, 1, 1, 2])
                .unwrap()
                .conv2d(
                    &weight.reshape(&[1, 1, 1, 2]).unwrap(),
                    Some(&bias),
                    ConvOptions::default(),
                )
                .unwrap();

            assert_eq!(two.to_vec::<$scalar>().unwrap(), [expected]);
        }};
    }
    check!(i8);
    check!(u8);
    check!(i16);
    check!(i32);
    check!(i64);
}

#[test]
fn integer_convolution_rejects_mismatched_dtype_device_and_bias_broadcast() {
    for dtype in [
        &crate::I8_DTYPE,
        &crate::U8_DTYPE,
        &crate::I16_DTYPE,
        &crate::I32_DTYPE,
        &crate::I64_DTYPE,
    ] {
        let input = Layout::from_shape(&[1, 1, 4], dtype.width()).unwrap();
        let weight = Layout::from_shape(&[2, 1, 2], dtype.width()).unwrap();
        let bias = Layout::from_shape(&[2], dtype.width()).unwrap();
        let attributes = Conv::<1>::new(&input, &weight, ConvOptions::default())
            .unwrap()
            .with_bias(true);
        let mut inputs = [
            TensorSpec::new(dtype.identity(), &input, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &weight, CPU_DEVICE),
            TensorSpec::new(dtype.identity(), &bias, CPU_DEVICE),
        ];

        assert!(Conv::<1>::infer(&attributes, &inputs).is_ok());

        for ordinal in 0..3 {
            inputs[ordinal].dtype = crate::F32_DTYPE.identity();
            assert_eq!(
                Conv::<1>::infer(&attributes, &inputs).unwrap_err().kind(),
                ErrorKind::Dtype
            );

            inputs[ordinal].dtype = dtype.identity();
            inputs[ordinal].device.context = "foreign-conv";
            assert_eq!(
                Conv::<1>::infer(&attributes, &inputs).unwrap_err().kind(),
                ErrorKind::Device
            );

            inputs[ordinal].device = CPU_DEVICE;
        }

        let scalar_bias = Layout::from_shape(&[], dtype.width()).unwrap();
        inputs[2].layout = &scalar_bias;

        assert_eq!(
            Conv::<1>::infer(&attributes, &inputs).unwrap_err().kind(),
            ErrorKind::Shape
        );
    }
}
