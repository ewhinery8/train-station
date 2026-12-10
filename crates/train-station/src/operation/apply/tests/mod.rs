use crate::consist::Consist;
use crate::operation::FromTensors;
use crate::tests::Arm;
use crate::{Tensor, TensorError};

use super::from_consist;

#[test]
fn three_inline_outputs_convert_to_a_tuple_without_allocating() {
    let values = [1.0f32, 2.0, 3.0].map(|value| Tensor::scalar(value).unwrap());
    let probe = Arm::new();
    let output: (Tensor, Tensor, Tensor) = from_consist(Consist::Three(values)).unwrap();
    let allocations = probe.hits();
    drop(probe);

    assert_eq!(allocations, 0);
    assert_eq!(output.0.to_vec::<f32>().unwrap(), [1.0]);
    assert_eq!(output.1.to_vec::<f32>().unwrap(), [2.0]);
    assert_eq!(output.2.to_vec::<f32>().unwrap(), [3.0]);
}

#[test]
fn four_inline_outputs_use_the_extension_conversion_contract() {
    struct Outputs(Vec<Tensor>);

    impl FromTensors for Outputs {
        fn from_tensors(tensors: Vec<Tensor>) -> Result<Self, TensorError> {
            Ok(Self(tensors))
        }
    }

    let values = [1.0f32, 2.0, 3.0, 4.0].map(|value| Tensor::scalar(value).unwrap());
    let output: Outputs = from_consist(Consist::Four(values)).unwrap();

    assert_eq!(output.0.len(), 4);
    for (index, tensor) in output.0.into_iter().enumerate() {
        assert_eq!(tensor.to_vec::<f32>().unwrap(), [(index + 1) as f32]);
    }
}
