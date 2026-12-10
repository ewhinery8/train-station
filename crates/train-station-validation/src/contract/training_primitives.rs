//! Current-build primitive graph controls; never a prior-binary identity.
//! Frozen finite panels permit immutable scalar/reduction preparation. Ordinary
//! adapters prepare each invocation; warm timing owns the same preparation in Hold.
use train_station::{ReduceOptions, Tensor, TensorError};

use crate::contract::{
    AttentionWords, CrossEntropyWords, NormalizationWords, OperationContract, ValidationOperation,
};
use crate::{ValidationError, ValidationErrorKind};
fn scalar(value: f32) -> Result<Tensor, ValidationError> {
    Tensor::scalar(value).map_err(super::operation_error)
}

fn reject(message: &str) -> ValidationError {
    ValidationError::new(ValidationErrorKind::Setup, message)
}

enum Parameters {
    Norm {
        words: NormalizationWords,
        layer: bool,
        reduction: ReduceOptions,
        epsilon: Tensor,
    },
    Entropy {
        reduction: ReduceOptions,
        coefficients: Option<[Tensor; 2]>,
    },
    Attention {
        words: AttentionWords,
        scale: Tensor,
    },
}

/// Invocation-owner preparation for the frozen primitive timing controls.
pub(crate) struct PreparedTrainingPrimitives(Parameters);
impl PreparedTrainingPrimitives {
    pub(crate) fn new(
        operation: &str,
        attributes: &[u8],
        inputs: &[Tensor],
    ) -> Result<Option<Self>, ValidationError> {
        Ok(Some(match operation {
            "layer_norm_primitives" => {
                Self::normalization(NormalizationWords::decode(attributes)?, true, inputs)?
            }
            "rms_norm_primitives" => {
                Self::normalization(NormalizationWords::decode(attributes)?, false, inputs)?
            }
            "cross_entropy_primitives" => {
                Self::entropy(CrossEntropyWords::decode(attributes)?, inputs)?
            }
            "scaled_dot_product_attention_primitives" => {
                Self::attention(AttentionWords::decode(attributes)?, inputs)?
            }
            _ => return Ok(None),
        }))
    }

    fn normalization(
        words: NormalizationWords,
        layer: bool,
        inputs: &[Tensor],
    ) -> Result<Self, ValidationError> {
        let rank = words.0[0] as usize;
        let epsilon = f64::from_bits(words.0[2]) as f32;

        if inputs.is_empty()
            || rank == 0
            || rank > inputs[0].rank()
            || !(epsilon > 0.0 && epsilon.is_finite())
            || words.0[1] > if layer { 3 } else { 1 }
            || inputs.len() != 1 + (words.0[1] & 1 != 0) as usize + (words.0[1] & 2 != 0) as usize
        {
            return Err(reject(
                "primitive norm outside frozen finite positive-epsilon control",
            ));
        }

        let axes: Vec<_> = (inputs[0].rank() - rank..inputs[0].rank())
            .map(|axis| axis as isize)
            .collect();

        Ok(Self(Parameters::Norm {
            words,
            layer,
            reduction: ReduceOptions::new(axes, true),
            epsilon: scalar(epsilon)?,
        }))
    }

    fn entropy(words: CrossEntropyWords, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        let smoothing = f64::from_bits(words.0[2]);

        if inputs.len() != 2
            || inputs[0].rank() != 2
            || words.0[0] != 1
            || !smoothing.is_finite()
            || !(0.0..=1.0).contains(&smoothing)
        {
            return Err(reject(
                "primitive CE requires valid nonignored rank2 mean control",
            ));
        }

        let coefficients = if smoothing == 0.0 {
            None
        } else {
            let smoothing = smoothing as f32;
            Some([scalar(-(1.0 - smoothing))?, scalar(-smoothing)?])
        };

        Ok(Self(Parameters::Entropy {
            reduction: ReduceOptions::new(vec![1], false),
            coefficients,
        }))
    }

    fn attention(words: AttentionWords, inputs: &[Tensor]) -> Result<Self, ValidationError> {
        words.options()?;
        if words.0[0] & 1 != 0
            || words.0[1] == 1
            || inputs.len() != 3 + usize::from(words.0[1] != 0)
            || inputs[0].rank() != 2
        {
            return Err(reject(
                "primitive attention requires rank2 noncausal none/F32 mask control",
            ));
        }

        let scale = if words.0[0] & 2 != 0 {
            f64::from_bits(words.0[2])
        } else {
            1.0 / (inputs[0].shape()[1] as f64).sqrt()
        };

        Ok(Self(Parameters::Attention {
            words,
            scale: scalar(scale as f32)?,
        }))
    }

    pub(crate) fn apply(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, ValidationError> {
        let output = match &self.0 {
            Parameters::Norm {
                words,
                layer,
                reduction,
                epsilon,
            } => normalize(inputs, (*words, *layer), (reduction, epsilon)),
            Parameters::Entropy {
                reduction,
                coefficients,
            } => entropy(inputs, reduction, coefficients.as_ref()),
            Parameters::Attention { words, scale } => attention(inputs, *words, scale),
        }
        .map_err(super::operation_error)?;

        Ok(vec![output])
    }
}

fn normalize(
    inputs: &[Tensor],
    (words, layer): (NormalizationWords, bool),
    (options, epsilon): (&ReduceOptions, &Tensor),
) -> Result<Tensor, TensorError> {
    let centered = if layer {
        inputs[0].sub(&inputs[0].mean_dims(options)?)?
    } else {
        inputs[0].clone()
    };

    let scale = centered
        .square()?
        .mean_dims(options)?
        .add(epsilon)?
        .rsqrt()?;
    let mut output = centered.mul(&scale)?;

    if words.0[1] & 1 != 0 {
        output = output.mul(&inputs[1])?;
    }
    if words.0[1] & 2 != 0 {
        output = output.add(&inputs[1 + usize::from(words.0[1] & 1 != 0)])?;
    }

    Ok(output)
}

fn entropy(
    inputs: &[Tensor],
    options: &ReduceOptions,
    coefficients: Option<&[Tensor; 2]>,
) -> Result<Tensor, TensorError> {
    let log = inputs[0].log_softmax(1)?;
    let selected = log.gather(1, &inputs[1].unsqueeze(1)?)?.squeeze(Some(1))?;

    if let Some([alpha, smoothing]) = coefficients {
        let nll = selected.mul(alpha)?;
        let smooth = log.mean_dims(options)?.mul(smoothing)?;
        nll.add(&smooth)?.mean()
    } else {
        selected.neg()?.mean()
    }
}

fn attention(
    inputs: &[Tensor],
    words: AttentionWords,
    scale: &Tensor,
) -> Result<Tensor, TensorError> {
    let mut scores = inputs[0].matmul(&inputs[1].transpose(0, 1)?)?.mul(scale)?;

    if words.0[1] == 2 {
        scores = scores.add(&inputs[3])?;
    }

    scores.softmax(-1)?.matmul(&inputs[2])
}

macro_rules! training_adapter {
    ($type:ident, $name:literal, $attributes:ty, $body:expr) => {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $type;
        impl ValidationOperation for $type {
            type Attributes = $attributes;
            fn contract() -> OperationContract {
                OperationContract::new($name, "1.0.0")
                    .shape_grammar("frozen_finite_training_control")
                    .output_arity(1)
                    .dtypes(&["f32", "i64"])
                    .devices(&["cpu"])
                    .derivative_order(1)
            }

            fn candidate(
                words: &Self::Attributes,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                ($body)(words, inputs)
            }
        }
    };
}
training_adapter!(
    LayerNormPrimitives,
    "layer_norm_primitives",
    NormalizationWords,
    |words: &NormalizationWords, inputs: &[Tensor]| PreparedTrainingPrimitives::normalization(
        *words, true, inputs
    )?
    .apply(inputs)
);
training_adapter!(
    RmsNormPrimitives,
    "rms_norm_primitives",
    NormalizationWords,
    |words: &NormalizationWords, inputs: &[Tensor]| PreparedTrainingPrimitives::normalization(
        *words, false, inputs
    )?
    .apply(inputs)
);
training_adapter!(
    CrossEntropyPrimitives,
    "cross_entropy_primitives",
    CrossEntropyWords,
    |words: &CrossEntropyWords, inputs: &[Tensor]| PreparedTrainingPrimitives::entropy(
        *words, inputs
    )?
    .apply(inputs)
);
training_adapter!(
    AttentionPrimitives,
    "scaled_dot_product_attention_primitives",
    AttentionWords,
    |words: &AttentionWords, inputs: &[Tensor]| PreparedTrainingPrimitives::attention(
        *words, inputs
    )?
    .apply(inputs)
);
