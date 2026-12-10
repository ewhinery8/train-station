//! Six zero-input constructor adapters. Fixed wire fields are `n, seed, counter, a, b, c`:
//! U64 words, integer endpoints as two's complement, floating parameters as low F32 bits.
//! Uniform, normal and linspace use word 5 for the output dtype (0 keeps legacy F32). Randint
//! and randperm use it too (0 keeps legacy I64); randperm leaves words 3 and 4 zero.
use train_station::{Arange, Distribution, GeneratorState, IntegerRange, Tensor};

use crate::contract::CPU;
use crate::contract::{OperationContract, ValidationOperation, single_output};
use crate::{ValidationError, ValidationErrorKind};
/// The six fixed wire words of a constructor call.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ConstructionWords(pub [u64; 6]);
impl ConstructionWords {
    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, ValidationError> {
        if bytes.len() != 48 {
            return Err(ValidationError::new(
                ValidationErrorKind::Setup,
                "construction attributes require 48 bytes",
            ));
        }

        let mut words = [0; 6];
        for (index, word) in words.iter_mut().enumerate() {
            *word = u64::from_le_bytes(
                bytes[index * 8..index * 8 + 8]
                    .try_into()
                    .expect("checked attribute width"),
            );
        }

        Ok(Self(words))
    }

    /// Encodes the six words as little-endian bytes.
    pub fn encode(self) -> Vec<u8> {
        self.0.into_iter().flat_map(u64::to_le_bytes).collect()
    }
}

macro_rules! construction_adapter {
    ($ty:ident, $name:literal, $version:literal, $recipe:literal, $dtype:literal, $body:expr) => {
        #[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
        pub struct $ty;
        impl ValidationOperation for $ty {
            type Attributes = ConstructionWords;
            fn contract() -> OperationContract {
                OperationContract::new($name, $version)
                    .reference($recipe)
                    .shape_grammar("explicit_constructor")
                    .dtypes(match $name {
                        "linspace" => crate::correctness::linspace_extended::DTYPES,
                        "uniform" | "normal" => crate::correctness::complex_sampler::DTYPES,
                        "randint" => crate::correctness::randint_dtypes::DTYPES,
                        "randperm" => crate::correctness::randperm_dtypes::DTYPES,
                        _ => &[$dtype],
                    })
                    .devices(CPU)
            }

            fn candidate(
                attributes: &ConstructionWords,
                inputs: &[Tensor],
            ) -> Result<Vec<Tensor>, ValidationError> {
                if !inputs.is_empty() {
                    return Err(ValidationError::new(
                        ValidationErrorKind::Setup,
                        "construction takes no inputs",
                    ));
                }

                if $name == "linspace" && matches!(attributes.0[5], 3 | 5 | 6 | 7 | 9 | 16 | 17) {
                    return crate::correctness::linspace_extended::Scenario::decode(
                        &attributes.encode(),
                    )?
                    .candidate();
                }

                if matches!(attributes.0[5], 16 | 17) && matches!($name, "uniform" | "normal") {
                    return crate::correctness::complex_sampler::candidate(
                        $name,
                        *attributes,
                        inputs,
                    );
                }

                if attributes.0[5] != 0 && matches!($name, "uniform" | "normal" | "linspace") {
                    return crate::correctness::real_construction::candidate(
                        $name,
                        *attributes,
                        inputs,
                    );
                }

                if attributes.0[5] != 0 {
                    match $name {
                        "randint" => {
                            return crate::correctness::randint_dtypes::candidate(
                                *attributes,
                                inputs,
                            );
                        }
                        "randperm" => {
                            return crate::correctness::randperm_dtypes::candidate(
                                *attributes,
                                inputs,
                            );
                        }
                        _ => {}
                    }
                }

                let words = attributes.0;
                let result: Result<Tensor, train_station::TensorError> = ($body)(words);
                single_output(result)
            }
        }
    };
}

fn state(words: [u64; 6]) -> GeneratorState {
    GeneratorState::new(words[1]).with_counter(words[2])
}

fn distribution(words: [u64; 6]) -> Distribution {
    Distribution::new(
        f64::from(f32::from_bits(words[3] as u32)),
        f64::from(f32::from_bits(words[4] as u32)),
    )
}
construction_adapter!(
    ArangeValidation,
    "arange",
    "1.0.0",
    "torch.arange@2.14.0",
    "i64",
    |w: [u64; 6]| Tensor::arange(Arange::new(w[3] as i64, w[4] as i64, w[5] as i64))
);
construction_adapter!(
    LinspaceValidation,
    "linspace",
    "1.0.0",
    "torch.linspace@2.14.0",
    "f32",
    |w: [u64; 6]| Tensor::linspace(
        f32::from_bits(w[3] as u32),
        f32::from_bits(w[4] as u32),
        w[0] as usize
    )
);
construction_adapter!(
    UniformValidation,
    "uniform",
    "splitmix-substreams-v1",
    "torch.uniform@2.14.0",
    "f32",
    |w: [u64; 6]| Tensor::uniform(&[w[0] as usize], state(w), distribution(w))
);
construction_adapter!(
    NormalValidation,
    "normal",
    "splitmix-substreams-v1",
    "torch.normal@2.14.0",
    "f32",
    |w: [u64; 6]| Tensor::normal(&[w[0] as usize], state(w), distribution(w))
);
construction_adapter!(
    RandintValidation,
    "randint",
    "splitmix-substreams-v1",
    "torch.randint@2.14.0",
    "i64",
    |w: [u64; 6]| Tensor::randint(
        &[w[0] as usize],
        state(w),
        IntegerRange::new(w[3] as i64, w[4] as i64)
    )
);
construction_adapter!(
    RandpermValidation,
    "randperm",
    "splitmix-substreams-v1",
    "torch.randperm@2.14.0",
    "i64",
    |w: [u64; 6]| Tensor::randperm(w[0] as usize, state(w))
);
pub(crate) fn is_construction(name: &str) -> bool {
    matches!(
        name,
        "arange" | "linspace" | "uniform" | "normal" | "randint" | "randperm"
    )
}
