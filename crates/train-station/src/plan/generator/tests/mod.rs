use crate::runtime::ProviderIdentity;
use crate::{ErrorKind, Runtime, TensorError};

use super::{Generation, GenerationRequest, Generator, GeneratorIdentity, GeneratorSpec};

struct Declined;

impl Generator for Declined {
    fn generate(&self, _: &GenerationRequest<'_>) -> Result<Generation, TensorError> {
        Ok(Generation::Declined("registration fixture"))
    }
}

#[test]
fn generator_names_are_scoped_to_provider_instances_and_priorities_stay_unique() {
    let provider = ProviderIdentity::of::<Declined>("1.0.0");
    let first = GeneratorSpec {
        identity: GeneratorIdentity {
            name: "context-generator",
            version: "1.0.0",
        },
        provider: provider.with_instance(1),
        priority: 1,
    };

    let mut builder = Runtime::builder();
    builder.register_generator(first, Declined).unwrap();

    let duplicate = GeneratorSpec {
        priority: 2,
        ..first
    };

    let error = builder.register_generator(duplicate, Declined).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Catalog);

    let second = GeneratorSpec {
        provider: provider.with_instance(2),
        ..duplicate
    };
    builder.register_generator(second, Declined).unwrap();

    let tied = GeneratorSpec {
        provider: provider.with_instance(3),
        ..second
    };

    let error = builder.register_generator(tied, Declined).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Catalog);
}
