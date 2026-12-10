//! Bounded failure-preserving value minimization over immutable fixture topology.
use crate::{Fixture, StorageBase, ValidationError};
/// Bounded value minimization keeps every base, alias, leaf, shape and recipe.
pub fn minimize(
    fixture: &Fixture,
    mut still_fails: impl FnMut(Vec<u8>) -> bool,
) -> Result<Fixture, ValidationError> {
    let mut bases = fixture.bases().to_vec();
    let mut remaining = 64;
    for index in 0..bases.len() {
        let length = bases[index].bytes().len();
        let mut chunk = length.div_ceil(2).max(1);
        while chunk > 0 && remaining > 0 {
            for start in (0..length).step_by(chunk) {
                if remaining == 0 {
                    break;
                }

                let mut bytes = bases[index].bytes().to_vec();
                let end = (start + chunk).min(length);

                if bytes[start..end].iter().all(|byte| *byte == 0) {
                    continue;
                }

                bytes[start..end].fill(0);
                let previous = bases[index].clone();
                bases[index] = StorageBase::typed(
                    previous.id(),
                    previous.dtype(),
                    (previous.shape().to_vec(), bytes),
                );

                let candidate = rebuilt(fixture, bases.clone());
                remaining -= 1;

                if !still_fails(candidate.encode()?) {
                    bases[index] = previous;
                }
            }

            if chunk == 1 {
                break;
            }
            chunk = chunk.div_ceil(2);
        }
    }
    Ok(rebuilt(fixture, bases))
}

fn rebuilt(fixture: &Fixture, bases: Vec<StorageBase>) -> Fixture {
    Fixture::new(bases, fixture.tensors().to_vec())
        .with_output_ordinals(fixture.output_ordinals().to_vec())
        .with_generation_seed(fixture.generation_seed())
}
