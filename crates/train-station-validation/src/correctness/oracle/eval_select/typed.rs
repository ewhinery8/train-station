//! Encoded source-map truth: every value bit and both complex components survive selection.

use crate::correctness::cases::copy_public::codec::encode;
use crate::correctness::cases::selection_typed::SelectionScenario;
use crate::fixture::width_of_name;
use crate::worker::{EncodedTensor, GradSlot};

pub(in crate::correctness) fn forward(scenario: &SelectionScenario) -> EncodedTensor {
    let fixture = scenario.fixture();
    let source = fixture.bases()[0].bytes();
    let width = width_of_name(scenario.dtype);
    let indices = scenario.indices();

    let bytes = indices
        .iter()
        .flat_map(|&index| {
            let at = index as usize * width;
            source[at..at + width].iter().copied()
        })
        .collect();

    EncodedTensor::new(vec![indices.len() as u64], bytes)
}

/// Index order is fixed; half contributions accumulate in F32 and narrow only on publication.
pub(in crate::correctness) fn gradients(scenario: &SelectionScenario) -> Vec<GradSlot> {
    let mut sums = vec![(0.0f64, 0.0f64); scenario.source_count()];
    let wide = matches!(scenario.dtype, "f64" | "c128");

    for (&index, (real, imaginary)) in scenario.indices().iter().zip(scenario.seed_values()) {
        let sum = &mut sums[index as usize];
        if wide {
            sum.0 += real;
            sum.1 += imaginary;
        } else {
            sum.0 = f64::from(sum.0 as f32 + real as f32);
            sum.1 = f64::from(sum.1 as f32 + imaginary as f32);
        }
    }

    vec![
        GradSlot::Defined(EncodedTensor::new(
            vec![scenario.source_count() as u64],
            sums.into_iter()
                .flat_map(|sum| encode(scenario.dtype, sum))
                .collect(),
        )),
        GradSlot::Unused,
    ]
}
