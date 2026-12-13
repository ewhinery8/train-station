//! Exact native multi-axis mask metadata and values on every represented dtype.

use super::one;
use crate::fixture::FIXTURE_DTYPES;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, run_shaped_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

fn attributes(dims: &[i64], keepdim: bool) -> Vec<u8> {
    let mut bytes = vec![u8::from(keepdim)];
    bytes.extend((dims.len() as u32).to_le_bytes());
    bytes.extend(dims.iter().flat_map(|dim| dim.to_le_bytes()));
    bytes
}

#[test]
fn libtorch_mask_reductions_keep_multi_axis_truth_and_byte_output_dtype() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    for dtype in FIXTURE_DTYPES {
        if matches!(dtype.name, "i128" | "u128") {
            continue;
        }

        let truth = one(dtype.name);
        let bytes = (0..12)
            .flat_map(|index| {
                if index % 6 < 3 {
                    vec![0; dtype.width]
                } else {
                    truth.clone()
                }
            })
            .collect();

        let input = Packed {
            code: dtype.code,
            shape: vec![2, 2, 3],
            strides: vec![
                6 * dtype.width as i64,
                3 * dtype.width as i64,
                dtype.width as i64,
            ],
            bytes,
        };

        let output_code = code_of(if dtype.name == "u8" { "u8" } else { "bool" });
        for (recipe, full_value) in [(RecipeId::All, 0), (RecipeId::Any, 1)] {
            for keepdim in [false, true] {
                for dims in [&[0, -1][..], &[][..]] {
                    let (code, shape, values) = run_shaped_in(
                        &context,
                        (
                            recipe,
                            std::slice::from_ref(&input),
                            &attributes(dims, keepdim),
                        ),
                    )
                    .unwrap_or_else(|error| panic!("{} {recipe:?}: {error}", dtype.name));

                    let expected_shape = match (dims.is_empty(), keepdim) {
                        (true, false) => vec![],
                        (true, true) => vec![1, 1, 1],
                        (false, false) => vec![2],
                        (false, true) => vec![1, 2, 1],
                    };

                    assert_eq!(code, output_code, "{} {recipe:?}", dtype.name);
                    assert_eq!(shape, expected_shape, "{} {recipe:?}", dtype.name);
                    assert_eq!(
                        values,
                        if dims.is_empty() {
                            vec![full_value]
                        } else {
                            vec![0, 1]
                        },
                        "{} {recipe:?}",
                        dtype.name
                    );
                }
            }
        }
    }
}
