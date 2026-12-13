//! Typed attention recipe acceptance, including floating-mask and nonuniform seeded VJPs.

use crate::contract::AttentionWords;
use crate::fixture::FixtureDtype;
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, run_shaped_in, run_vjp_in};
use crate::worker::ffi::{ConfigurationDescriptor, NativeContext};

fn packed(dtype: &str, shape: &[i64], values: &[f64]) -> Packed {
    let identity = FixtureDtype::named(dtype).unwrap();
    let bytes = match dtype {
        "f64" => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        "f16" | "bf16" => values
            .iter()
            .flat_map(|&value| {
                if dtype == "bf16" {
                    train_station::Bf16::from_f32(value as f32).to_bits()
                } else {
                    train_station::F16::from_f32(value as f32).to_bits()
                }
                .to_le_bytes()
            })
            .collect(),
        _ => unreachable!("attention probe dtype"),
    };

    let mut stride = identity.width as i64;
    let mut strides = vec![stride; shape.len()];
    for axis in (0..shape.len()).rev() {
        strides[axis] = stride;
        stride *= shape[axis];
    }

    Packed {
        code: identity.code,
        shape: shape.to_vec(),
        strides,
        bytes,
    }
}

#[test]
fn real_attention_native_accepts_new_dtypes_masks_and_nonuniform_seeded_vjps() {
    let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();
    for dtype in ["f64", "f16", "bf16"] {
        for (causal, masked, broadcast) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (false, false, true),
        ] {
            let name = format!("causal={causal},mask={masked},broadcast={broadcast}");

            let shapes = if broadcast {
                vec![vec![2, 2, 3], vec![1, 7, 3], vec![2, 7, 5]]
            } else {
                vec![vec![2, 3], vec![7, 3], vec![7, 5]]
            };

            let mut inputs: Vec<_> = shapes
                .iter()
                .enumerate()
                .map(|(slot, shape)| {
                    let values: Vec<_> = (0..shape.iter().product::<i64>())
                        .map(|index| ((index + slot as i64) % 11) as f64 * 0.125 - 0.5)
                        .collect();
                    packed(dtype, shape, &values)
                })
                .collect();

            if masked {
                inputs.push(packed(
                    dtype,
                    &[1, 7],
                    &[0.0, -0.125, 0.25, -0.5, 0.0, 0.125, -0.25],
                ));
            }

            let attributes = AttentionWords([
                if causal { 3 } else { 2 },
                if masked { 2 } else { 0 },
                0.5f64.to_bits(),
            ])
            .encode();
            let words = AttentionWords::decode(&attributes).unwrap();
            assert!(words.options().is_ok());

            let request = (
                RecipeId::Attention,
                inputs.as_slice(),
                attributes.as_slice(),
            );
            let (code, shape, _) = run_shaped_in(&context, request).unwrap();
            assert_eq!(
                code,
                FixtureDtype::named(dtype).unwrap().code,
                "{dtype}/{name}"
            );

            let values: Vec<_> = (0..shape.iter().product::<i64>())
                .map(|index| [-1.0, 0.25, 0.5, -0.75, 1.5][index as usize % 5])
                .collect();
            let seed = packed(dtype, &shape, &values);
            run_vjp_in(&context, request, (&vec![true; inputs.len()], &seed)).unwrap();
        }
    }
}
