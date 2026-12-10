//! Native observations of the exact strided complex cotangents in N2.

use super::super::{ConfigurationDescriptor, NativeContext};
use crate::worker::RecipeId;
use crate::worker::ffi::tests::probe_support::{Packed, code_of, run_vjp_values_in};

#[test]
fn complex_unbroadcast_accepts_strided_cotangents() {
    let stored = [
        (1.0, -2.0),
        (3.0, -4.0),
        (5.0, -6.0),
        (7.0, -8.0),
        (9.0, -10.0),
        (11.0, -12.0),
    ];

    let mut observations = 0;
    for workers in [1, 4] {
        let context = NativeContext::create(&ConfigurationDescriptor::cpu_threads(workers))
            .expect("pinned native context");

        for dtype in ["c64", "c128"] {
            let width = if dtype == "c64" { 8 } else { 16 };
            for recipe in [RecipeId::Add, RecipeId::Sub] {
                for expanded in [false, true] {
                    let seed = Packed {
                        code: code_of(dtype),
                        shape: vec![2, 3],
                        strides: if expanded {
                            vec![0, 0]
                        } else {
                            vec![width, 2 * width]
                        },
                        bytes: bytes(dtype, if expanded { &[(2.0, -3.0); 6] } else { &stored }),
                    };

                    let logical = if expanded {
                        vec![(2.0, -3.0); 6]
                    } else {
                        vec![
                            stored[0], stored[2], stored[4], stored[1], stored[3], stored[5],
                        ]
                    };

                    for reduced in [false, true] {
                        let shapes = if reduced {
                            [vec![3], vec![2, 3]]
                        } else {
                            [vec![2, 3], vec![3]]
                        };

                        let inputs = shapes.map(|shape| {
                            let count = shape.iter().product::<i64>() as usize;
                            Packed {
                                code: code_of(dtype),
                                strides: if shape.len() == 1 {
                                    vec![width]
                                } else {
                                    vec![3 * width, width]
                                },
                                shape,
                                bytes: bytes(dtype, &vec![(1.0, 2.0); count]),
                            }
                        });

                        let expected = if reduced {
                            (0..3)
                                .map(|column| {
                                    (
                                        logical[column].0 + logical[column + 3].0,
                                        logical[column].1 + logical[column + 3].1,
                                    )
                                })
                                .collect()
                        } else {
                            logical.clone()
                        };

                        let (_, gradient) = run_vjp_values_in(
                            &context,
                            (recipe, &inputs, &[]),
                            (&[true, true], &seed),
                        )
                        .expect("strided native VJP");

                        assert_eq!(gradient, bytes(dtype, &expected));
                        observations += 1;
                    }
                }
            }
        }
    }

    assert_eq!(observations, 32);
}

fn bytes(dtype: &str, values: &[(f64, f64)]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&(real, imaginary)| [real, imaginary])
        .flat_map(|component| {
            if dtype == "c64" {
                (component as f32).to_le_bytes().to_vec()
            } else {
                component.to_le_bytes().to_vec()
            }
        })
        .collect()
}
