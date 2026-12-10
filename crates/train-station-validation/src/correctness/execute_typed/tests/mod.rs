use super::typed_inputs;
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn i64_view(layout: TensorLayout, recipe: ViewRecipe, values: &[i64]) -> Fixture {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let base = StorageBase::typed("index", "i64", (vec![2, 3], bytes));
    let view = FixtureTensor::new(
        "index",
        layout,
        TensorIdentity {
            base_id: "index".to_string(),
            leaf_id: None,
            view_recipe: recipe,
        },
    );

    Fixture::new(vec![base], vec![view])
}

/// Integers above `2^24`, which `as f32` would move, come out in the order the
/// view reads them: a transpose walks the stored columns, not the stored rows.
#[test]
fn exact_integers_follow_the_view_and_survive_above_two_to_the_24() {
    let stored = [16_777_217, 16_777_219, -5, i64::MAX, i64::MIN, 7];
    let transposed = i64_view(
        TensorLayout {
            shape: vec![3, 2],
            byte_strides: vec![8, 24],
            byte_offset: 0,
        },
        ViewRecipe::Transpose { dim0: 0, dim1: 1 },
        &stored,
    );

    let typed = typed_inputs(&transposed).expect("typed inputs");
    assert_eq!(typed.dtypes, ["i64"]);
    assert_eq!(
        typed.exact_i64,
        [Some(vec![
            16_777_217,
            i64::MAX,
            16_777_219,
            i64::MIN,
            -5,
            7
        ])]
    );

    let unrounded = typed.exact_i64[0].as_ref().expect("integers");
    assert!(unrounded.iter().any(|&word| word as f32 as i64 != word));
}

#[test]
fn floats_and_bools_carry_a_dtype_and_no_integers() {
    let float = Fixture::new(
        vec![StorageBase::new(
            "x",
            vec![1],
            1.0f32.to_le_bytes().to_vec(),
        )],
        vec![FixtureTensor::new(
            "x",
            TensorLayout {
                shape: vec![1],
                byte_strides: vec![4],
                byte_offset: 0,
            },
            TensorIdentity {
                base_id: "x".to_string(),
                leaf_id: None,
                view_recipe: ViewRecipe::Identity,
            },
        )],
    );

    let typed = typed_inputs(&float).expect("typed inputs");
    assert_eq!((typed.dtypes, typed.exact_i64), (vec!["f32"], vec![None]));
}
