//! In-place forms, prefixes, views and empty shapes over the grid.

use super::{
    Bf16, ErrorKind, F16, Retained, Rows, Tables, Tensor, Word, backward, gradient, no_grad,
    table_bf16, table_f16, table_f64, tensor, words_of,
};

/// The in-place form publishes the functional bits and the functional gradient, and a tracked
/// leaf is refused unless gradients are off.
fn in_place_equals_functional<T: Word>(tables: &Tables) {
    let width = tables.values.len();

    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        let input = tensor::<T>(tables.values, &[width]);
        let functional = words_of::<T>(&(rows.apply)(&input).unwrap());
        let mut target = tensor::<T>(tables.values, &[width]);
        (rows.apply_in_place)(&mut target).unwrap();

        assert_eq!(words_of::<T>(&target), functional, "{label}");

        let source = tensor::<T>(tables.values, &[width])
            .requires_grad(true)
            .unwrap();
        let one = Tensor::scalar(T::from_word(T::ONE)).unwrap();
        let mut live = source.mul(&one).unwrap();
        (rows.apply_in_place)(&mut live).unwrap();
        backward::<T>(&live, tables.seeds[0]);
        let leaf_functional = tensor::<T>(tables.values, &[width])
            .requires_grad(true)
            .unwrap();
        backward::<T>(&(rows.apply)(&leaf_functional).unwrap(), tables.seeds[0]);

        assert_eq!(
            gradient::<T>(&source),
            gradient::<T>(&leaf_functional),
            "{label} in-place gradient"
        );

        let mut leaf = tensor::<T>(&tables.values[..4], &[4])
            .requires_grad(true)
            .unwrap();

        assert_eq!(
            (rows.apply_in_place)(&mut leaf).expect_err("leaf").kind(),
            ErrorKind::Gradient,
            "{label}"
        );
        assert_eq!(words_of::<T>(&leaf), tables.values[..4], "{label}");

        {
            let _guard = no_grad();
            (rows.apply_in_place)(&mut leaf).unwrap();
        }

        assert_eq!(words_of::<T>(&leaf), functional[..4], "{label}");
    }
}

#[test]
fn in_place_forms_equal_the_functional_forms() {
    in_place_equals_functional::<f64>(&tables!(table_f64, true));
    in_place_equals_functional::<F16>(&tables!(table_f16, false));
    in_place_equals_functional::<Bf16>(&tables!(table_bf16, false));
}

/// Every prefix of the grid (each vector width and tail) and a transposed view give the grid's
/// bits, and the empty shapes keep their shape.
fn layouts_follow_the_grid<T: Word>(tables: &Tables) {
    let width = tables.values.len();

    for rows in &tables.rows {
        let label = format!("{} {}", T::NAME, rows.name);
        let full = words_of::<T>(&(rows.apply)(&tensor::<T>(tables.values, &[width])).unwrap());

        for length in 1..=width {
            let input = tensor::<T>(&tables.values[..length], &[length]);
            let actual = words_of::<T>(&(rows.apply)(&input).unwrap());
            assert_eq!(actual, full[..length], "{label} prefix {length}");
        }

        let columns = width / 2;
        let rank_two = tensor::<T>(&tables.values[..2 * columns], &[2, columns]);
        let view = rank_two.transpose(0, 1).unwrap();
        let value = (rows.apply)(&view).unwrap();
        let wanted: Vec<u64> = (0..columns)
            .flat_map(|column| [full[column], full[columns + column]])
            .collect();
        assert_eq!(words_of::<T>(&value), wanted, "{label} transposed");

        let empty = tensor::<T>(&[], &[0, 3]).requires_grad(true).unwrap();
        let output = (rows.apply)(&empty).unwrap();
        assert_eq!(output.shape(), [0, 3], "{label}");
        assert_eq!(output.numel(), 0, "{label}");
    }
}

#[test]
fn prefixes_views_and_empty_shapes_follow_the_grid() {
    layouts_follow_the_grid::<f64>(&tables!(table_f64, true));
    layouts_follow_the_grid::<F16>(&tables!(table_f16, false));
    layouts_follow_the_grid::<Bf16>(&tables!(table_bf16, false));
}
