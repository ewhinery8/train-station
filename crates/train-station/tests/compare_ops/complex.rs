//! Complex `eq` and `ne`: the probe's 1296-cell grid, forced kernels, and the
//! component rule over packed, transposed, broadcast and rank-nine operands.
use train_station::kernel::DispatchMode;
use train_station::{Bool, C64, C128, Tensor};

use super::{op_named, render, rows, runtimes};

/// The probe's complex grid: six values per component, real and imaginary parts independent.
fn complex_grid() -> [Vec<f64>; 4] {
    let values = [f64::NEG_INFINITY, -0.0, 0.0, 1.0, f64::INFINITY, f64::NAN];
    let mut columns: [Vec<f64>; 4] = Default::default();
    for a in values {
        for b in values {
            for c in values {
                for d in values {
                    for (column, value) in columns.iter_mut().zip([a, b, c, d]) {
                        column.push(value);
                    }
                }
            }
        }
    }
    columns
}

/// A complex tensor of `dtype` from component arrays (the cast truncates F64 components).
fn complex_tensor(real: &[f64], imaginary: &[f64], dtype: &str) -> Tensor {
    let shape = [real.len()];
    if dtype == "c64" {
        let values = real
            .iter()
            .zip(imaginary)
            .map(|(&re, &im)| C64::new(re as f32, im as f32));
        Tensor::from_iter(values, &shape).unwrap()
    } else {
        let values = real
            .iter()
            .zip(imaginary)
            .map(|(&re, &im)| C128::new(re, im));
        Tensor::from_iter(values, &shape).unwrap()
    }
}

/// Runs `check` once per runtime of `dispatch` (one and four workers).
fn on_runtimes(dispatch: &DispatchMode, mut check: impl FnMut()) {
    for runtime in runtimes(dispatch) {
        runtime.enter(&mut check);
    }
}

#[test]
fn complex_grid_matches_libtorch_at_one_and_four_workers_and_the_forced_kernels() {
    let grid = rows("cgrid", 2);
    let [left_real, left_imaginary, right_real, right_imaginary] = complex_grid();
    let mut checked = 0;
    let mut compare = |names: &[&str]| {
        for &name in names {
            for dtype in ["c64", "c128"] {
                let left = complex_tensor(&left_real, &left_imaginary, dtype);
                let right = complex_tensor(&right_real, &right_imaginary, dtype);
                let got = render(op_named(name)(&left, &right), false);
                assert_eq!(got, grid[&format!("{name} {dtype}")], "{name} {dtype}");
                checked += 1;
            }
        }
    };

    on_runtimes(&DispatchMode::automatic(), || {
        compare(&["eq", "ne", "lt", "le", "gt", "ge"]);
    });
    on_runtimes(&DispatchMode::force("eq_complex_cpu", "1.0.0"), || {
        compare(&["eq"]);
    });
    on_runtimes(&DispatchMode::force("ne_complex_cpu", "1.0.0"), || {
        compare(&["ne"]);
    });

    assert_eq!(checked, 2 * 6 * 2 + 2 * 2 + 2 * 2);
}

/// Complex equality over a packed pair, a transposed view against a broadcast row and rank nine
/// equals the component rule, at one and four workers.
#[test]
fn complex_layouts_agree_with_the_component_rule() {
    let (rows_count, columns_count) = (130usize, 257usize);
    let count = rows_count * columns_count;
    let component = |index: usize, salt: usize| ((index * 7 + salt) % 5) as f32 - 2.0;
    let make = |salt: usize, length: usize| -> Vec<C64> {
        (0..length)
            .map(|index| C64::new(component(index, 0), component(index, salt)))
            .collect()
    };
    let left_values = make(1, count);
    let right_values = make(2, count);
    let row_values = make(2, rows_count);
    let left =
        Tensor::from_iter(left_values.iter().copied(), &[rows_count, columns_count]).unwrap();
    let right =
        Tensor::from_iter(right_values.iter().copied(), &[rows_count, columns_count]).unwrap();
    let row = Tensor::from_iter(row_values.iter().copied(), &[rows_count]).unwrap();
    let transposed = left.transpose(0, 1).unwrap();
    let (left_twelve, right_twelve) = (make(1, 12), make(2, 12));
    let nine_left =
        Tensor::from_iter(left_twelve.iter().copied(), &[2, 1, 3, 1, 2, 1, 1, 1, 1]).unwrap();
    let nine_right =
        Tensor::from_iter(right_twelve.iter().copied(), &[1, 2, 1, 3, 1, 1, 2, 1, 1]).unwrap();

    // Output coordinates (a, b, c, d, e, g) of the rank-nine broadcast in row-major order.
    let coordinates = || {
        (0..2).flat_map(|a| {
            (0..2).flat_map(move |b| {
                (0..3).flat_map(move |c| {
                    (0..3).flat_map(move |d| {
                        (0..2).flat_map(move |e| (0..2).map(move |g| (a, b, c, d, e, g)))
                    })
                })
            })
        })
    };

    on_runtimes(&DispatchMode::automatic(), || {
        let equal = left.eq(&right).unwrap().to_vec::<Bool>().unwrap();
        let unequal = left.ne(&right).unwrap().to_vec::<Bool>().unwrap();

        for index in 0..count {
            let same = left_values[index] == right_values[index];
            assert_eq!(equal[index].to_bool(), same, "eq at {index}");
            assert_eq!(unequal[index].to_bool(), !same, "ne at {index}");
        }

        // Element (column, row) of the view is left (row, column); the row broadcasts over it.
        let strided = transposed.eq(&row).unwrap();
        assert_eq!(strided.shape(), &[columns_count, rows_count]);
        let strided = strided.to_vec::<Bool>().unwrap();
        for column in 0..columns_count {
            for row_index in 0..rows_count {
                let same = left_values[row_index * columns_count + column] == row_values[row_index];
                assert_eq!(strided[column * rows_count + row_index].to_bool(), same);
            }
        }

        let broadcast = nine_left.ne(&nine_right).unwrap();
        assert_eq!(broadcast.shape(), &[2, 2, 3, 3, 2, 1, 2, 1, 1]);
        let broadcast = broadcast.to_vec::<Bool>().unwrap();
        let mut output = 0;
        for (a, b, c, d, e, g) in coordinates() {
            let (left_index, right_index) = (a * 6 + c * 2 + e, b * 6 + d * 2 + g);
            let unequal = left_twelve[left_index] != right_twelve[right_index];
            assert_eq!(
                broadcast[output].to_bool(),
                unequal,
                "rank nine at {output}"
            );
            output += 1;
        }

        assert_eq!(output, 144);
    });
}
