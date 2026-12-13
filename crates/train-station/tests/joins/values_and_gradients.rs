use crate::common::*;

#[test]
fn concatenate_matches_the_position_map_for_every_case() {
    for (shapes, dim) in concatenate_cases() {
        let positions = concatenate_positions(&shapes, dim);
        check_join(&shapes, positions.clone(), |inputs| {
            Tensor::concatenate(inputs, dim as isize).unwrap()
        });
        // A negative dim names the same axis.
        let negative = dim as isize - shapes[0].len() as isize;
        check_join(&shapes, positions, |inputs| {
            Tensor::concatenate(inputs, negative).unwrap()
        });
    }

    // DIV: strict joins do not skip a legacy rank-1 empty piece next to a matrix.
    let empty = Tensor::zeros(&[0]).unwrap();
    for shape in [&[2, 3][..], &[0, 3][..]] {
        let matrix = Tensor::zeros(shape).unwrap();
        for inputs in [[&empty, &matrix], [&matrix, &empty]] {
            for dim in [0, -1] {
                assert_eq!(kind(Tensor::concatenate(&inputs, dim)), ErrorKind::Shape);
            }
        }
    }
}

#[test]
fn stack_matches_the_position_map_for_every_dim_and_rank() {
    let shapes: [&[usize]; 9] = [
        &[],
        &[3],
        &[2, 3],
        &[2, 3, 5],
        &[0, 3],
        &[2, 0, 3],
        &[2, 0],
        &[0],
        &[2, 1, 1, 1, 1, 1, 1, 1, 1, 2],
    ];

    for inner_runs in [false, true] {
        stack_runtime(inner_runs).enter(|| {
            for shape in shapes {
                for count in [1usize, 2, 3] {
                    for dim in 0..=shape.len() {
                        let inputs = vec![shape.to_vec(); count];
                        let positions = stack_positions(shape, count, dim);
                        check_join(&inputs, positions.clone(), |refs| {
                            Tensor::stack(refs, dim as isize).unwrap()
                        });
                        let negative = dim as isize - shape.len() as isize - 1;
                        check_join(&inputs, positions, |refs| {
                            Tensor::stack(refs, negative).unwrap()
                        });
                    }
                }
            }
        });
    }
}

#[test]
fn a_repeated_input_receives_the_sum_of_its_slots() {
    let leaf = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let joined = Tensor::concatenate(&[&leaf, &leaf, &leaf], 0).unwrap();
    let weights = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

    joined
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(leaf.grad().unwrap().to_vec::<f32>().unwrap(), [9.0, 12.0]);

    let other = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let stacked = Tensor::stack(&[&other, &other], 1).unwrap();
    let weights = Tensor::from_iter([1.0f32, 2.0, 3.0, 4.0], &[2, 2]).unwrap();

    stacked
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(other.grad().unwrap().to_vec::<f32>().unwrap(), [3.0, 7.0]);
}

#[test]
fn untracked_inputs_get_no_gradient_and_an_untracked_join_records_nothing() {
    let tracked = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let plain = Tensor::from_slice(&[3.0f32, 4.0, 5.0]).unwrap();
    let joined = Tensor::concatenate(&[&plain, &tracked], 0).unwrap();
    let weights = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0]).unwrap();

    joined
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert_eq!(tracked.grad().unwrap().to_vec::<f32>().unwrap(), [4.0, 5.0]);
    assert!(plain.grad().is_none());

    let none = Tensor::concatenate(&[&plain, &plain], 0).unwrap();
    assert!(kind(none.sum().unwrap().backward()) == ErrorKind::Gradient);
    let none = Tensor::stack(&[&plain, &plain], 0).unwrap();
    assert!(kind(none.sum().unwrap().backward()) == ErrorKind::Gradient);
}

#[test]
fn view_inputs_join_in_logical_order_and_route_gradients_through_the_view() {
    let base = Tensor::from_iter((1..=6).map(|value| value as f32), &[2, 3])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let transposed = base.transpose(0, 1).unwrap();
    let window = base.narrow(1, 1, 2).unwrap();
    let broadcast = Tensor::from_slice(&[7.0f32, 8.0])
        .unwrap()
        .requires_grad(true)
        .unwrap()
        .expand(&[3, 2])
        .unwrap();

    // transposed is [3, 2] = [[1, 4], [2, 5], [3, 6]].
    let joined = Tensor::concatenate(&[&transposed, &broadcast], 0).unwrap();
    assert_eq!(joined.shape(), &[6, 2]);
    assert_eq!(
        joined.to_vec::<f32>().unwrap(),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0, 7.0, 8.0, 7.0, 8.0, 7.0, 8.0]
    );

    let stacked = Tensor::stack(&[&window, &window], 0).unwrap();
    assert_eq!(stacked.shape(), &[2, 2, 2]);
    assert_eq!(
        stacked.to_vec::<f32>().unwrap(),
        [2.0, 3.0, 5.0, 6.0, 2.0, 3.0, 5.0, 6.0]
    );

    let weights = Tensor::from_iter((1..=12).map(|value| value as f32), &[6, 2]).unwrap();
    joined
        .mul(&weights)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    // Base gradient is the transposed weights of the first three rows.
    assert_eq!(
        base.grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]
    );
}
