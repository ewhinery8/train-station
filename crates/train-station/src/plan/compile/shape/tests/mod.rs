use super::{Evaluation, Expression, ShapeProgram};

#[test]
fn shape_program_uses_shared_layout_validity() {
    let program = ShapeProgram {
        expressions: Box::from([
            Expression::Leaf { input: 0, axis: 0 },
            Expression::Leaf { input: 1, axis: 0 },
            Expression::Broadcast(0, 1),
        ]),
        outputs: Box::from([2]),
        rank: 1,
    };
    let singleton = [1];
    let huge = [usize::MAX];

    assert_eq!(
        program.evaluate(|input| if input == 0 { &huge } else { &singleton }),
        Evaluation::Incompatible,
    );

    let empty = [0];
    let Evaluation::Shape(shape) =
        program.evaluate(|input| if input == 0 { &empty } else { &singleton })
    else {
        panic!("an empty broadcast has valid storage geometry");
    };

    assert_eq!(shape.as_slice(), &[0]);
}
