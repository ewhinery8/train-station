//! Public integer scans preserve logical geometry while selecting the result dtype.

use std::fmt::Debug;

use train_station::{Element, Tensor};

fn assert_scan<Output: Element + From<u8> + PartialEq + Debug>(
    output: Tensor,
    shape: &[usize],
    expected: &[u8],
) {
    assert_eq!(output.dtype().identity(), Output::descriptor().identity());
    assert_eq!(output.shape(), shape);

    let expected: Vec<_> = expected.iter().copied().map(Output::from).collect();
    assert_eq!(output.to_vec::<Output>().unwrap(), expected);
}

pub(super) fn check_integer_shapes<Input, Output>(zero: Input, one: Input)
where
    Input: Element,
    Output: Element + From<u8> + PartialEq + Debug,
{
    for (sample, expected) in [(zero, 0), (one, 1)] {
        let scalar = Tensor::from_iter([sample], &[]).unwrap();
        for dim in [0, -1] {
            assert_scan::<Output>(scalar.cumsum(dim).unwrap(), &[], &[expected]);
            assert_scan::<Output>(scalar.cumprod(dim).unwrap(), &[], &[expected]);
        }
    }
    for shape in [&[0][..], &[2, 0, 3][..], &[0, 3][..]] {
        let empty = Tensor::from_iter(std::iter::empty::<Input>(), shape).unwrap();
        for axis in 0..shape.len() {
            for dim in [axis as isize, axis as isize - shape.len() as isize] {
                assert_scan::<Output>(empty.cumsum(dim).unwrap(), shape, &[]);
                assert_scan::<Output>(empty.cumprod(dim).unwrap(), shape, &[]);
            }
        }
    }

    // Dropping the first column leaves an offset and a gap between the stored rows.
    let stored = Tensor::from_iter([zero, one, one, zero, zero, one, one, one], &[2, 4]).unwrap();
    let offset = stored.narrow(1, 1, 3).unwrap();
    let packed = Tensor::from_iter([one, one, zero, one, one, one], &[2, 3]).unwrap();

    for input in [packed, offset] {
        for dim in [1, -1] {
            assert_scan::<Output>(input.cumsum(dim).unwrap(), &[2, 3], &[1, 2, 2, 1, 2, 3]);
            assert_scan::<Output>(input.cumprod(dim).unwrap(), &[2, 3], &[1, 1, 0, 1, 1, 1]);
        }
        for dim in [0, -2] {
            assert_scan::<Output>(input.cumsum(dim).unwrap(), &[2, 3], &[1, 1, 0, 2, 2, 1]);
            assert_scan::<Output>(input.cumprod(dim).unwrap(), &[2, 3], &[1, 1, 0, 1, 1, 0]);
        }

        let transposed = input.transpose(0, 1).unwrap();
        for dim in [1, -1] {
            assert_scan::<Output>(
                transposed.cumsum(dim).unwrap(),
                &[3, 2],
                &[1, 2, 1, 2, 0, 1],
            );
            assert_scan::<Output>(
                transposed.cumprod(dim).unwrap(),
                &[3, 2],
                &[1, 1, 1, 1, 0, 0],
            );
        }
        for dim in [0, -2] {
            assert_scan::<Output>(
                transposed.cumsum(dim).unwrap(),
                &[3, 2],
                &[1, 1, 2, 2, 2, 3],
            );
            assert_scan::<Output>(
                transposed.cumprod(dim).unwrap(),
                &[3, 2],
                &[1, 1, 1, 1, 0, 1],
            );
        }
    }
}
