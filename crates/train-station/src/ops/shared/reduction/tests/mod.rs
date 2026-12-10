use super::*;

#[test]
fn negative_axes_and_duplicates() {
    let options = ReduceOptions::new([-1isize, 0], false);

    let plan = Reduction::prepare(&[2, 3, 4], &options).unwrap();
    assert_eq!(plan.reduced(), &[0, 2]);
    assert_eq!(plan.output_shape(), &[3]);
    assert_eq!(plan.reduced_extent(), 8);

    let duplicate = ReduceOptions::new([0isize, -3], false);
    assert_eq!(
        Reduction::prepare(&[2, 3, 4], &duplicate)
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );

    let outside = ReduceOptions::new([3isize], false);
    assert_eq!(
        Reduction::prepare(&[2, 3, 4], &outside).unwrap_err().kind(),
        ErrorKind::Index
    );
}

#[test]
fn empty_domain_is_not_a_zero_output() {
    let dim0 = ReduceOptions::new([0isize], false);
    let rows = Reduction::prepare(&[0, 3], &dim0).unwrap();
    assert!(rows.empty_domain());
    assert_eq!(rows.output_shape(), &[3]);

    let cols = Reduction::prepare(&[2, 0], &dim0).unwrap();
    assert!(!cols.empty_domain());
    assert_eq!(cols.output_count(), 0);
    let full = Reduction::prepare(&[0, 3], &ReduceOptions::all()).unwrap();
    assert!(full.empty_domain());
    assert_eq!(full.output_shape(), &[] as &[usize]);

    let huge = 1usize << 33;
    for keepdim in [false, true] {
        let options = ReduceOptions::new([1isize, 2], keepdim);
        let plan = Reduction::prepare(&[0, huge, huge], &options).unwrap();
        assert_eq!(plan.output_count(), 0);
        assert!(!plan.empty_domain());
        assert!(plan.reduced_extent() > 0);
        assert_eq!(
            plan.output_shape(),
            if keepdim { &[0, 1, 1][..] } else { &[0][..] }
        );

        let late_zero = Reduction::prepare(&[huge, huge, 0], &ReduceOptions::all()).unwrap();
        assert!(late_zero.empty_domain());
        let late_output_zero =
            Reduction::prepare(&[1, huge, huge, 0], &ReduceOptions::new([0isize], keepdim))
                .unwrap();
        assert_eq!(late_output_zero.output_count(), 0);
        assert_eq!(late_output_zero.reduced_extent(), 1);
    }

    assert_eq!(
        Reduction::prepare(&[huge, huge], &ReduceOptions::all())
            .unwrap_err()
            .kind(),
        ErrorKind::Shape
    );
    assert_eq!(
        Reduction::prepare(&[0, huge, huge], &ReduceOptions::new([3isize], false))
            .unwrap_err()
            .kind(),
        ErrorKind::Index
    );
}

#[test]
fn multi_axis_offset_follows_reduced_row_major() {
    let tensor = Tensor::zeros(&[2, 3, 4]).unwrap();
    let plan = Reduction::prepare(&[2, 3, 4], &ReduceOptions::new([0isize, 2], false)).unwrap();
    let layout = tensor.layout();
    let row = 1usize;
    let step = 1 + 4;

    let offset = plan.element_offset(layout, (row, step));

    let coords = [1usize, 1, 1];
    let expected = ((coords[0] * 3 + coords[1]) * 4 + coords[2]) * 4;
    assert_eq!(offset, expected);
}

#[test]
fn empty_output_reductions_skip_unaddressable_domains() {
    let shape = [0, 1usize << 33, 1usize << 33];
    let input = Tensor::zeros(&shape).unwrap().requires_grad(true).unwrap();

    let options = ReduceOptions::new([1isize, 2], false);
    let moments = crate::VarOptions::new([1isize, 2], false, 1);
    for output in [
        input.sum_dims(&options).unwrap(),
        input.product_dims(&options).unwrap(),
        input.mean_dims(&options).unwrap(),
        input.var_dims(&moments).unwrap(),
        input.std_dims(&moments).unwrap(),
        input.logsumexp_dims(&options).unwrap(),
    ] {
        assert_eq!(output.shape(), &[0]);
        assert!(output.to_vec::<f32>().unwrap().is_empty());
        output
            .backward_with(crate::BackwardOptions {
                seed: Some(Tensor::zeros(&[0]).unwrap()),
                ..Default::default()
            })
            .unwrap();
        let gradient = input.grad().unwrap();
        assert_eq!(gradient.shape(), &shape);
        assert!(gradient.to_vec::<f32>().unwrap().is_empty());
        input.zero_grad().unwrap();
    }
}
