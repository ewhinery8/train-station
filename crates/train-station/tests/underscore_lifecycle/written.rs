//! The f and g underscore methods that write a region or the whole target from a source:
//! `copy_`, `fill_`, `set_index_`, `masked_fill_`, `masked_scatter_`, `scatter_` and
//! `scatter_add_`. Expected values and derivatives are written out by hand.
use train_station::{BOOL_DTYPE, IndexSpec, Scatter};

use crate::common::*;

const TARGET: [f32; 3] = [1.0, 2.0, 3.0];

fn mask() -> Tensor {
    plain(&[1.0, 0.0, 1.0]).cast(&BOOL_DTYPE).unwrap()
}

fn index() -> Tensor {
    Tensor::from_slice(&[2i64, 0]).unwrap()
}

type Failing = fn(&mut Tensor) -> Result<(), TensorError>;

struct Case {
    name: &'static str,
    source: &'static [f32],
    apply: fn(&mut Tensor, &Tensor) -> Result<(), TensorError>,
    /// A call whose arguments cannot fit the `[3]` target, with its refusal.
    failing: Option<Failing>,
    failure: ErrorKind,
    want: [f32; 3],
    /// Gradient of `target.sum()` into the pre-update tracked value (`None`: no history).
    through: Option<[f32; 3]>,
    /// Gradient of the same sum into a tracked source.
    into_source: Option<&'static [f32]>,
}

fn big() -> Tensor {
    Tensor::from_iter((0..6).map(|at| at as f32), &[2, 3]).unwrap()
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "fill_",
            source: &[0.0],
            apply: |target, _| target.fill_(7.0),
            // A scalar fill cannot fail on a native F32 target.
            failing: None,
            failure: ErrorKind::Shape,
            want: [7.0; 3],
            through: Some([0.0; 3]),
            into_source: None,
        },
        Case {
            name: "copy_",
            source: &[4.0, 5.0, 6.0],
            apply: |target, source| target.copy_(source),
            failing: Some(|target| target.copy_(&big())),
            failure: ErrorKind::Shape,
            want: [4.0, 5.0, 6.0],
            through: None,
            into_source: Some(&[1.0, 1.0, 1.0]),
        },
        Case {
            name: "set_index_",
            source: &[5.0, 6.0],
            apply: |target, value| {
                let specs = [IndexSpec::Slice {
                    start: Some(0),
                    end: Some(2),
                    step: 1,
                }];
                target.set_index_(&specs, value)
            },
            failing: Some(|target| target.set_index_(&[IndexSpec::Index(5)], &plain(&[1.0]))),
            failure: ErrorKind::Index,
            want: [5.0, 6.0, 3.0],
            through: Some([0.0, 0.0, 1.0]),
            into_source: Some(&[1.0, 1.0]),
        },
        Case {
            name: "masked_fill_",
            source: &[0.0],
            apply: |target, _| target.masked_fill_(&mask(), 9.0),
            failing: Some(|target| {
                let wide = Tensor::from_iter([1.0f32; 6], &[2, 3])
                    .unwrap()
                    .cast(&BOOL_DTYPE)
                    .unwrap();
                target.masked_fill_(&wide, 9.0)
            }),
            failure: ErrorKind::Shape,
            want: [9.0, 2.0, 9.0],
            through: Some([0.0, 1.0, 0.0]),
            into_source: None,
        },
        Case {
            name: "masked_scatter_",
            source: &[10.0, 20.0, 30.0],
            apply: |target, source| target.masked_scatter_(&mask(), source),
            failing: Some(|target| target.masked_scatter_(&mask(), &plain(&[10.0]))),
            failure: ErrorKind::Shape,
            want: [10.0, 2.0, 20.0],
            through: Some([0.0, 1.0, 0.0]),
            into_source: Some(&[1.0, 1.0, 0.0]),
        },
        Case {
            name: "scatter_",
            source: &[8.0, 9.0],
            apply: |target, source| {
                let rows = index();
                target.scatter_(Scatter {
                    dim: 0,
                    index: &rows,
                    source,
                })
            },
            failing: Some(|target| {
                let rows = Tensor::from_slice(&[9i64, 0]).unwrap();
                target.scatter_(Scatter {
                    dim: 0,
                    index: &rows,
                    source: &plain(&[8.0, 9.0]),
                })
            }),
            failure: ErrorKind::Index,
            want: [9.0, 2.0, 8.0],
            through: Some([0.0, 1.0, 0.0]),
            into_source: Some(&[1.0, 1.0]),
        },
        Case {
            name: "scatter_add_",
            source: &[8.0, 9.0],
            apply: |target, source| {
                let rows = index();
                target.scatter_add_(Scatter {
                    dim: 0,
                    index: &rows,
                    source,
                })
            },
            failing: Some(|target| {
                let rows = Tensor::from_slice(&[9i64, 0]).unwrap();
                target.scatter_add_(Scatter {
                    dim: 0,
                    index: &rows,
                    source: &plain(&[8.0, 9.0]),
                })
            }),
            failure: ErrorKind::Index,
            want: [10.0, 2.0, 11.0],
            through: Some([1.0, 1.0, 1.0]),
            into_source: Some(&[1.0, 1.0]),
        },
    ]
}

fn floats(tensor: &Tensor) -> Vec<f32> {
    tensor.to_vec::<f32>().unwrap()
}

fn raw_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn run_failure(case: &Case, target: &mut Tensor) -> Result<(), TensorError> {
    (case.failing.expect("a failing call"))(target)
}

/// Value and snapshot of an untracked target.
#[test]
fn every_written_update_matches_its_definition_and_leaves_aliases_alone() {
    for case in cases() {
        let mut target = plain(&TARGET);
        let alias = target.clone();

        (case.apply)(&mut target, &plain(case.source)).unwrap();

        assert_eq!(floats(&target), case.want, "{} value", case.name);
        assert_eq!(floats(&alias), TARGET, "{} alias", case.name);
        assert_eq!(target.shape(), [3], "{}", case.name);
    }
}

/// Version: refusal while recording, then a no_grad update that keeps the written leaf's
/// gradient and stales older clones.
#[test]
fn every_written_update_refuses_a_leaf_then_bumps_its_generation_under_no_grad() {
    for case in cases() {
        let source = plain(case.source);

        let mut refused = leaf(&TARGET);
        assert_eq!(
            kind((case.apply)(&mut refused, &source)),
            ErrorKind::Gradient,
            "{}",
            case.name
        );
        assert_eq!(floats(&refused), TARGET, "{}", case.name);

        let mut weight = leaf(&TARGET);
        let stale = weight.clone();
        let snapshot = weight.detach();
        weight.sum().unwrap().backward().unwrap();

        {
            let _guard = no_grad();
            (case.apply)(&mut weight, &source).unwrap();
        }

        assert_eq!(floats(&weight), case.want, "{} leaf value", case.name);
        assert_eq!(
            weight.grad().map(|gradient| floats(&gradient)),
            Some(vec![1.0; 3]),
            "{} keeps the gradient",
            case.name
        );
        assert!(stale.grad().is_none(), "{} old clone is stale", case.name);
        assert_eq!(
            kind(stale.zero_grad()),
            ErrorKind::Gradient,
            "{}",
            case.name
        );
        assert_eq!(floats(&snapshot), TARGET, "{}", case.name);
    }
}

/// Demand: which of the old value and the source the written result depends on.
#[test]
fn every_written_update_of_a_nonleaf_routes_the_gradient_to_what_it_kept() {
    for case in cases() {
        let weight = leaf(&TARGET);
        let source = leaf(case.source);
        let mut middle = weight.mul(&plain(&[1.0; 3])).unwrap();
        let alias = middle.clone();

        (case.apply)(&mut middle, &source).unwrap();

        assert_eq!(floats(&middle), case.want, "{} value", case.name);
        assert_eq!(floats(&alias), TARGET, "{} alias", case.name);

        match case.through {
            Some(through) => {
                middle.sum().unwrap().backward().unwrap();
                assert_eq!(
                    weight.grad().map(|gradient| floats(&gradient)),
                    Some(through.to_vec()),
                    "{} old value",
                    case.name
                );
            }
            None => {
                middle.sum().unwrap().backward().unwrap();
                assert!(weight.grad().is_none(), "{} dropped history", case.name);
            }
        }

        assert_eq!(
            source.grad().map(|gradient| floats(&gradient)),
            case.into_source.map(<[f32]>::to_vec),
            "{} source",
            case.name
        );
    }
}

/// Failure state: an argument that cannot fit keeps the handle, its history and its
/// leaf generation.
#[test]
fn every_failing_written_update_keeps_the_handle_history_and_generation() {
    for case in cases().iter().filter(|case| case.failing.is_some()) {
        let mut target = plain(&TARGET);
        assert_eq!(
            kind(run_failure(case, &mut target)),
            case.failure,
            "{}",
            case.name
        );
        assert_eq!(
            raw_bits(&floats(&target)),
            raw_bits(&TARGET),
            "{}",
            case.name
        );

        let mut weight = leaf(&TARGET);
        let clone = weight.clone();
        weight.sum().unwrap().backward().unwrap();

        {
            let _guard = no_grad();
            assert_eq!(
                kind(run_failure(case, &mut weight)),
                case.failure,
                "{}",
                case.name
            );
        }

        assert_eq!(floats(&weight), TARGET, "{}", case.name);
        assert!(clone.grad().is_some(), "{} generation kept", case.name);
        clone.zero_grad().unwrap();

        let source = leaf(&TARGET);
        let mut middle = source.mul(&plain(&[1.0; 3])).unwrap();
        assert_eq!(
            kind(run_failure(case, &mut middle)),
            case.failure,
            "{}",
            case.name
        );

        middle.sum().unwrap().backward().unwrap();
        assert_eq!(
            source.grad().map(|gradient| floats(&gradient)),
            Some(vec![1.0; 3]),
            "{} history",
            case.name
        );
    }
}

#[test]
fn the_written_rows_are_all_present() {
    // Two f forms and five g forms.
    assert_eq!(cases().len(), 7);
}
