use std::cell::Cell;
use std::rc::Rc;

use crate::consist::Consist;
use crate::tests::Arm;

#[test]
fn collecting_up_to_four_inputs_does_not_allocate() {
    for length in 0..=4 {
        let probe = Arm::new();
        let values: Consist<_> = std::hint::black_box(0..length).collect();
        let allocations = probe.hits();
        drop(probe);

        assert_eq!(allocations, 0, "arity {length}");
        assert_eq!(values.as_ref(), (0..length).collect::<Vec<_>>());
    }

    assert!(matches!(
        (0..5).collect::<Consist<_>>(),
        Consist::DoubleOver(_)
    ));
}

#[test]
fn inline_and_spilled_lists_preserve_mutation_iteration_and_sharing() {
    for length in 0..=6 {
        let mut values = Consist::from_vec((0..length).collect::<Vec<_>>());
        assert_eq!(values.len(), length);
        assert_eq!(values.is_empty(), length == 0);

        for value in values.as_mut() {
            *value += 10;
        }

        let expected: Vec<_> = (10..10 + length).collect();
        assert_eq!(values.clone().into_rc_slice().as_ref(), expected);

        let mut values = values.into_iter();
        for (index, expected) in expected.into_iter().enumerate() {
            assert_eq!(values.len(), length - index);
            assert_eq!(values.size_hint(), (length - index, Some(length - index)));
            assert_eq!(values.next(), Some(expected));
        }

        assert_eq!(values.size_hint(), (0, Some(0)));
        assert_eq!(values.next(), None);
        assert_eq!(values.next(), None);
    }
}

#[test]
fn partially_consumed_inline_lists_drop_each_owner_once() {
    struct Owner(Rc<Cell<usize>>);

    impl Drop for Owner {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    for length in 0..=6 {
        let drops = Rc::new(Cell::new(0));
        let values: Consist<_> = (0..length).map(|_| Owner(Rc::clone(&drops))).collect();
        let mut values = values.into_iter();

        drop(values.next());
        drop(values);

        assert_eq!(drops.get(), length);
    }
}
