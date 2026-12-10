//! Recurrent cells: mismatched shapes, empty batches, unit sizes, detached state and zero width.

use train_station::{ErrorKind, Tensor};
use train_station_examples::layers::recurrent::{
    CellShape, GruCell, LstmCell, LstmState, RnnCell, zero_state,
};
use train_station_examples::store::{Builder, Initializer, Parameters};

use crate::common::{assert_untouched, snapshot};
use crate::support::{assert_close, error_kind, leaf, values, wide};

/// The three cells over one shape, with their parameter names, as one stepping closure each.
struct Cells {
    rnn: RnnCell,
    gru: GruCell,
    lstm: LstmCell,
}

fn cells(shape: CellShape) -> (Cells, Parameters) {
    let mut builder = Builder::new(Initializer::random(70));
    let rnn = RnnCell::new(&mut builder, "rnn", shape).unwrap();
    let gru = GruCell::new(&mut builder, "gru", shape).unwrap();
    let lstm = LstmCell::new(&mut builder, "lstm", shape).unwrap();
    (Cells { rnn, gru, lstm }, builder.finish())
}

#[test]
fn recurrent_cells_refuse_mismatched_shapes_without_state_change_and_then_run() {
    let shape = CellShape {
        input: 3,
        hidden: 4,
    };
    let (cells, store) = cells(shape);
    let before = snapshot(&store);
    let state = zero_state(2, 4).unwrap();
    let full = LstmState::zeros(2, 4).unwrap();
    let (good_input, other_batch) = (leaf(&[2, 3], 71), leaf(&[3, 3], 72));
    let wrong_width = leaf(&[2, 5], 73);
    let row = leaf(&[3], 74);
    let wrong_state = zero_state(2, 5).unwrap();
    let wrong_lstm = LstmState::zeros(2, 5).unwrap();
    let mixed = LstmState {
        hidden: zero_state(2, 4).unwrap(),
        cell: zero_state(3, 4).unwrap(),
    };

    for (label, input, hidden) in [
        ("input width", &wrong_width, &state),
        ("batch mismatch", &other_batch, &state),
        ("hidden width", &good_input, &wrong_state),
        ("unbatched input", &row, &state),
    ] {
        for (kind, call) in [
            ("rnn", cells.rnn.forward(&store, (input, hidden))),
            ("gru", cells.gru.forward(&store, (input, hidden))),
        ] {
            assert_eq!(error_kind(call), ErrorKind::Shape, "{kind}: {label}");
        }
        let lstm_state = LstmState {
            hidden: hidden.clone(),
            cell: state.clone(),
        };
        let call = cells.lstm.forward(&store, (input, &lstm_state));
        assert_eq!(
            error_kind(call.map(|next| next.hidden)),
            ErrorKind::Shape,
            "lstm: {label}"
        );
    }

    for (label, bad) in [("cell width", &wrong_lstm), ("cell batch", &mixed)] {
        let call = cells.lstm.forward(&store, (&good_input, bad));
        let outcome = call.and_then(|next| next.cell.eval().and(next.hidden.eval().map(|_| ())));
        assert_eq!(outcome.unwrap_err().kind(), ErrorKind::Shape, "{label}");
    }

    assert_untouched(&store, &before);

    // The same store then steps all three and the gradient reaches every parameter.
    let plain = cells.rnn.forward(&store, (&good_input, &state)).unwrap();
    let gated = cells.gru.forward(&store, (&good_input, &state)).unwrap();
    let long = cells.lstm.forward(&store, (&good_input, &full)).unwrap();

    plain
        .add(&gated)
        .unwrap()
        .add(&long.hidden)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    assert!(store.gradients().iter().all(Option::is_some));
}

#[test]
fn recurrent_cells_take_an_empty_batch_and_unit_sizes_and_detach_cuts_both_states() {
    let shape = CellShape {
        input: 1,
        hidden: 1,
    };
    let (cells, store) = cells(shape);
    let (empty_input, empty_state) = (leaf(&[0, 1], 75), zero_state(0, 1).unwrap());
    assert_eq!(
        cells
            .rnn
            .forward(&store, (&empty_input, &empty_state))
            .unwrap()
            .shape(),
        &[0, 1]
    );
    assert_eq!(
        cells
            .gru
            .forward(&store, (&empty_input, &empty_state))
            .unwrap()
            .shape(),
        &[0, 1]
    );

    let next = cells
        .lstm
        .forward(&store, (&empty_input, &LstmState::zeros(0, 1).unwrap()))
        .unwrap();
    assert_eq!(
        (next.hidden.shape(), next.cell.shape()),
        (&[0, 1][..], &[0, 1][..])
    );

    // Singleton input and hidden width: one step equals the scalar recurrence.
    let input = Tensor::from_slice(&[0.7f32])
        .unwrap()
        .reshape(&[1, 1])
        .unwrap();
    let rnn = cells
        .rnn
        .forward(&store, (&input, &zero_state(1, 1).unwrap()))
        .unwrap();
    let weight = wide(&store.value(cells.rnn.input_weight))[0];
    let want = (weight * f64::from(0.7f32)).tanh();
    assert_close(&values(&rnn), &[want], "scalar rnn step");

    // Detaching cuts both the hidden and the cell state of an LSTM.
    let (early, late) = (leaf(&[2, 1], 76), leaf(&[2, 1], 77));
    let first = cells
        .lstm
        .forward(&store, (&early, &LstmState::zeros(2, 1).unwrap()))
        .unwrap();
    let cut = first.detach();
    cells
        .lstm
        .forward(&store, (&late, &cut))
        .unwrap()
        .hidden
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    assert!(
        early.grad().is_none(),
        "no gradient crosses a detached state"
    );
    assert!(late.grad().is_some());
}

#[test]
fn recurrent_cells_refuse_a_zero_hidden_width_and_register_nothing() {
    let mut builder = Builder::new(Initializer::random(78));
    let hidden_less = CellShape {
        input: 3,
        hidden: 0,
    };

    assert!(RnnCell::new(&mut builder, "rnn", hidden_less).is_err());
    assert!(GruCell::new(&mut builder, "gru", hidden_less).is_err());
    assert!(LstmCell::new(&mut builder, "lstm", hidden_less).is_err());
    assert!(builder.finish().parameters().is_empty());
}
