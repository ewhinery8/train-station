//! Operational acceptance of the application-owned random streams: replay across worker limits
//! and gradient modes, one counter stream shared by consecutive draws, dropout keys that train,
//! evaluation and `no_grad` neither consume nor reorder, and failed draws that reserve nothing.
//!
//! Scope: these checks pin the stream of this build on the Linux CPU provider. They promise no
//! stream equality with another library, version, target or provider.
mod support;

use train_station::runtime::CpuExecutionOptions;
use train_station::{
    BuiltinCpuProvider, ErrorKind, GeneratorState, IntegerRange, Runtime, Tensor, TensorError,
    no_grad,
};
use train_station_examples::data::Stream;
use train_station_examples::layers::Mode;
use train_station_examples::layers::dropout::Dropout;

use support::bits;

fn ones(count: usize) -> Tensor {
    Tensor::from_slice(&vec![1.0f32; count]).unwrap()
}

fn integer_bits(tensor: &Tensor) -> Vec<u32> {
    tensor
        .to_vec::<i64>()
        .unwrap()
        .iter()
        .map(|&value| value as u32)
        .collect()
}

/// One draw of every kind, large enough that worker teams are eligible.
fn every_draw(stream: &mut Stream) -> Vec<Vec<u32>> {
    let range = IntegerRange::new(-5, 90);

    vec![
        bits(&stream.normal(&[64, 33], 1.5).unwrap()),
        bits(&stream.uniform(&[48, 40]).unwrap()),
        integer_bits(&stream.integers(&[37, 41], range).unwrap()),
        integer_bits(&stream.permutation(257).unwrap()),
    ]
}

#[test]
fn stream_draws_replay_across_worker_limits_and_gradient_modes() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    runtime.enter(|| {
        let mut baseline_stream = Stream::new(23);
        let baseline = every_draw(&mut baseline_stream);

        for workers in [1, 2, 4] {
            runtime
                .reconfigure_cpu_execution(&CpuExecutionOptions::new().with_max_workers(workers))
                .unwrap();

            let mut tracked = Stream::new(23);
            assert_eq!(
                every_draw(&mut tracked),
                baseline,
                "grad enabled x{workers}"
            );
            assert_eq!(tracked.key(), baseline_stream.key(), "key x{workers}");

            let mut untracked = Stream::new(23);
            let draws = {
                let _guard = no_grad();
                every_draw(&mut untracked)
            };
            assert_eq!(draws, baseline, "no_grad x{workers}");
            assert_eq!(
                untracked.key(),
                baseline_stream.key(),
                "no_grad key x{workers}"
            );
        }
    });
}

#[test]
fn consecutive_draws_partition_one_counter_stream_and_seeds_separate_streams() {
    let mut split = Stream::new(11);
    let head = bits(&split.uniform(&[3]).unwrap());
    let tail = bits(&split.uniform(&[2, 2]).unwrap());
    let whole = bits(&Stream::new(11).uniform(&[7]).unwrap());
    assert_eq!([head.as_slice(), tail.as_slice()].concat(), whole);
    assert_eq!(split.key().counter(), 7);

    let range = IntegerRange::new(0, 1000);
    let mut split = Stream::new(11);
    let head = integer_bits(&split.integers(&[5], range).unwrap());
    let tail = integer_bits(&split.integers(&[4], range).unwrap());
    let whole = integer_bits(&Stream::new(11).integers(&[9], range).unwrap());
    assert_eq!([head.as_slice(), tail.as_slice()].concat(), whole);

    // The counter advances by the sample count whatever the draw kind, so a restored key
    // continues the stream even when the kind changes.
    let mut mixed = Stream::new(11);
    mixed.normal(&[4], 1.0).unwrap();
    assert_eq!(mixed.key().counter(), 4);
    let mut resumed = Stream::from_key(mixed.key());
    assert_eq!(
        bits(&mixed.uniform(&[6]).unwrap()),
        bits(&resumed.uniform(&[6]).unwrap())
    );
    assert_eq!(mixed.key().counter(), 10);

    // A shifted counter reads the tail of the same seed's stream; another seed does not.
    let from_start = bits(&Stream::new(11).uniform(&[10]).unwrap());
    let shifted = bits(&mixed_tail(11, 4, 6));
    assert_eq!(shifted, from_start[4..]);
    assert_ne!(bits(&Stream::new(12).uniform(&[10]).unwrap()), from_start);
}

fn mixed_tail(seed: u64, counter: u64, count: usize) -> Tensor {
    Stream::from_key(GeneratorState::new(seed).with_counter(counter))
        .uniform(&[count])
        .unwrap()
}

#[test]
fn dropout_keys_ignore_evaluation_and_no_grad_and_chain_across_calls() {
    let layer = Dropout { rate: 0.4 };
    let key = GeneratorState::new(5).with_counter(3);
    let input = ones(30);

    let (first, after_first) = layer.forward(&input, (Mode::Train, key)).unwrap();
    assert_eq!(after_first, key.advance(30).unwrap());

    // The mask depends on the key alone: no_grad reproduces it and its key.
    let (untracked, after_untracked) = {
        let _guard = no_grad();
        layer.forward(&input, (Mode::Train, key)).unwrap()
    };
    assert_eq!(
        (bits(&untracked), after_untracked),
        (bits(&first), after_first)
    );

    // Evaluation returns its input and reserves nothing, so it can sit between training calls.
    let (evaluated, after_evaluation) = layer
        .forward(&input, (Mode::Inference, after_first))
        .unwrap();
    assert_eq!(
        (bits(&evaluated), after_evaluation),
        (bits(&input), after_first)
    );
    let (second, after_second) = layer
        .forward(&input, (Mode::Train, after_evaluation))
        .unwrap();

    // Two chained calls read disjoint, adjacent counters: together they are one draw of 60.
    let (whole, after_whole) = layer.forward(&ones(60), (Mode::Train, key)).unwrap();
    assert_eq!(after_second, after_whole);
    assert_eq!(
        [bits(&first), bits(&second)].concat(),
        bits(&whole),
        "adjacent masks are one counter stream"
    );
    assert_ne!(
        bits(&first),
        bits(&second),
        "the second call is a fresh mask"
    );
}

#[test]
fn failed_dropout_calls_return_no_key_and_exhaustion_is_refused_before_a_mask() {
    let key = GeneratorState::new(9).with_counter(0);
    let kind = |result: Result<(Tensor, GeneratorState), TensorError>| {
        result.map(|_| ()).unwrap_err().kind()
    };

    // Refusals are errors, so the caller still owns the unchanged key it passed.
    let integers = Tensor::from_slice(&[1i64, 2, 3]).unwrap();
    assert_eq!(
        kind(Dropout { rate: 0.5 }.forward(&integers, (Mode::Train, key))),
        ErrorKind::Dtype
    );
    for rate in [-0.1f32, 1.5, f32::NAN] {
        for mode in [Mode::Train, Mode::Inference] {
            let refused = Dropout { rate }.forward(&ones(4), (mode, key));
            assert_eq!(kind(refused), ErrorKind::Shape, "{rate} {mode:?}");
        }
    }
    let (_, after) = Dropout { rate: 0.5 }
        .forward(&ones(4), (Mode::Train, key))
        .unwrap();
    assert_eq!(
        after,
        key.advance(4).unwrap(),
        "a refused call reserved nothing"
    );

    // A counter that cannot cover the call is refused for every active rate; inactive calls
    // reserve nothing and still succeed at the last counter.
    let nearly_exhausted = GeneratorState::new(9).with_counter(u64::MAX - 2);
    for rate in [0.5f32, 1.0] {
        let exhausted = Dropout { rate }.forward(&ones(4), (Mode::Train, nearly_exhausted));
        assert_eq!(kind(exhausted), ErrorKind::Shape, "rate {rate}");
    }
    for (rate, mode) in [(0.0f32, Mode::Train), (0.5, Mode::Inference)] {
        let (_, unchanged) = Dropout { rate }
            .forward(&ones(4), (mode, nearly_exhausted))
            .unwrap();
        assert_eq!(unchanged, nearly_exhausted, "rate {rate} {mode:?}");
    }
    let (_, last) = Dropout { rate: 0.5 }
        .forward(&ones(2), (Mode::Train, nearly_exhausted))
        .unwrap();
    assert_eq!(last.counter(), u64::MAX);
}
