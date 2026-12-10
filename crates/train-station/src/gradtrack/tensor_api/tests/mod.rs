use crate::error::ErrorKind;
use crate::gradtrack::dark_territory;
use crate::tensor::Tensor;
use crate::{enable_grad, is_grad_enabled, no_grad, set_grad_enabled};

// Reuse the device-submission test backend without exposing test machinery in the library API.
#[allow(dead_code)]
mod device_support {
    use crate as train_station;

    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/device_submission/support.rs"
    ));
}

fn leaf() -> Tensor {
    Tensor::scalar(2.0f32).unwrap().requires_grad(true).unwrap()
}

#[test]
fn leaf_output_and_detached_handles_report_their_history() {
    let source = leaf();
    assert!(source.tracks_grad());
    assert!(source.is_leaf());

    let output = source.square().unwrap();
    assert!(output.tracks_grad());
    assert!(!output.is_leaf());

    let detached = output.detach();
    assert!(!detached.tracks_grad());
    assert!(detached.is_leaf());
    assert!(output.tracks_grad());
    assert!(!output.is_leaf());

    let plain = Tensor::scalar(1.0f32).unwrap();
    assert!(!plain.tracks_grad());
    assert!(plain.is_leaf());
}

#[test]
fn no_grad_skips_new_history_and_keeps_the_leaf() {
    let source = leaf();
    assert!(is_grad_enabled());
    {
        let _guard = no_grad();
        assert!(!is_grad_enabled());
        assert!(source.tracks_grad());
        assert!(source.is_leaf());

        let skipped = source.square().unwrap();
        assert!(!skipped.tracks_grad());
        assert!(skipped.is_leaf());

        let marked = Tensor::scalar(1.0f32).unwrap().requires_grad(true).unwrap();
        assert!(marked.tracks_grad());
        assert!(marked.is_leaf());

        {
            let _enabled = enable_grad();
            assert!(is_grad_enabled());
            let recorded = source.square().unwrap();
            assert!(recorded.tracks_grad());
            assert!(!recorded.is_leaf());
        }
        assert!(!is_grad_enabled());
    }
    assert!(is_grad_enabled());
}

#[test]
fn dark_territory_skips_recording_and_restores_the_mode() {
    let source = leaf();
    let skipped = dark_territory(|| {
        assert!(!is_grad_enabled());
        source.square().unwrap()
    });

    assert!(is_grad_enabled());
    assert!(!skipped.tracks_grad());
    assert!(skipped.is_leaf());
    assert!(source.tracks_grad());
    assert!(source.is_leaf());
}

#[test]
fn set_grad_accumulates_on_the_next_backward_and_none_clears() {
    let source = leaf();
    let assigned = Tensor::scalar(5.0f32).unwrap();
    source.set_grad(Some(assigned.clone())).unwrap();
    assert!(std::rc::Rc::ptr_eq(
        source.grad().unwrap().value(),
        assigned.value()
    ));
    assert!(!source.grad().unwrap().tracks_grad());

    source.square().unwrap().backward().unwrap();
    assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), [9.0]);

    source.set_grad(None).unwrap();
    assert!(source.grad().is_none());
}

#[test]
fn set_grad_replaces_a_leaf_and_rejects_a_mismatched_or_non_leaf_value() {
    let source = leaf();
    source
        .set_grad(Some(Tensor::scalar(5.0f32).unwrap()))
        .unwrap();
    source
        .set_grad(Some(Tensor::scalar(1.0f32).unwrap()))
        .unwrap();
    assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);

    let shape = source
        .set_grad(Some(Tensor::from_slice(&[1.0f32, 2.0]).unwrap()))
        .unwrap_err();
    assert_eq!(shape.kind(), ErrorKind::Shape);
    assert_eq!(
        shape.message(),
        "assigned gradient shape does not match the tensor"
    );
    let dtype = source
        .set_grad(Some(Tensor::scalar(1.0f64).unwrap()))
        .unwrap_err();
    assert_eq!(dtype.kind(), ErrorKind::Dtype);
    assert_eq!(
        dtype.message(),
        "assigned gradient dtype does not match the tensor"
    );
    assert_eq!(source.grad().unwrap().to_vec::<f32>().unwrap(), [1.0]);

    let output = source.square().unwrap();
    let non_leaf = output
        .set_grad(Some(Tensor::scalar(1.0f32).unwrap()))
        .unwrap_err();
    assert_eq!(non_leaf.kind(), ErrorKind::Gradient);
    assert_eq!(non_leaf.message(), "set_grad requires a leaf");
    assert!(output.grad().is_none());

    let plain = Tensor::scalar(1.0f32).unwrap();
    plain.set_grad(None).unwrap();
    let untracked = plain
        .set_grad(Some(Tensor::scalar(1.0f32).unwrap()))
        .unwrap_err();
    assert_eq!(untracked.message(), "set_grad requires a tracked leaf");
    let own = source.set_grad(Some(source.clone())).unwrap_err();
    assert_eq!(own.message(), "cannot assign a tensor as its own gradient");
}

#[test]
fn set_grad_rejects_a_stale_leaf_a_foreign_runtime_and_a_reverse_pass() {
    let mut live = leaf();
    let stale = live.clone();
    live.set_grad(Some(Tensor::scalar(3.0f32).unwrap()))
        .unwrap();

    {
        let _guard = set_grad_enabled(false);
        assert!(!live.square().unwrap().tracks_grad());
        live.fill_(0.0).unwrap();
        assert_eq!(live.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);
        assert!(live.is_leaf());
    }
    assert!(is_grad_enabled());

    let stale_error = stale
        .set_grad(Some(Tensor::scalar(1.0f32).unwrap()))
        .unwrap_err();
    assert_eq!(stale_error.message(), "stale leaf clone cannot be set");
    assert!(stale.set_grad(None).is_err());
    assert_eq!(live.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);

    let runtime = live.value().runtime();
    let foreign = runtime.fork().enter(|| Tensor::scalar(1.0f32).unwrap());
    let foreign_error = live.set_grad(Some(foreign)).unwrap_err();
    assert_eq!(foreign_error.kind(), ErrorKind::Execution);
    assert_eq!(
        foreign_error.message(),
        "assigned gradient uses another runtime"
    );
    assert_eq!(live.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);

    runtime.set_air_brake(true);
    let during = live.set_grad(None);
    runtime.set_air_brake(false);
    assert_eq!(
        during.unwrap_err().message(),
        "cannot set gradients during reverse-mode pass"
    );
    assert_eq!(live.grad().unwrap().to_vec::<f32>().unwrap(), [3.0]);
}

#[test]
fn nested_set_grad_enabled_guards_restore_and_skip_recording() {
    let source = leaf();
    assert!(is_grad_enabled());
    {
        let _disabled = set_grad_enabled(false);
        assert!(!is_grad_enabled());
        assert!(!source.square().unwrap().tracks_grad());
        {
            let _enabled = set_grad_enabled(true);
            assert!(is_grad_enabled());
            assert!(source.square().unwrap().tracks_grad());
            {
                let _inner = no_grad();
                assert!(!is_grad_enabled());
                assert!(!source.square().unwrap().tracks_grad());
            }
            assert!(is_grad_enabled());
        }
        assert!(!is_grad_enabled());
    }
    assert!(is_grad_enabled());
    assert!(source.tracks_grad());
    assert!(source.is_leaf());
}

#[test]
fn set_grad_rejects_a_foreign_device_and_accepts_the_matching_dtype() {
    use std::rc::Rc;
    use std::sync::Arc;

    use crate::{Bf16, BuiltinCpuProvider, C64, F16, Runtime};

    let mut builder = Runtime::builder().install(BuiltinCpuProvider).unwrap();
    let foreign = builder
        .register_device_backend(
            device_support::FOREIGN,
            device_support::Fake(Arc::new(device_support::State::default())),
        )
        .unwrap();

    let runtime = builder.build().unwrap();
    runtime.enter(|| {
        for value in [
            Tensor::scalar(2.0f32).unwrap(),
            Tensor::scalar(F16::from_f32(2.0)).unwrap(),
            Tensor::scalar(Bf16::from_f32(2.0)).unwrap(),
            Tensor::scalar(C64::new(2.0, -1.0)).unwrap(),
        ] {
            let source = value.clone().requires_grad(true).unwrap();
            // A distinct allocation avoids the independent self-assignment refusal.
            let assigned = value.to_device(&foreign).unwrap();
            let matching = assigned.to_device(source.device()).unwrap();

            for populated in [false, true] {
                if populated {
                    source.set_grad(Some(matching.clone())).unwrap();
                }

                let error = source.set_grad(Some(assigned.clone())).unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Device);
                assert_eq!(
                    error.message(),
                    "assigned gradient device does not match the tensor"
                );

                if populated {
                    assert!(Rc::ptr_eq(source.grad().unwrap().value(), matching.value()));
                } else {
                    assert!(source.grad().is_none());
                }
            }

            source.set_grad(Some(matching.clone())).unwrap();
            let gradient = source.grad().unwrap();
            assert_eq!(gradient.dtype(), source.dtype());
            assert_eq!(gradient.device(), source.device());
            assert!(!gradient.tracks_grad());
            assert!(Rc::ptr_eq(gradient.value(), matching.value()));
        }
    });
}

#[test]
fn set_grad_on_a_half_leaf_detaches_accumulates_and_clears_exact_bits() {
    use crate::{BackwardOptions, Bf16, F16};

    let source = Tensor::scalar(F16::from_f32(2.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let assigned = Tensor::scalar(F16::from_bits(0x3c01))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    source.set_grad(Some(assigned.clone())).unwrap();
    let snapshot = source.grad().unwrap();
    assert!(!snapshot.tracks_grad());
    assert!(assigned.tracks_grad());
    assert_eq!(snapshot.to_vec::<F16>().unwrap()[0].to_bits(), 0x3c01);

    let error = source
        .set_grad(Some(Tensor::scalar(Bf16::from_f32(1.0)).unwrap()))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(
        source.grad().unwrap().to_vec::<F16>().unwrap()[0].to_bits(),
        0x3c01
    );

    source
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(F16::from_f32(1.0 / 2048.0)).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = source.grad().unwrap();
    assert_eq!(gradient.dtype(), source.dtype());
    assert_eq!(gradient.device(), source.device());
    assert!(!gradient.tracks_grad());
    assert_eq!(gradient.to_vec::<F16>().unwrap()[0].to_bits(), 0x3c02);
    assert!(assigned.grad().is_none());

    source.set_grad(None).unwrap();
    assert!(source.grad().is_none());
    assert_eq!(snapshot.to_vec::<F16>().unwrap()[0].to_bits(), 0x3c01);
    source.set_grad(Some(assigned)).unwrap();
    assert_eq!(
        source.grad().unwrap().to_vec::<F16>().unwrap()[0].to_bits(),
        0x3c01
    );
}

#[test]
fn set_grad_on_a_complex_leaf_detaches_accumulates_and_clears_exact_bits() {
    use crate::{BackwardOptions, C64, C128};

    let source = Tensor::scalar(C64::new(2.0, 3.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let assigned = Tensor::scalar(C64::new(1.0, -2.0))
        .unwrap()
        .requires_grad(true)
        .unwrap();
    source.set_grad(Some(assigned.clone())).unwrap();
    let snapshot = source.grad().unwrap();

    let bits = |tensor: &Tensor| {
        let value = tensor.to_vec::<C64>().unwrap()[0];
        [value.re.to_bits(), value.im.to_bits()]
    };

    assert!(!snapshot.tracks_grad());
    assert!(assigned.tracks_grad());

    let error = source
        .set_grad(Some(Tensor::scalar(C128::new(1.0, -2.0)).unwrap()))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Dtype);
    assert_eq!(
        bits(&source.grad().unwrap()),
        [1.0f32.to_bits(), (-2.0f32).to_bits()]
    );

    source
        .backward_with(BackwardOptions {
            seed: Some(Tensor::scalar(C64::new(0.5, 0.25)).unwrap()),
            retain: false,
        })
        .unwrap();

    let gradient = source.grad().unwrap();
    assert_eq!(gradient.dtype(), source.dtype());
    assert_eq!(gradient.device(), source.device());
    assert!(!gradient.tracks_grad());
    assert_eq!(bits(&gradient), [1.5f32.to_bits(), (-1.75f32).to_bits()]);
    assert!(assigned.grad().is_none());

    source.set_grad(None).unwrap();
    assert!(source.grad().is_none());
    assert_eq!(bits(&snapshot), [1.0f32.to_bits(), (-2.0f32).to_bits()]);
    source.set_grad(Some(assigned)).unwrap();
    assert_eq!(bits(&source.grad().unwrap()), bits(&snapshot));
}
