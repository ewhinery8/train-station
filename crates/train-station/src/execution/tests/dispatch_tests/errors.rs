use super::*;

#[test]
fn dispatch_missing_kernel_and_mixed_runtime() {
    echo_runtime().enter(|| {
        let input = Tensor::from_slice(&[1.0f32]).expect("input");
        let missing = input.apply(EchoBare).expect("deferred without kernel");

        let error = match missing.eval() {
            Err(error) => error,
            Ok(_) => panic!("select fails"),
        };

        assert!(error.kind() == ErrorKind::Catalog || error.kind() == ErrorKind::Execution);

        let forked = default_runtime().expect("owner").fork();
        let other = forked
            .enter(|| Tensor::from_slice(&[2.0f32]))
            .expect("other owner");

        match input.apply_inputs(EchoBinary, &[&other]) {
            Err(error) => assert_eq!(error.kind(), ErrorKind::Execution),
            Ok(_) => panic!("mixed runtimes"),
        }
    });
}

#[test]
fn dispatch_attributes_uncacheable_pair_reentry_unwind() {
    echo_runtime().enter(|| {
        let input = Tensor::from_slice(&[4.0f32, 5.0]).expect("input");
        let tagged = input
            .apply(EchoTagged {
                attributes: EchoTag { tag: 7 },
            })
            .expect("tagged");
        assert_eq!(tagged.to_vec::<f32>().expect("tagged values"), [28.0, 35.0]);

        let opaque = input.apply(EchoOpaque).expect("opaque");
        assert_eq!(opaque.to_vec::<f32>().expect("opaque values"), [4.0, 5.0]);

        let (kept, dropped) = input.apply(EchoPair).expect("pair");
        drop(dropped);
        assert_eq!(kept.to_vec::<f32>().expect("kept sibling"), [4.0, 5.0]);

        let reenter = input.apply(EchoReenter).expect("reenter handle");
        REENTER.with(|slot| *slot.borrow_mut() = Some(reenter.clone()));

        let error = match reenter.eval() {
            Err(error) => error,
            Ok(_) => panic!("reentry"),
        };

        assert_eq!(error.kind(), ErrorKind::Execution);
        REENTER.with(|slot| *slot.borrow_mut() = None);

        let panicked = input.apply(EchoPanic).expect("panic handle");
        let caught = catch_unwind(AssertUnwindSafe(|| panicked.eval()));
        assert!(caught.is_err());

        let error = match panicked.eval() {
            Err(error) => error,
            Ok(_) => panic!("failed after panic"),
        };

        assert_eq!(error.kind(), ErrorKind::Execution);
    });
}
