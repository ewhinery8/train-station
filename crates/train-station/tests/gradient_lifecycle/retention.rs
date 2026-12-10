//! `retain_grad`, `requires_grad` and `detach`: nonleaf retention, recording mode and aliasing.
use crate::common::*;

#[test]
fn retain_grad_publishes_a_nonleaf_gradient_only_when_requested() {
    let x = leaf(&[1.0, 2.0]);
    let plain_hidden = x.mul(&plain(&[3.0, 3.0])).unwrap();
    let kept = plain_hidden.square().unwrap();
    kept.retain_grad().unwrap();
    kept.sum().unwrap().backward().unwrap();

    assert_eq!(gradient(&kept), [1.0, 1.0]);
    assert!(plain_hidden.grad().is_none());
    assert_eq!(gradient(&x), [18.0, 36.0]);

    // Clearing a retained slot leaves the leaf alone.
    kept.zero_grad().unwrap();
    assert!(kept.grad().is_none());
    assert_eq!(gradient(&x), [18.0, 36.0]);
}

#[test]
fn retain_grad_accumulates_over_retained_passes_and_is_idempotent() {
    let x = leaf(&[1.0, 2.0]);
    let hidden = x.square().unwrap();
    hidden.retain_grad().unwrap();
    hidden.retain_grad().unwrap();
    let loss = hidden.sum().unwrap();

    loss.backward_with(retain()).unwrap();
    loss.backward_with(retain()).unwrap();
    assert_eq!(gradient(&hidden), [2.0, 2.0]);
    assert_eq!(gradient(&x), [4.0, 8.0]);
}

#[test]
fn retain_grad_on_a_leaf_is_a_no_op_and_on_an_untracked_tensor_is_refused() {
    let x = leaf(&[1.0]);
    x.retain_grad().unwrap();
    assert_eq!(kind(plain(&[1.0]).retain_grad()), ErrorKind::Gradient);

    let _guard = no_grad();
    let unrecorded = x.square().unwrap();
    assert_eq!(kind(unrecorded.retain_grad()), ErrorKind::Gradient);
}

#[test]
fn a_late_retain_grad_misses_a_pass_that_already_ran() {
    let x = leaf(&[2.0]);
    let hidden = x.square().unwrap();
    let loss = hidden.sum().unwrap();
    loss.backward_with(retain()).unwrap();
    assert!(hidden.grad().is_none());

    hidden.retain_grad().unwrap();
    loss.backward_with(retain()).unwrap();
    assert_eq!(gradient(&hidden), [1.0]);
    assert_eq!(gradient(&x), [8.0]);
}

#[test]
fn requires_grad_admits_exactly_the_float_and_complex_dtypes() {
    for dtype in ALL {
        let tensor = Tensor::from_slice(&[1.0f32]).unwrap().cast(dtype).unwrap();
        let outcome = tensor.requires_grad(true);
        let differentiable = [
            &F32_DTYPE,
            &F64_DTYPE,
            &F16_DTYPE,
            &BF16_DTYPE,
            &C64_DTYPE,
            &C128_DTYPE,
        ]
        .iter()
        .any(|candidate| same(candidate, dtype));
        let label = format!("{:?}", dtype.identity());

        if differentiable {
            outcome.expect(&label);
        } else {
            assert_eq!(kind(outcome), ErrorKind::Dtype, "{label}");
        }
    }
}

#[test]
fn requires_grad_false_drops_a_leaf_and_refuses_a_nonleaf() {
    let x = leaf(&[1.0, 2.0]);
    let hidden = x.square().unwrap();
    assert_eq!(
        kind(hidden.clone().requires_grad(false)),
        ErrorKind::Gradient
    );

    // Enabling again keeps the identity: clones still share one slot.
    let same_slot = x.clone().requires_grad(true).unwrap();
    x.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&same_slot), [2.0, 4.0]);

    let off = x.clone().requires_grad(false).unwrap();
    assert!(off.grad().is_none());
    let output = off.square().unwrap().sum().unwrap();
    assert_eq!(kind(output.backward()), ErrorKind::Gradient);

    // Re-enabling the dropped handle makes a fresh leaf, not the old slot.
    let fresh = off.requires_grad(true).unwrap();
    assert!(fresh.grad().is_none());
    fresh.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&fresh), [1.0, 1.0]);
    assert_eq!(gradient(&x), [2.0, 4.0]);
}

#[test]
fn no_grad_records_nothing_and_enable_grad_restores_recording() {
    let x = leaf(&[2.0]);
    {
        let _off = no_grad();
        assert_eq!(
            kind(x.square().unwrap().sum().unwrap().backward()),
            ErrorKind::Gradient
        );
        {
            let _on = enable_grad();
            x.square().unwrap().sum().unwrap().backward().unwrap();
        }
        assert_eq!(
            kind(x.square().unwrap().sum().unwrap().backward()),
            ErrorKind::Gradient
        );
    }
    assert_eq!(gradient(&x), [4.0]);

    // A leaf created while recording is off is still a leaf.
    let late = {
        let _off = no_grad();
        plain(&[1.0]).requires_grad(true).unwrap()
    };
    late.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&late), [2.0]);
}

#[test]
fn detach_shares_values_cuts_the_derivative_and_starts_a_fresh_identity() {
    let x = leaf(&[1.0, 2.0]);
    let hidden = x.square().unwrap();
    let cut = hidden.detach();
    assert_eq!(values(&cut), [1.0, 4.0]);
    assert_eq!(kind(cut.sum().unwrap().backward()), ErrorKind::Gradient);
    assert!(cut.grad().is_none());

    // Only the attached factor receives a gradient.
    let weight = leaf(&[3.0, 3.0]);
    weight.mul(&cut).unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&weight), [1.0, 4.0]);
    assert!(x.grad().is_none());

    // A detached tensor can become an independent leaf; the source is untouched.
    let again = cut.requires_grad(true).unwrap();
    again.sum().unwrap().backward().unwrap();
    assert_eq!(gradient(&again), [1.0, 1.0]);
    assert!(x.grad().is_none());
}

#[test]
fn detach_aliases_storage_and_a_snapshot_survives_a_host_write_of_its_source() {
    let mut x = leaf(&[1.0, 2.0]);
    let alias = x.detach();
    assert_eq!(
        x.host_read::<f32>().unwrap().as_ref().as_ptr(),
        alias.host_read::<f32>().unwrap().as_ref().as_ptr()
    );

    // The write copies shared storage first, so the detached snapshot keeps its bytes.
    {
        let _guard = no_grad();
        x.host_write::<f32, _>(|data| data[0] = 7.0).unwrap();
    }
    assert_eq!(values(&x), [7.0, 2.0]);
    assert_eq!(values(&alias), [1.0, 2.0]);
}

#[test]
fn a_host_write_of_a_saved_operand_leaves_the_pass_its_recorded_bytes() {
    // `mul` saves the untracked factor; a write after recording must not reach the save,
    // whether the factor was ready or still deferred when it was saved.
    for deferred in [false, true] {
        let x = leaf(&[1.0, 2.0]);
        let mut weight = plain(&[3.0, 4.0]);

        if deferred {
            weight = weight.add(&plain(&[0.0, 0.0])).unwrap();
        }
        let loss = x.mul(&weight).unwrap().sum().unwrap();

        {
            let _guard = no_grad();
            weight
                .host_write::<f32, _>(|data| data.fill(100.0))
                .unwrap();
        }

        assert_eq!(values(&weight), [100.0, 100.0]);
        loss.backward().unwrap();
        assert_eq!(gradient(&x), [3.0, 4.0], "deferred: {deferred}");
    }
}
