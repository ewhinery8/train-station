//! Live frame accounting and transactional publication for compiled tile inputs.
use std::cell::RefCell;
use std::io::Write;
use std::rc::Rc;
use std::sync::Arc;

use crate::memory::{MemoryPolicy, tests::scratch_probe};
use crate::ops::shared::tests::test_support::bits;
use crate::plan::{
    CompileOptions, Executable,
    compile::tests::guard::transposed,
    compile::tests::{add_mul, builder_with, ordinary, ramp, teams},
};
use crate::runtime::{CpuFeatures, CpuThreading};
use crate::{BackwardOptions, BuiltinCpuProvider, ErrorKind, Runtime, Tensor};

/// Returns the live scratch request, extra backing and actual team size.
fn check_frame(
    compiled: &Arc<Executable>,
    inputs: [&Tensor; 3],
    gathered: usize,
) -> (usize, usize, u32) {
    let runtime = inputs[0].value().runtime();
    let expected = ordinary(inputs[0], inputs[1], inputs[2]);
    runtime.trim_memory();
    runtime.clear_selected_paths();
    let before = runtime.memory_stats();
    let samples = Rc::new(RefCell::new(Vec::new()));
    let observed = Rc::clone(&samples);
    let owner = runtime.clone();

    let outputs = scratch_probe::observe(
        Rc::new(move |_| observed.borrow_mut().push(owner.memory_stats())),
        || compiled.apply(&inputs).unwrap(),
    );

    assert_eq!(bits(&outputs[0]), expected);
    let paths = runtime.selected_paths();
    let path = paths
        .iter()
        .find(|path| path.name == "interpreted_tile")
        .unwrap();
    let scratch_bytes = usize::from(path.tile_n()) * 4 * (1 + gathered) * path.workers() as usize;
    let samples = samples.borrow();

    assert_eq!(samples.len(), 1, "exactly one tile frame must be acquired");
    assert_eq!(
        samples[0].requested_live_bytes() - before.requested_live_bytes(),
        outputs[0].layout().checkout_bytes(4) + scratch_bytes
    );
    let backing = samples[0].backing_charge() - before.backing_charge();
    assert!(backing >= outputs[0].layout().checkout_bytes(4) + scratch_bytes);

    writeln!(
        std::io::stderr(),
        "scratch gathered={gathered} workers={} tile={} scratch_bytes={scratch_bytes} live_backing_delta={backing} fallback={:?}",
        path.workers(),
        path.tile_n(),
        path.fallback()
    )
    .unwrap();

    assert_eq!(
        runtime.memory_stats().requested_live_bytes() - before.requested_live_bytes(),
        outputs[0].layout().checkout_bytes(4),
        "the joined frame has retired before publication"
    );

    (scratch_bytes, backing, path.workers())
}

fn check_gradients(compiled: &Arc<Executable>, inputs: [&Tensor; 3]) {
    for demand in [[true, true, false], [true, true, true]] {
        let run = |compiled_path| {
            let tracked: Vec<_> = inputs
                .iter()
                .zip(demand)
                .map(|(input, requested)| (*input).clone().requires_grad(requested).unwrap())
                .collect();
            let refs: Vec<_> = tracked.iter().collect();

            let output = if compiled_path {
                compiled.apply(&refs).unwrap().remove(0)
            } else {
                tracked[0]
                    .add(&tracked[1])
                    .unwrap()
                    .mul(&tracked[2])
                    .unwrap()
            };
            let values = bits(&output);

            let seed = ramp(inputs[0].shape(), 0.0625);
            output
                .backward_with(BackwardOptions {
                    seed: Some(seed),
                    retain: false,
                })
                .unwrap();

            let gradients: Vec<_> = tracked
                .iter()
                .zip(demand)
                .map(|(input, requested)| {
                    let gradient = input.grad();
                    assert_eq!(gradient.is_some(), requested);
                    gradient.map(|gradient| bits(&gradient))
                })
                .collect();

            (values, gradients)
        };
        assert_eq!(run(true), run(false));
    }
}

pub(in super::super) fn actual_gathers() {
    for threading in [CpuThreading::CallerOnly, CpuThreading::HelpersAllowed] {
        let runtime = builder_with(threading, CpuFeatures::detect())
            .memory_policy(MemoryPolicy::bounded(1 << 24, 0).unwrap())
            .install(BuiltinCpuProvider)
            .unwrap()
            .build()
            .unwrap();
        runtime.enter(|| {
            let compiled = runtime
                .compile(&add_mul(&runtime, 2, false), CompileOptions::new())
                .unwrap();
            let shape = [37, 301];
            let (x, y, z) = (ramp(&shape, 0.25), ramp(&shape, -0.5), ramp(&shape, 0.125));
            let strided = transposed(shape, 0.25);
            assert!(!strided.layout().is_contiguous());
            let packed = [&x, &y, &z];
            let gathered = [&strided, &y, &z];

            let full_packed = check_frame(&compiled, packed, 0);
            let full_gathered = check_frame(&compiled, gathered, 1);
            assert_eq!(full_packed.2, if teams(&runtime) { 2 } else { 1 });
            assert_eq!(full_packed.2, full_gathered.2);
            assert_eq!(full_gathered.0, 2 * full_packed.0);
            assert_eq!(full_gathered.1 - full_packed.1, full_packed.0);
            check_gradients(&compiled, packed);
            check_gradients(&compiled, gathered);

            runtime.cpu_executor().set_capacity(1).unwrap();
            let small_packed = check_frame(&compiled, packed, 0);
            let small_gathered = check_frame(&compiled, gathered, 1);
            assert_eq!(small_packed.2, 1);
            assert_eq!(small_gathered.2, 1);
            assert_eq!(small_gathered.0, 2 * small_packed.0);
            assert!(small_packed.0 <= full_packed.0);
            assert_eq!(small_gathered.1 - small_packed.1, small_packed.0);
            check_gradients(&compiled, gathered);

            check_budget(&runtime, &compiled, (packed, gathered, small_packed.1));
        });
    }
}

fn check_budget(
    runtime: &Runtime,
    compiled: &Arc<Executable>,
    (packed, gathered, admitted_backing): ([&Tensor; 3], [&Tensor; 3], usize),
) {
    let expected = ordinary(packed[0], packed[1], packed[2]);
    runtime.trim_memory();
    let before = runtime.memory_stats();
    let limit = before.backing_charge() + admitted_backing;
    runtime.set_memory_policy(MemoryPolicy::bounded(limit, 0).unwrap());

    let output = compiled.apply(&packed).unwrap();
    assert_eq!(bits(&output[0]), expected);
    drop(output);
    assert_eq!(runtime.memory_stats(), before);

    // Bind directly so a failed handle remains observable after realization fails.
    let set = compiled.plan.compiled().unwrap();
    let selected = crate::plan::compile::select::select(set, runtime, &gathered).unwrap();
    let variant = &set.variants[selected.index].executable;
    let layout = selected.layout.unwrap();
    let outputs = crate::consist::Consist::One([crate::execution::DeferredOutput {
        dtype: gathered[0].value().dtype(),
        layout,
        device: *gathered[0].value().device(),
    }]);

    let values =
        crate::execution::bind_executable_with(variant, (runtime, &gathered), (outputs, 0));
    let failed = Tensor::from_value(Rc::clone(&values.as_ref()[0]));

    runtime.clear_selected_paths();
    let error = failed.eval().unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Allocation);
    assert!(!failed.value().is_ready());
    assert_eq!(failed.eval().unwrap_err().kind(), ErrorKind::Allocation);
    assert_eq!(runtime.memory_stats(), before);
    assert!(
        runtime
            .selected_paths()
            .iter()
            .all(|path| path.name != "interpreted_tile")
    );

    // Retrying a separate invocation with enough backing uses the same recipe.
    runtime.set_memory_policy(MemoryPolicy::bounded(1 << 24, 0).unwrap());
    check_frame(compiled, gathered, 1);
}
