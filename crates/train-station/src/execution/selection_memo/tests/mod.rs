use super::{ENTRY_LIMIT, SelectionMemo};
use crate::F32_DTYPE;
use crate::kernel::{ConfigurationQuery, KernelSignature};
use crate::layout::Layout;
use crate::operation::{Numerics, TensorSpec};
use crate::ops::Add;
use crate::runtime::{BuiltinCpuProvider, CPU_DEVICE, Runtime};

#[test]
fn bypass_restores_the_outer_scope_after_nested_unwind() {
    let memo = SelectionMemo::new();
    memo.without(|| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            memo.without(|| panic!("aborted validation request"));
        }));
        assert!(result.is_err());
        assert!(memo.disabled.get());
    });
    assert!(!memo.disabled.get());

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        memo.without(|| panic!("aborted outer validation request"));
    }));
    assert!(result.is_err());
    assert!(!memo.disabled.get());
}

#[test]
fn changing_shapes_bound_retention_and_high_rank_uses_the_fallback() {
    let runtime = Runtime::builder()
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let operation = runtime.catalog().operation_for::<Add>().unwrap().id();
    let memo = SelectionMemo::new();

    let choose = |layout: &Layout| {
        let spec = TensorSpec::new(F32_DTYPE.identity(), layout, CPU_DEVICE);
        memo.select(
            runtime.catalog(),
            (operation, &()),
            ConfigurationQuery::new(
                KernelSignature {
                    inputs: &[spec, spec],
                    outputs: &[spec],
                    numerics: Numerics::STRICT,
                },
                None,
                1,
            ),
        )
        .unwrap();
    };

    choose(&Layout::from_shape(&[1; 9], 4).unwrap());
    assert!(memo.state.borrow().slots.is_empty());
    for extent in 0..1024 {
        choose(&Layout::from_shape(&[extent], 4).unwrap());
    }

    let state = memo.state.borrow();
    assert_eq!(state.slots.len(), ENTRY_LIMIT);
    assert!(state.slots.iter().flatten().count() <= ENTRY_LIMIT);
    assert!(state.slots.iter().flatten().all(|entry| {
        entry.inputs.len() + entry.outputs.len() <= super::SPEC_LIMIT
            && entry.attributes.as_bytes().len() <= super::ATTRIBUTE_LIMIT
            && entry
                .inputs
                .iter()
                .chain(&entry.outputs)
                .all(|spec| spec.rank() <= super::RANK_LIMIT)
    }));
}
