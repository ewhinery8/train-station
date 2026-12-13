//! Recorded Expand and generic as_strided have distinct staged half adjoints.

use super::super::{
    ABI_VERSION, CaseDescriptor, NativeContext, RunDescriptor, TensorDescriptor, export_optional,
    owned_inputs, owned_seed,
};
use crate::worker::ffi::ConfigurationDescriptor;
use crate::worker::{EncodedTensor, GradSlot, RecipeId};
use crate::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

fn fixture(brain: bool) -> Fixture {
    let dtype = if brain { "bf16" } else { "f16" };
    let bases =
        ["input", "other"].map(|name| StorageBase::typed(name, dtype, (vec![], vec![0; 2])));
    let input = FixtureTensor::new(
        "input",
        TensorLayout {
            shape: vec![2, 2],
            byte_strides: vec![0, 0],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "input".into(),
            leaf_id: Some("input".into()),
            view_recipe: ViewRecipe::Expand { shape: vec![2, 2] },
        },
    );
    let other = FixtureTensor::new(
        "other",
        TensorLayout {
            shape: vec![],
            byte_strides: vec![],
            byte_offset: 0,
        },
        TensorIdentity {
            base_id: "other".into(),
            leaf_id: None,
            view_recipe: ViewRecipe::Identity,
        },
    );

    Fixture::new(bases.to_vec(), vec![input, other])
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct LegacyDescriptor {
    bytes: [u8; LEGACY_DESCRIPTOR_BYTES],
}

const LEGACY_DESCRIPTOR_BYTES: usize = std::mem::offset_of!(TensorDescriptor, view_kind);

#[test]
fn recorded_expand_preserves_one_half_sum_and_legacy_strided_arrays_keep_staged_sums() {
    for brain in [false, true] {
        let encoded = |value| {
            if brain {
                train_station::Bf16::from_f32(value).to_bits()
            } else {
                train_station::F16::from_f32(value).to_bits()
            }
        };

        let fixture = fixture(brain);
        let mut owned = owned_inputs(&fixture).unwrap();
        assert_eq!(owned.descriptors[0].view_kind, 1);
        let top = if brain { 256.0f32 } else { 2048.0 };
        let seed = EncodedTensor::new(
            vec![2, 2],
            [top, 1.0, -top, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        let seed_owned = owned_seed(&seed, None).unwrap();
        let context = NativeContext::create(&ConfigurationDescriptor::cpu()).unwrap();

        let invoke = |inputs| {
            let prepared = context
                .prepare(&CaseDescriptor {
                    abi_version: ABI_VERSION,
                    struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                    recipe_id: RecipeId::Add.as_u32(),
                    input_count: 2,
                    inputs,
                    attributes: std::ptr::null(),
                    attributes_bytes: 0,
                })
                .unwrap();

            let result = prepared
                .run(&RunDescriptor::vjp(seed_owned.descriptors.as_ptr(), 1))
                .unwrap();
            let GradSlot::Defined(gradient) = export_optional(&result, 1).unwrap() else {
                panic!("tracked scalar leaf");
            };

            assert!(gradient.shape().is_empty());
            u16::from_le_bytes(gradient.bytes().try_into().unwrap())
        };

        assert_eq!(invoke(owned.descriptors.as_ptr()), encoded(2.0));
        owned.descriptors[0].view_kind = 0;
        assert_eq!(invoke(owned.descriptors.as_ptr()), encoded(1.0));

        let legacy: Vec<_> = owned
            .descriptors
            .iter()
            .map(|descriptor| {
                let mut descriptor = *descriptor;
                descriptor.struct_size = std::mem::size_of::<LegacyDescriptor>() as u32;
                let mut legacy = LegacyDescriptor {
                    bytes: [0; LEGACY_DESCRIPTOR_BYTES],
                };

                // SAFETY: the initialized C descriptor prefix fits the aligned legacy record.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        (&raw const descriptor).cast::<u8>(),
                        legacy.bytes.as_mut_ptr(),
                        legacy.bytes.len(),
                    );
                }

                legacy
            })
            .collect();
        assert_eq!(invoke(legacy.as_ptr().cast()), encoded(1.0));

        owned.descriptors[0].view_kind = 1;
        owned._strides[0][0] = 2;
        assert!(
            context
                .prepare(&CaseDescriptor {
                    abi_version: ABI_VERSION,
                    struct_size: std::mem::size_of::<CaseDescriptor>() as u32,
                    recipe_id: RecipeId::Add.as_u32(),
                    input_count: 2,
                    inputs: owned.descriptors.as_ptr(),
                    attributes: std::ptr::null(),
                    attributes_bytes: 0,
                })
                .is_err()
        );
    }
}
