//! Fixture identity and roundtrip contracts.

use train_station::Tensor;

use super::{Fixture, FixtureTensor, StorageBase, TensorIdentity, TensorLayout, ViewRecipe};

#[test]
fn fixture_roundtrip_repeat_view_and_alias() {
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut bytes = Vec::new();
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }

    let base = Tensor::from_iter(values, &[2, 3]).expect("base");
    let view = base.transpose(0, 1).expect("view");
    let alias = base
        .unsqueeze(0)
        .expect("unsq")
        .squeeze(Some(0))
        .expect("sq");

    let fixture = Fixture::new(
        vec![StorageBase::new("base-0", vec![2, 3], bytes)],
        vec![
            operand("left", base.layout(), ("leaf-repeat", ViewRecipe::Identity)),
            operand(
                "right",
                base.layout(),
                ("leaf-repeat", ViewRecipe::Identity),
            ),
            operand(
                "view",
                view.layout(),
                ("leaf-view", ViewRecipe::Transpose { dim0: 0, dim1: 1 }),
            ),
            operand(
                "alias",
                alias.layout(),
                ("leaf-alias", ViewRecipe::DetachAlias),
            ),
        ],
    );

    let encoded = fixture.encode().expect("encode");
    let decoded = Fixture::decode(&encoded).expect("decode");
    assert_eq!(decoded, fixture);
    let imported = decoded.import().expect("import");
    assert_eq!(imported.len(), 4);
    let original = imported[0].host_read::<f32>().unwrap();
    for index in [1, 3] {
        let alias = imported[index].host_read::<f32>().unwrap();
        assert_eq!(original.as_slice().as_ptr(), alias.as_slice().as_ptr());
    }

    imported[0].sum().unwrap().backward().unwrap();
    assert_eq!(
        imported[1].grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
    assert!(imported[3].grad().is_none());

    imported[0].zero_grad().unwrap();
    imported[2].sum().unwrap().backward().unwrap();
    assert_eq!(
        imported[0].grad().unwrap().to_vec::<f32>().unwrap(),
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );

    assert_eq!(imported[0].shape(), &[2, 3]);
    assert_eq!(imported[1].to_vec::<f32>().expect("repeat"), values);
    assert_eq!(imported[2].shape(), &[3, 2]);
    assert!(!imported[2].layout().is_contiguous());
    assert_eq!(
        imported[2].to_vec::<f32>().expect("view values"),
        [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
    assert_eq!(imported[3].shape(), &[2, 3]);
    assert_eq!(imported[3].to_vec::<f32>().expect("alias"), values);
    assert_eq!(
        imported[3].layout().byte_strides(),
        base.layout().byte_strides()
    );
}

fn operand(
    name: &str,
    layout: &train_station::tensor::Layout,
    identity: (&str, ViewRecipe),
) -> FixtureTensor {
    let (leaf, view_recipe) = identity;
    FixtureTensor::new(
        name,
        TensorLayout {
            shape: layout.shape().to_vec(),
            byte_strides: layout.byte_strides().to_vec(),
            byte_offset: layout.byte_offset(),
        },
        TensorIdentity {
            base_id: "base-0".to_string(),
            leaf_id: Some(leaf.to_string()),
            view_recipe,
        },
    )
}

#[test]
fn hostile_lengths_versions_and_budget_fail_before_allocation() {
    use crate::worker::ProtocolLimits;

    let fixture = Fixture::new(Vec::new(), Vec::new()).with_output_ordinals(Vec::new());
    let mut bytes = fixture.encode().unwrap();
    let count_offset = bytes.len() - 5;
    bytes[count_offset..count_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());

    assert!(
        Fixture::decode(&bytes)
            .unwrap_err()
            .message()
            .contains("output count")
    );

    let bytes = fixture.encode().unwrap();
    assert!(
        Fixture::decode_with(&bytes, ProtocolLimits::DEFAULT.with_max_decoded_alloc(0)).is_err()
    );

    let mut bad_version = bytes.clone();
    bad_version[10] = b'9';
    assert!(Fixture::decode(&bad_version).is_err());

    assert!(
        fixture
            .encode_with(ProtocolLimits::DEFAULT.with_max_fixture_bytes(1))
            .is_err()
    );
}

#[test]
fn conflicting_storage_identity_and_invalid_layout_are_rejected() {
    let base = StorageBase::new("base-0", vec![1], 1.0f32.to_le_bytes().to_vec());
    let tensor = Tensor::from_slice(&[1.0f32]).unwrap();
    let first = operand("first", tensor.layout(), ("leaf", ViewRecipe::Identity));
    let mut second = operand("second", tensor.layout(), ("leaf", ViewRecipe::Identity));
    second.base_id = "base-1".into();
    let mut other = base.clone();
    other.id = "base-1".into();

    let conflict = Fixture::new(vec![base.clone(), other], vec![first.clone(), second]);
    assert!(conflict.import().is_err());
    assert!(conflict.encode().is_err());

    let duplicate = Fixture::new(vec![base.clone(), base.clone()], vec![first.clone()]);
    assert!(duplicate.import().is_err());

    let mut malformed = first;
    malformed.byte_strides.clear();
    assert!(Fixture::new(vec![base], vec![malformed]).encode().is_err());
}

#[test]
fn scalar_bits_and_negotiated_rank_survive_import() {
    use crate::worker::ProtocolLimits;
    let bits = [0x80000000u32, 0x7fc12345, 0x3f800000];
    let bytes: Vec<_> = bits.iter().flat_map(|value| value.to_le_bytes()).collect();

    let tensor = Tensor::from_slice(&[0.0f32; 3]).unwrap();
    let descriptor = operand("values", tensor.layout(), ("leaf", ViewRecipe::Identity));
    let fixture = Fixture::new(
        vec![StorageBase::new("base-0", vec![3], bytes)],
        vec![descriptor],
    );

    let values = Fixture::decode(&fixture.encode().unwrap())
        .unwrap()
        .import()
        .unwrap()[0]
        .to_vec::<f32>()
        .unwrap();

    assert_eq!(
        values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        bits
    );

    let fixture = Fixture::new(
        vec![StorageBase::new(
            "base-0",
            vec![1; 17],
            1.0f32.to_le_bytes().to_vec(),
        )],
        Vec::new(),
    );

    let limits = ProtocolLimits::DEFAULT;
    let decoded = Fixture::decode_with(&fixture.encode_with(limits).unwrap(), limits).unwrap();
    decoded.import_with(limits).unwrap();
    assert!(fixture.encode_with(limits.with_max_rank(16)).is_err());

    let oversized = Fixture::new(
        vec![StorageBase::new(
            "base-0",
            vec![1; 18],
            1.0f32.to_le_bytes().to_vec(),
        )],
        Vec::new(),
    );
    assert!(oversized.encode_with(limits).is_err());
}

fn imports<T: train_station::Element + PartialEq + std::fmt::Debug, const WIDTH: usize>(
    name: &str,
    values: [T; 3],
    to_le: fn(T) -> [u8; WIDTH],
) {
    let bytes: Vec<u8> = values.iter().flat_map(|value| to_le(*value)).collect();
    let tensor = Tensor::from_slice(&values).unwrap();
    let mut values_operand = operand("values", tensor.layout(), ("leaf", ViewRecipe::Identity));

    // Only floating tensors can be leaves: integer and Bool operands import without one.
    values_operand.leaf_id = None;
    let fixture = Fixture::new(
        vec![StorageBase::typed("base-0", name, (vec![3], bytes))],
        vec![values_operand],
    );

    let imported = Fixture::decode(&fixture.encode().unwrap())
        .unwrap()
        .import()
        .unwrap();

    assert_eq!(imported[0].dtype().name(), name);
    assert_eq!(imported[0].to_vec::<T>().unwrap(), values, "{name}");
}

#[test]
fn every_built_in_dtype_encodes_decodes_and_imports_little_endian_bytes() {
    imports("f32", [-0.0f32, 1.5, f32::INFINITY], f32::to_le_bytes);
    imports("f64", [-0.0f64, 1.5, f64::MIN], f64::to_le_bytes);
    imports("i8", [i8::MIN, -1, i8::MAX], i8::to_le_bytes);
    imports("u8", [0u8, 1, u8::MAX], u8::to_le_bytes);
    imports("i16", [i16::MIN, -1, i16::MAX], i16::to_le_bytes);
    imports("u16", [0u16, 1, u16::MAX], u16::to_le_bytes);
    imports("i32", [i32::MIN, -1, i32::MAX], i32::to_le_bytes);
    imports("u32", [0u32, 1, u32::MAX], u32::to_le_bytes);
    imports("i64", [i64::MIN, -1, i64::MAX], i64::to_le_bytes);
    imports("u64", [0u64, 1, u64::MAX], u64::to_le_bytes);
    imports("i128", [i128::MIN, -1, i128::MAX], i128::to_le_bytes);
    imports("u128", [0u128, 1, u128::MAX], u128::to_le_bytes);
    imports(
        "bool",
        [
            train_station::Bool(0),
            train_station::Bool(1),
            train_station::Bool(0),
        ],
        |value| [value.0],
    );
}
