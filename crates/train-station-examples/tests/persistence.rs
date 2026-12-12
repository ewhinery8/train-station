//! Tensor persistence through the tutorials' public paths: exact values, required fields,
//! selected metadata, selective archive loading, limits and digests, and restored `requires_grad`.
mod support;

use std::fs;
use std::io::Cursor;

use train_station::io::{
    ApplicationFields, Archive, ArchiveOptions, ArchiveProfile, IoErrorKind, JsonFormat,
    JsonMetadata, JsonOptions, JsonValue, Limits, LimitsSpec, LoadContext, MetadataFields,
    save_archive,
};
use train_station::{ErrorKind, Tensor, default_runtime};

use support::{bits, scratch, values};

fn awkward_floats() -> Tensor {
    let payload_nan = f32::from_bits(0x7fc0_0001);
    Tensor::from_slice(&[
        payload_nan,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        1e-45,
        f32::MAX,
        0.1,
        1e-7,
    ])
    .unwrap()
}

fn context_for(runtime: &train_station::Runtime) -> LoadContext<'_> {
    LoadContext::new(runtime)
}

#[test]
fn awkward_floats_round_trip_bit_exactly_through_every_path() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);
    let tensor = awkward_floats();
    let want = bits(&tensor);
    let directory = scratch("floats");

    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let options = JsonOptions::default().with_format(format);
        let text = tensor.to_json_with(&options).unwrap();
        assert!(
            text.contains("bits:7fc00001"),
            "NaN payload is spelled as bits"
        );
        assert!(
            text.contains("bits:80000000"),
            "negative zero is spelled as bits"
        );
        let path = directory.join("tensor.json");
        tensor.save_json_with(&path, &options).unwrap();
        let reloaded = [
            Tensor::from_json(&text, &context).unwrap(),
            Tensor::from_json_bytes(text.as_bytes(), &context).unwrap(),
            Tensor::read_json(Cursor::new(text.clone()), &context).unwrap(),
            Tensor::read_json(fs::File::open(&path).unwrap(), &context).unwrap(),
            Tensor::load_json_with(&path, &context).unwrap(),
        ];

        for tensor in reloaded {
            assert_eq!(bits(&tensor), want);
        }
    }

    for profile in [ArchiveProfile::Portable, ArchiveProfile::TrainStationV1] {
        let options = ArchiveOptions::default()
            .with_profile(profile)
            .with_digests(true);
        let bytes = tensor.to_binary(&options).unwrap();
        let path = directory.join("tensor.bin");
        tensor.save_with(&path, &options).unwrap();
        let reloaded = [
            Tensor::from_binary(&bytes, &context).unwrap(),
            Tensor::read_binary(Cursor::new(bytes.clone()), &context).unwrap(),
            Tensor::load_with(&path, &context).unwrap(),
        ];

        for tensor in reloaded {
            assert_eq!(bits(&tensor), want, "{profile:?}");
        }
    }
}

#[test]
fn wide_integers_are_decimal_strings_and_exact() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);
    let signed = Tensor::from_slice(&[i64::MAX, i64::MIN, 9_007_199_254_740_993]).unwrap();
    let text = signed.to_json().unwrap();
    assert!(text.contains("\"9223372036854775807\"") && text.contains("\"9007199254740993\""));

    assert_eq!(
        Tensor::from_json(&text, &context)
            .unwrap()
            .to_vec::<i64>()
            .unwrap(),
        signed.to_vec::<i64>().unwrap()
    );

    let unsigned = Tensor::from_slice(&[u64::MAX, 0]).unwrap();
    let wide = Tensor::from_slice(&[i128::MIN, i128::MAX]).unwrap();
    let widest = Tensor::from_slice(&[u128::MAX, 1]).unwrap();
    let v1 = ArchiveOptions::default().with_profile(ArchiveProfile::TrainStationV1);

    let reloaded = Tensor::from_binary(&unsigned.to_binary(&v1).unwrap(), &context).unwrap();
    assert_eq!(reloaded.to_vec::<u64>().unwrap(), [u64::MAX, 0]);
    let reloaded = Tensor::from_binary(&wide.to_binary(&v1).unwrap(), &context).unwrap();
    assert_eq!(reloaded.to_vec::<i128>().unwrap(), [i128::MIN, i128::MAX]);

    let text = widest.to_json().unwrap();
    let reloaded = Tensor::from_json(&text, &context).unwrap();
    assert_eq!(reloaded.to_vec::<u128>().unwrap(), [u128::MAX, 1]);
    let portable = ArchiveOptions::default().with_profile(ArchiveProfile::Portable);
    assert!(
        wide.to_binary(&portable).is_err(),
        "i128 has no portable spelling"
    );
}

#[test]
fn every_required_member_is_required() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);
    let members = [
        ("format", "\"format\":\"train-station.tensor\""),
        ("version", "\"version\":1"),
        ("dtype", "\"dtype\":\"f32\""),
        ("shape", "\"shape\":[2]"),
        ("encoding", "\"encoding\":\"values\""),
        ("data", "\"data\":[1.0,2.0]"),
    ];

    let document = |skip: Option<&str>| {
        let kept: Vec<&str> = members
            .iter()
            .filter(|(name, _)| Some(*name) != skip)
            .map(|(_, text)| *text)
            .collect();
        format!("{{{}}}", kept.join(","))
    };

    assert_eq!(
        values(&Tensor::from_json(&document(None), &context).unwrap()),
        [1.0, 2.0]
    );

    for (name, _) in members {
        let error = Tensor::from_json(&document(Some(name)), &context)
            .err()
            .unwrap();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "missing {name}");
    }

    let future = document(None).replace("\"version\":1", "\"version\":2");
    let error = Tensor::from_json(&future, &context).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::UnsupportedVersion);
}

#[test]
fn only_selected_metadata_is_written_and_read_back() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);
    let tensor = Tensor::from_slice(&[1.0f32, 2.0]).unwrap();
    let metadata = JsonMetadata::new()
        .with_name("weights")
        .with_tags(["a", "b"])
        .with_source_device("cpu")
        .with_application(JsonValue::String("step 7".into()));
    let none = JsonOptions::default().with_metadata(metadata.clone(), MetadataFields::default());

    assert_eq!(
        tensor.to_json_with(&none).unwrap(),
        tensor.to_json().unwrap()
    );
    let some = MetadataFields {
        name: true,
        tags: false,
        source: false,
        application: true,
    };

    let options = JsonOptions::default().with_metadata(metadata, some);
    let text = tensor.to_json_with(&options).unwrap();
    assert!(text.contains("\"name\":\"weights\"") && text.contains("step 7"));
    assert!(!text.contains("tags") && !text.contains("device") && !text.contains("\"cpu\""));

    let (reloaded, read) = Tensor::read_json_with_metadata(Cursor::new(text), &context).unwrap();
    assert_eq!(values(&reloaded), [1.0, 2.0]);
    assert_eq!(read.name(), Some("weights"));
    assert!(read.tags().is_empty() && read.source_device().is_none());
}

fn named_archive(directory: &std::path::Path) -> std::path::PathBuf {
    let path = directory.join("named.tsb");
    let weight = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0]).unwrap();
    let bias = Tensor::from_slice(&[0.5f32]).unwrap();
    let moment = Tensor::from_slice(&[9.0f32, 8.0, 7.0, 6.0]).unwrap();

    let mut fields = ApplicationFields::new();
    fields.insert("step", "12").unwrap();
    let options = ArchiveOptions::default()
        .with_digests(true)
        .with_application(fields);

    save_archive(
        &path,
        &[
            ("model.weight", &weight),
            ("model.bias", &bias),
            ("optimizer.moment", &moment),
        ],
        &options,
    )
    .unwrap();

    path
}

#[test]
fn selective_loading_returns_only_the_requested_entries_in_order() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);
    let path = named_archive(&scratch("selective"));
    let mut archive = Archive::open_file(&path).unwrap();

    assert_eq!(archive.entries().len(), 3);
    assert_eq!(archive.metadata().application().get("step"), Some("12"));
    assert!(archive.metadata().sha256("model.bias").is_some());

    let loaded = archive
        .load(&["optimizer.moment", "model.bias"], &context)
        .unwrap();
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].0, "optimizer.moment");
    assert_eq!(values(&loaded[0].1), [9.0, 8.0, 7.0, 6.0]);
    assert_eq!(values(&loaded[1].1), [0.5]);

    for names in [&["missing"][..], &["model.bias", "model.bias"][..]] {
        let error = archive.load(names, &context).err().unwrap();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{names:?}");
    }

    let reserved = ApplicationFields::new().insert("train_station.profile", "2");
    assert!(
        reserved.is_err(),
        "the train_station. namespace is reserved"
    );
}

#[test]
fn limits_reject_before_loading_and_digests_catch_flipped_bytes() {
    let runtime = default_runtime().unwrap();
    let path = named_archive(&scratch("limits"));

    let tight = |edit: fn(&mut LimitsSpec)| {
        let mut spec = LimitsSpec::default();
        edit(&mut spec);
        Limits::try_new(spec).unwrap()
    };
    let per_tensor = tight(|spec| spec.tensor_bytes = 8);
    let aggregate = tight(|spec| spec.selected_bytes = 20);

    for (limits, names, named) in [
        (
            per_tensor,
            &["model.weight"][..],
            "tensor_bytes limit 8 exceeded: ",
        ),
        (
            aggregate,
            &["model.weight", "optimizer.moment"][..],
            "selected_bytes limit 20 exceeded: ",
        ),
    ] {
        // One context sets the limits for opening and for loading.
        let context = LoadContext::new(&runtime).with_limits(limits);
        let mut archive = Archive::open_file_with(&path, &context).unwrap();
        let error = archive.load(names, &context).err().unwrap();
        assert_eq!(error.kind(), IoErrorKind::Limit);
        assert!(error.to_string().starts_with(named), "{error}");
    }

    // Header limits refuse the file before any payload is read.
    for limits in [
        tight(|spec| spec.encoded_bytes = 16),
        tight(|spec| spec.entries = 2),
    ] {
        let context = LoadContext::new(&runtime).with_limits(limits);
        let error = Archive::open_file_with(&path, &context).err().unwrap();
        assert_eq!(error.kind(), IoErrorKind::Limit);
    }

    // The defaults admit the whole well-formed file.
    assert_eq!(
        Archive::open_file(&path)
            .unwrap()
            .load_all(&LoadContext::new(&runtime))
            .unwrap()
            .len(),
        3
    );

    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    let mut archive = Archive::open_file(&path).unwrap();
    let error = archive.load_all(&LoadContext::new(&runtime)).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::Integrity);
}

#[test]
fn requires_grad_is_restored_on_a_new_leaf_unless_the_context_opts_out() {
    let runtime = default_runtime().unwrap();
    let context = context_for(&runtime);

    let source = Tensor::from_slice(&[1.0f32, 2.0])
        .unwrap()
        .requires_grad(true)
        .unwrap();
    let text = source.to_json().unwrap();
    let loaded = Tensor::from_json(&text, &context).unwrap();
    assert!(loaded.tracks_grad() && loaded.is_leaf() && loaded.grad().is_none());

    loaded.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(values(&loaded.grad().unwrap()), [2.0, 4.0]);
    assert!(
        source.grad().is_none(),
        "the original leaf is not connected to the new one"
    );

    let plain = Tensor::from_json(&text, &context.with_restore_requires_grad(false)).unwrap();
    let error = plain
        .square()
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .err()
        .unwrap();
    assert_eq!(
        error.kind(),
        ErrorKind::Gradient,
        "the opt-out loads plain data"
    );

    let leaf = plain.requires_grad(true).unwrap();
    leaf.square().unwrap().sum().unwrap().backward().unwrap();
    assert_eq!(values(&leaf.grad().unwrap()), [2.0, 4.0]);
}
