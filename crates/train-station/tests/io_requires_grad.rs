#![cfg(feature = "io")]

//! `requires_grad` persistence: saving records it, loading restores it on a fresh leaf unless
//! the context opts out, files without it load as plain data, and a flag on a dtype that cannot
//! require gradients is malformed.
mod binary_support;

use std::io::Cursor;
use std::path::PathBuf;

use train_station::io::{
    Archive, ArchiveOptions, ArchiveProfile, IoErrorKind, JsonFormat, JsonOptions, Limits,
    LoadContext, TensorIo, write_archive,
};
use train_station::{BuiltinCpuProvider, C128, GradientSupport, Runtime, Tensor, default_runtime};

use binary_support::{archive, fixture, padded_registry, padded_runtime, requires_grad_fixture};

fn json_fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/v1")
        .join(format!("{name}.json"));
    std::fs::read_to_string(path).unwrap()
}

/// A hand-written document for `[0.5, -2.5]` saved while it required gradients. It is not under
/// `fixtures/v1/`, whose file set the frozen serde-era golden corpus enumerates.
const REQUIRES_GRAD_DOCUMENT: &str = r#"{"format":"train-station.tensor","version":1,"dtype":"f32","shape":[2],"encoding":"values","requires_grad":true,"data":[0.5,-2.5]}"#;

fn trainable(values: &[f32]) -> Tensor {
    Tensor::from_slice(values)
        .unwrap()
        .requires_grad(true)
        .unwrap()
}

/// A fresh leaf: it requires gradients, has no gradient yet, and backward reaches it alone.
fn assert_fresh_leaf(loaded: &Tensor, source: &Tensor) {
    assert!(loaded.tracks_grad() && loaded.is_leaf());
    assert!(loaded.grad().is_none());

    loaded.square().unwrap().sum().unwrap().backward().unwrap();
    let expected: Vec<f32> = loaded
        .to_vec::<f32>()
        .unwrap()
        .iter()
        .map(|value| 2.0 * value)
        .collect();
    assert_eq!(loaded.grad().unwrap().to_vec::<f32>().unwrap(), expected);
    assert!(source.grad().is_none(), "the saved tensor is not connected");
}

fn header(bytes: &[u8]) -> String {
    let length = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    String::from_utf8(bytes[8..8 + length].to_vec()).unwrap()
}

#[test]
fn json_round_trip_restores_requires_grad_on_a_fresh_leaf() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let source = trainable(&[0.5, -2.5]);

    assert_eq!(source.to_json().unwrap(), REQUIRES_GRAD_DOCUMENT);

    for format in [JsonFormat::Compact, JsonFormat::Pretty] {
        let text = source
            .to_json_with(&JsonOptions::default().with_format(format))
            .unwrap();
        let loaded = Tensor::from_json(&text, &context).unwrap();
        assert_eq!(loaded.to_vec::<f32>().unwrap(), [0.5, -2.5]);
        assert_fresh_leaf(&loaded, &source);
    }

    let loaded = Tensor::from_json(REQUIRES_GRAD_DOCUMENT, &context).unwrap();
    assert!(loaded.tracks_grad());
}

#[test]
fn plain_tensors_write_no_flag_and_keep_their_bytes() {
    let plain = Tensor::from_slice(&[0.5f32, -2.5]).unwrap();
    let text = plain.to_json().unwrap();
    assert!(!text.contains("requires_grad"));
    assert_eq!(
        text,
        REQUIRES_GRAD_DOCUMENT.replace(r#""requires_grad":true,"#, "")
    );

    let bytes = plain.to_binary(&ArchiveOptions::default()).unwrap();
    assert!(!header(&bytes).contains("requires_grad"));

    let detached = trainable(&[0.5, -2.5]).detach();
    assert_eq!(detached.to_json().unwrap(), text);
    assert_eq!(
        detached.to_binary(&ArchiveOptions::default()).unwrap(),
        bytes
    );
}

#[test]
fn a_recorded_output_saves_as_a_leaf_that_requires_grad() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let weight = trainable(&[1.0, 2.0, 3.0]);
    let scaled = weight.mul_scalar(2.0f32).unwrap();
    assert!(!scaled.is_leaf());

    let from_json = Tensor::from_json(&scaled.to_json().unwrap(), &context).unwrap();
    let bytes = scaled.to_binary(&ArchiveOptions::default()).unwrap();
    let from_binary = Tensor::from_binary(&bytes, &context).unwrap();

    for loaded in [from_json, from_binary] {
        assert_eq!(loaded.to_vec::<f32>().unwrap(), [2.0, 4.0, 6.0]);
        assert_fresh_leaf(&loaded, &weight);
    }
}

#[test]
fn the_context_opt_out_loads_plain_data_that_can_be_marked_later() {
    let runtime = default_runtime().unwrap();
    let plain = LoadContext::new(&runtime).with_restore_requires_grad(false);
    assert!(LoadContext::new(&runtime).restores_requires_grad());
    assert!(!plain.restores_requires_grad());

    let source = trainable(&[1.0, -1.0]);
    let from_json = Tensor::from_json(&source.to_json().unwrap(), &plain).unwrap();
    let bytes = source.to_binary(&ArchiveOptions::default()).unwrap();
    let from_binary = Tensor::from_binary(&bytes, &plain).unwrap();

    for loaded in [from_json, from_binary] {
        assert!(!loaded.tracks_grad());
        let leaf = loaded.requires_grad(true).unwrap();
        assert_fresh_leaf(&leaf, &source);
    }

    // The other direction: a restored leaf can be cleared.
    let restored = Tensor::from_binary(&bytes, &LoadContext::new(&runtime)).unwrap();
    assert!(!restored.requires_grad(false).unwrap().tracks_grad());
}

#[test]
fn binary_single_tensor_records_the_flag_in_either_profile() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let source = trainable(&[0.5, -2.5]);

    for profile in [ArchiveProfile::TrainStationV1, ArchiveProfile::Portable] {
        let bytes = source
            .to_binary(&ArchiveOptions::default().with_profile(profile))
            .unwrap();
        assert!(
            header(&bytes).contains(r#""train_station.requires_grad":"[\"tensor\"]""#),
            "{profile:?}"
        );

        let archive = Archive::open(Cursor::new(bytes.clone()), Limits::default()).unwrap();
        assert_eq!(archive.metadata().profile(), profile);
        assert!(archive.entries()[0].requires_grad());

        let loaded = Tensor::from_binary(&bytes, &context).unwrap();
        assert_fresh_leaf(&loaded, &source);
    }
}

#[test]
fn archives_keep_per_entry_flags_for_selected_and_all_loads() {
    let runtime = default_runtime().unwrap();
    let weight = trainable(&[1.0, 2.0]);
    let bias = trainable(&[0.5]);
    let running_mean = Tensor::from_slice(&[3.0f32]).unwrap();
    let step = Tensor::from_slice(&[7i64]).unwrap();
    let complex = Tensor::from_slice(&[C128::new(1.0, -1.0)])
        .unwrap()
        .requires_grad(true)
        .unwrap();

    let mut bytes = Vec::new();
    write_archive(
        &mut bytes,
        &[
            ("weight", &weight),
            ("bias", &bias),
            ("running_mean", &running_mean),
            ("step", &step),
            ("complex", &complex),
        ],
        &ArchiveOptions::default().with_digests(true),
    )
    .unwrap();
    assert!(header(&bytes).contains(r#""[\"bias\",\"complex\",\"weight\"]""#));

    let mut archive = Archive::open(Cursor::new(bytes), Limits::default()).unwrap();
    let flags: Vec<(String, bool)> = archive
        .entries()
        .iter()
        .map(|entry| (entry.name().to_owned(), entry.requires_grad()))
        .collect();
    let flag = |name: &str| flags.iter().any(|entry| entry == &(name.to_owned(), true));
    assert!(flag("weight") && flag("bias") && flag("complex"));
    assert!(!flag("running_mean") && !flag("step"));

    let context = LoadContext::new(&runtime);
    let selected = archive.load(&["step", "bias"], &context).unwrap();
    assert!(!selected[0].1.tracks_grad());
    assert_fresh_leaf(&selected[1].1, &bias);

    for (name, tensor) in archive.load_all(&context).unwrap() {
        assert_eq!(tensor.tracks_grad(), flag(&name), "{name}");
        assert!(tensor.is_leaf() && tensor.grad().is_none(), "{name}");
    }

    let plain = context.with_restore_requires_grad(false);
    for (name, tensor) in archive.load_all(&plain).unwrap() {
        assert!(!tensor.tracks_grad(), "{name}");
    }
}

#[test]
fn files_without_the_flag_load_as_plain_data() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    for name in ["f32", "c128", "metadata"] {
        let loaded = Tensor::from_json(&json_fixture(name), &context).unwrap();
        assert!(!loaded.tracks_grad(), "{name}");
    }

    for name in ["portable-all", "v1-all", "v1-digests"] {
        let bytes = fixture(&format!("{name}.safetensors"));
        let mut archive = Archive::open(Cursor::new(bytes), Limits::default()).unwrap();
        assert!(archive.entries().iter().all(|entry| !entry.requires_grad()));
        let loaded = archive.load_all(&context).unwrap();
        assert!(loaded.iter().all(|(_, tensor)| !tensor.tracks_grad()));
    }
}

#[test]
fn independent_fixtures_with_the_flag_load_trainable() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    for (name, profile, flagged) in [
        (
            "v1-requires-grad",
            ArchiveProfile::TrainStationV1,
            &["c128", "f32", "scalar"][..],
        ),
        (
            "portable-requires-grad",
            ArchiveProfile::Portable,
            &["bf16", "f32"][..],
        ),
    ] {
        let bytes = requires_grad_fixture(&format!("{name}.safetensors"));
        let mut archive = Archive::open(Cursor::new(bytes), Limits::default()).unwrap();
        assert_eq!(archive.metadata().profile(), profile, "{name}");

        for (entry_name, tensor) in archive.load_all(&context).unwrap() {
            let expected = flagged.contains(&entry_name.as_str());
            assert_eq!(tensor.tracks_grad(), expected, "{name}/{entry_name}");
            assert_eq!(
                archive.entry(&entry_name).unwrap().requires_grad(),
                expected
            );
        }
    }
}

#[test]
fn json_flag_values_and_dtypes_are_validated() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let document = |dtype: &str, data: &str, flag: &str| {
        format!(
            r#"{{"format":"train-station.tensor","version":1,"dtype":"{dtype}","shape":[1],"encoding":"values"{flag},"data":[{data}]}}"#
        )
    };

    for flag in [
        r#","requires_grad":"true""#,
        r#","requires_grad":1"#,
        r#","requires_grad":null"#,
        r#","requires_grad":[true]"#,
        r#","requires_grad":true,"requires_grad":true"#,
        r#","requires_grad":false,"requires_grad":true"#,
    ] {
        let error = Tensor::from_json(&document("f32", "1.5", flag), &context).unwrap_err();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{flag}");
    }

    for (dtype, data) in [
        ("i32", "1"),
        ("bool", "true"),
        ("u8", "1"),
        ("i128", "\"1\""),
    ] {
        let flagged = document(dtype, data, r#","requires_grad":true"#);
        let error = Tensor::from_json(&flagged, &context).unwrap_err();
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{dtype}");

        // An explicit false states the default and is valid for every dtype.
        let cleared = document(dtype, data, r#","requires_grad":false"#);
        assert!(!Tensor::from_json(&cleared, &context).unwrap().tracks_grad());
    }

    for dtype in ["f16", "bf16", "f64"] {
        let flagged = document(dtype, "\"bits:3c00\"", r#","requires_grad":true"#);
        let flagged = if dtype == "f64" {
            flagged.replace("\"bits:3c00\"", "1.0")
        } else {
            flagged
        };
        assert!(
            Tensor::from_json(&flagged, &context).unwrap().tracks_grad(),
            "{dtype}"
        );
    }

    // A custom dtype that is not floating cannot carry the flag either.
    let runtime = padded_runtime();
    let registry = padded_registry();
    let custom = LoadContext::new(&runtime).with_registry(&registry);
    let text = json_fixture("custom-hex").replacen(
        r#""encoding":"hex","#,
        r#""encoding":"hex","requires_grad":true,"#,
        1,
    );
    assert!(text.contains("requires_grad"));
    let error = Tensor::from_json(&text, &custom).unwrap_err();
    assert_eq!(error.kind(), IoErrorKind::MalformedData);
}

/// A portable two-entry archive (`f` F32, `i` I32) with the given `requires_grad` text.
fn flagged_archive(requires_grad: &str) -> Vec<u8> {
    let header = format!(
        r#"{{"__metadata__":{{"train_station.requires_grad":{requires_grad}}},"f":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}},"i":{{"dtype":"I32","shape":[1],"data_offsets":[4,8]}}}}"#
    );
    archive(&header, &[0, 0, 128, 63, 1, 0, 0, 0])
}

#[test]
fn binary_flag_declarations_are_validated_at_open() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);

    let mut accepted = Archive::open(
        Cursor::new(flagged_archive(r#""[\"f\"]""#)),
        Limits::default(),
    )
    .unwrap();
    let loaded = accepted.load_all(&context).unwrap();
    assert!(loaded[0].1.tracks_grad() && !loaded[1].1.tracks_grad());
    assert!(
        Archive::open(Cursor::new(flagged_archive(r#""[]""#)), Limits::default())
            .unwrap()
            .entries()
            .iter()
            .all(|entry| !entry.requires_grad())
    );

    for (label, text) in [
        ("boolean text", r#""true""#),
        ("object", r#""{\"f\":true}""#),
        ("number element", r#""[1]""#),
        ("not JSON", r#""[f]""#),
        ("trailing content", r#""[\"f\"] x""#),
        ("repeated name", r#""[\"f\",\"f\"]""#),
        ("unknown name", r#""[\"g\"]""#),
        ("integer entry", r#""[\"i\"]""#),
    ] {
        let error = Archive::open(Cursor::new(flagged_archive(text)), Limits::default())
            .err()
            .unwrap_or_else(|| panic!("accepted {label}"));
        assert_eq!(error.kind(), IoErrorKind::MalformedData, "{label}");
    }

    // Header-level grammar: the declaration is a string like every metadata value.
    let error = Archive::open(Cursor::new(flagged_archive("[\"f\"]")), Limits::default())
        .err()
        .unwrap();
    assert_eq!(error.kind(), IoErrorKind::MalformedData);
}

#[test]
fn a_flag_on_a_custom_integer_like_dtype_fails_when_selected() {
    let runtime = padded_runtime();
    let registry = padded_registry();
    let context = LoadContext::new(&runtime).with_registry(&registry);

    let bytes = fixture("v1-custom.safetensors");
    let text = header(&bytes);
    let flagged = text.trim_end().replacen(
        r#""train_station.manifest""#,
        r#""train_station.requires_grad":"[\"point\"]","train_station.manifest""#,
        1,
    );
    assert_ne!(flagged, text.trim_end());
    let payload = &bytes[8 + text.len()..];

    // The header alone cannot tell whether a custom dtype is floating, so opening succeeds.
    let mut archive =
        Archive::open(Cursor::new(archive(&flagged, payload)), Limits::default()).unwrap();
    assert!(archive.entry("point").unwrap().requires_grad());
    let error = archive.load_all(&context).unwrap_err();
    assert_eq!(error.kind(), IoErrorKind::MalformedData);
}

#[test]
fn a_gradient_free_catalog_refuses_to_restore_unless_the_context_opts_out() {
    let restricted = Runtime::builder()
        .selective(GradientSupport::None)
        .install(BuiltinCpuProvider)
        .unwrap()
        .build()
        .unwrap();
    let source = trainable(&[1.0, 2.0]);
    let text = source.to_json().unwrap();
    let bytes = source.to_binary(&ArchiveOptions::default()).unwrap();

    let context = LoadContext::new(&restricted);
    let json_error = Tensor::from_json(&text, &context).unwrap_err();
    let binary_error = Tensor::from_binary(&bytes, &context).unwrap_err();
    assert_eq!(json_error.kind(), IoErrorKind::Tensor);
    assert_eq!(binary_error.kind(), IoErrorKind::Tensor);

    let plain = context.with_restore_requires_grad(false);
    let loaded = Tensor::from_binary(&bytes, &plain).unwrap();
    assert!(!loaded.tracks_grad());
    assert_eq!(
        Tensor::from_json(&text, &plain)
            .unwrap()
            .to_vec::<f32>()
            .unwrap(),
        [1.0, 2.0]
    );
}
