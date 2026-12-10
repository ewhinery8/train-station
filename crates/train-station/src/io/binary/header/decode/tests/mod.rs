use std::io::Cursor;

use crate::io::binary::header::decode::{parse, root};
use crate::io::json::lexer::Lexer;
use crate::io::{IoErrorKind, Limits, LimitsSpec};

fn stopped_at(prefix: &str, tail: &str, spec: LimitsSpec) {
    let limits = Limits::try_new(LimitsSpec {
        chunk_bytes: 1,
        ..spec
    })
    .unwrap();

    let text = format!("{prefix}{tail}");
    let mut reader = Cursor::new(text.as_bytes());
    let mut lexer = Lexer::new(&mut reader, limits);

    assert_eq!(
        root(&mut lexer, &limits).err().unwrap().kind(),
        IoErrorKind::Limit
    );

    drop(lexer);
    assert!(reader.position() <= prefix.len() as u64 + 1);
}

#[test]
fn stops_before_decoding_an_excess_row_value() {
    stopped_at(
        r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"b""#,
        ":not a tensor}",
        LimitsSpec {
            entries: 1,
            ..LimitsSpec::default()
        },
    );
}

#[test]
fn stops_before_decoding_an_excess_axis() {
    stopped_at(
        r#"{"a":{"shape":[1,"#,
        "2,this must not be decoded]}}",
        LimitsSpec {
            rank: 1,
            ..LimitsSpec::default()
        },
    );
    stopped_at(
        r#"{"a":{"shape":["#,
        "1]}}",
        LimitsSpec {
            rank: 0,
            ..LimitsSpec::default()
        },
    );
}

#[test]
fn stops_at_an_excess_decoded_name_before_its_value() {
    for prefix in [
        r#"{"ab""#,
        r#"{"é""#,
        r#"{"\u00e9""#,
        r#"{"__metadata__":{"ab""#,
    ] {
        stopped_at(
            prefix,
            ":this must not be decoded}",
            LimitsSpec {
                name_bytes: 1,
                ..LimitsSpec::default()
            },
        );
    }
}

#[test]
fn accepts_exact_and_zero_header_limits() {
    let limits = Limits::try_new(LimitsSpec {
        entries: 1,
        rank: 1,
        name_bytes: 2,
        ..LimitsSpec::default()
    })
    .unwrap();

    for name in ["ab", "é", r"\u00e9"] {
        let text = format!(
            r#"{{"{name}":{{"dtype":"U8","shape":[1],"data_offsets":[0,1]}},"__metadata__":{{"k":"v"}}}}"#
        );
        let header = parse(text.as_bytes(), &limits).unwrap();

        assert_eq!(header.tensors.len(), 1);
        assert_eq!(header.tensors[0].name.len(), 2);
        assert_eq!(header.tensors[0].shape, [1]);
    }

    let limits = Limits::try_new(LimitsSpec {
        entries: 0,
        rank: 0,
        name_bytes: 0,
        ..LimitsSpec::default()
    })
    .unwrap();

    assert!(parse(b"{}", &limits).unwrap().tensors.is_empty());
    assert!(
        parse(br#"{"__metadata__":{}}"#, &limits)
            .unwrap()
            .tensors
            .is_empty()
    );

    let scalar_limits = Limits::try_new(LimitsSpec {
        entries: 1,
        ..limits.spec()
    })
    .unwrap();

    assert!(
        parse(
            br#"{"":{"dtype":"U8","shape":[],"data_offsets":[0,1]}}"#,
            &scalar_limits,
        )
        .is_ok()
    );
}
