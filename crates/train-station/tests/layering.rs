//! Keep optional modules on the same public boundary as downstream crates.
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

// Tokenize without interpreting strings or comments as Rust paths or attributes.
fn tokens(source: &str) -> Vec<&str> {
    let bytes = source.as_bytes();
    let mut output = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        let start = offset;

        if bytes[offset].is_ascii_whitespace() {
            offset += 1;
            continue;
        }

        if source[offset..].starts_with("//") {
            offset += source[offset..].find('\n').unwrap_or(bytes.len() - offset);
            continue;
        }

        if source[offset..].starts_with("/*") {
            offset += 2;
            let mut depth = 1;
            while depth != 0 {
                assert!(offset < bytes.len(), "unterminated comment");
                if source[offset..].starts_with("/*") {
                    depth += 1;
                    offset += 2;
                } else if source[offset..].starts_with("*/") {
                    depth -= 1;
                    offset += 2;
                } else {
                    offset += source[offset..].chars().next().unwrap().len_utf8();
                }
            }
            continue;
        }

        let raw_start = offset
            + usize::from(source[offset..].starts_with("br") || source[offset..].starts_with("cr"));
        let hashes = if bytes[raw_start] == b'r' {
            bytes[raw_start + 1..]
                .iter()
                .take_while(|&&byte| byte == b'#')
                .count()
        } else {
            0
        };

        if bytes[raw_start] == b'r' && bytes.get(raw_start + hashes + 1) == Some(&b'"') {
            let terminator = format!("\"{}", "#".repeat(hashes));
            offset = raw_start + hashes + 2;
            offset +=
                source[offset..].find(&terminator).expect("raw string end") + terminator.len();
        } else if bytes[offset] == b'"'
            || (bytes[offset] == b'\''
                && (source[offset + 1..].starts_with('\\')
                    || source[offset + 1..].chars().nth(1) == Some('\'')))
        {
            let quote = bytes[offset];
            offset += 1;

            while offset < bytes.len() {
                let byte = bytes[offset];
                offset += 1;
                if byte == quote {
                    break;
                }
                if byte == b'\\' {
                    offset += 1;
                }
            }
        } else if bytes[offset].is_ascii_alphanumeric() || bytes[offset] == b'_' {
            offset += 1;
            while bytes
                .get(offset)
                .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
            {
                offset += 1;
            }
        } else {
            offset += source[offset..].chars().next().unwrap().len_utf8();
        }

        output.push(&source[start..offset]);
    }

    output
}

fn group_end(tokens: &[&str], start: usize) -> usize {
    let closing = match tokens[start] {
        "(" => ")",
        "[" => "]",
        "{" => "}",
        _ => panic!("expected opening delimiter"),
    };

    let mut depth = 1;

    for (index, token) in tokens.iter().enumerate().skip(start + 1) {
        if *token == tokens[start] {
            depth += 1;
        } else if *token == closing {
            depth -= 1;
            if depth == 0 {
                return index;
            }
        }
    }

    panic!("unclosed delimiter")
}

fn branches<'a, 'b>(tokens: &'a [&'b str]) -> Vec<&'a [&'b str]> {
    let mut output = Vec::new();
    let mut start = 0;
    let mut index = 0;

    while index < tokens.len() {
        match tokens[index] {
            "(" | "[" | "{" => index = group_end(tokens, index),
            "," => {
                if start < index {
                    output.push(&tokens[start..index]);
                }
                start = index + 1;
            }
            _ => {}
        }

        index += 1;
    }

    if start < tokens.len() {
        output.push(&tokens[start..]);
    }

    output
}

fn use_exports(tokens: &[&str], parent: Option<&str>) -> Vec<String> {
    let mut names = Vec::new();

    for branch in branches(tokens) {
        assert!(
            !branch.contains(&"*"),
            "root exports must name their public items"
        );
        if let Some(opening) = branch.iter().position(|token| *token == "{") {
            let parent = opening.checked_sub(3).map(|index| branch[index]).or(parent);
            let closing = group_end(branch, opening);
            names.extend(use_exports(&branch[opening + 1..closing], parent));
        } else {
            let name = branch.last().unwrap();
            names.push(if *name == "self" {
                parent.expect("self import needs a parent").to_string()
            } else {
                name.to_string()
            });
        }
    }

    names
}

fn root_public_names(source: &str) -> BTreeSet<String> {
    let tokens = tokens(source);
    let mut names = BTreeSet::new();
    let mut index = 0;

    while index < tokens.len() {
        if tokens[index] == "pub" {
            match tokens.get(index + 1).copied() {
                Some("use") => {
                    let end = index
                        + tokens[index..]
                            .iter()
                            .position(|token| *token == ";")
                            .unwrap();
                    names.extend(use_exports(&tokens[index + 2..end], None));
                    index = end;
                }
                Some(
                    "mod" | "struct" | "enum" | "trait" | "type" | "fn" | "const" | "static"
                    | "union",
                ) => {
                    names.insert(tokens[index + 2].to_string());
                }
                Some("(") => {} // Restricted visibility is not downstream-public.
                _ => panic!("unsupported public root declaration"),
            }
        }

        if matches!(tokens[index], "(" | "[" | "{") {
            index = group_end(&tokens, index);
        }

        index += 1;
    }

    assert!(!names.is_empty(), "root public API must not be empty");
    names
}

fn path_roots<'a>(tokens: &[&'a str]) -> Vec<&'a str> {
    if tokens[0] != "{" {
        return vec![tokens[0]];
    }

    let closing = group_end(tokens, 0);
    branches(&tokens[1..closing])
        .into_iter()
        .flat_map(path_roots)
        .collect()
}

fn check_paths(source: &str, own_module: &str, public: &BTreeSet<String>) -> Result<(), String> {
    let tokens = tokens(source);

    for (index, window) in tokens.windows(3).enumerate() {
        if window != ["crate", ":", ":"] {
            continue;
        }
        for name in path_roots(&tokens[index + 3..]) {
            if name != own_module && !public.contains(name) {
                return Err(format!("{own_module} reaches non-public crate::{name}"));
            }
        }
    }

    Ok(())
}

fn feature(name: &str) -> u8 {
    match name {
        "io" | "\"io\"" => 1,
        "cuda" | "\"cuda\"" => 2,
        _ => 0,
    }
}

// Only positive requirements prove a gate. In particular, `any` intersects the
// requirements of its alternatives; `not` and cfg_attr cannot prove one.
fn required_features(predicate: &[&str]) -> u8 {
    match predicate {
        ["feature", "=", name] => feature(name),
        [operator @ ("all" | "any"), "(", rest @ .., ")"] => {
            let initial = if *operator == "all" { 0 } else { 3 };
            branches(rest).into_iter().fold(initial, |required, part| {
                if *operator == "all" {
                    required | required_features(part)
                } else {
                    required & required_features(part)
                }
            })
        }
        _ => 0,
    }
}

fn check_feature_gates(tokens: &[&str], inherited: u8) -> Result<(), String> {
    let mut scope = inherited;
    let mut active = inherited;
    let mut index = 0;

    while index < tokens.len() {
        if tokens[index] == "#" {
            let inner = tokens.get(index + 1) == Some(&"!");
            let opening = index + 1 + usize::from(inner);
            if tokens.get(opening) == Some(&"[") {
                let closing = group_end(tokens, opening);
                let attribute = &tokens[opening + 1..closing];
                if let ["cfg", "(", predicate @ .., ")"] = attribute {
                    let required = required_features(predicate);
                    active |= required;
                    if inner {
                        scope |= required;
                    }
                }
                index = closing + 1;
                continue;
            }
        }

        let names = if tokens[index..].starts_with(&["crate", ":", ":"]) {
            path_roots(&tokens[index + 3..])
        } else if tokens[index] == "mod" {
            vec![tokens[index + 1]]
        } else {
            Vec::new()
        };

        for name in names {
            let required = feature(name);
            if active & required != required {
                return Err(format!("{name} needs #[cfg(feature = {name:?})]"));
            }
        }

        match tokens[index] {
            "(" | "[" | "{" => {
                let closing = group_end(tokens, index);
                check_feature_gates(&tokens[index + 1..closing], active)?;
                if tokens[index] == "{" {
                    active = scope;
                }
                index = closing;
            }
            ";" | "," => active = scope,
            _ => {}
        }

        index += 1;
    }

    Ok(())
}

fn rust_files(directory: &Path) -> Vec<PathBuf> {
    let mut directories = vec![directory.to_path_buf()];
    let mut files = Vec::new();

    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();

            if entry.file_type().unwrap().is_dir() {
                directories.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }

    files.sort();
    files
}

#[test]
fn optional_modules_use_only_the_root_public_api() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let root = fs::read_to_string(source.join("lib.rs")).unwrap();
    let public = root_public_names(&root);

    for module in ["io", "cuda"] {
        let files = rust_files(&source.join(module));
        assert!(!files.is_empty(), "{module} must have source files");

        for path in files {
            let contents = fs::read_to_string(&path).unwrap();
            check_paths(&contents, module, &public)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        }
    }
}

#[test]
fn optional_module_references_require_their_feature() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for path in rust_files(&source) {
        if path.starts_with(source.join("io")) || path.starts_with(source.join("cuda")) {
            continue;
        }

        let contents = fs::read_to_string(&path).unwrap();
        check_feature_gates(&tokens(&contents), 0)
            .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    }
}

#[test]
fn root_exports_include_aliases_and_exclude_restricted_and_nested_items() {
    let public = root_public_names(
        "pub mod operation; pub struct Tensor; pub(crate) mod memory;
         pub use private::{Original as Renamed, nested::{Value, self as module}};
         pub use private::single; pub(in crate::memory) use private::Hidden;
         mod nested { pub struct Hidden; }",
    );
    assert_eq!(
        public,
        [
            "operation",
            "Tensor",
            "Renamed",
            "Value",
            "module",
            "single"
        ]
        .map(String::from)
        .into_iter()
        .collect()
    );
}

#[test]
fn private_paths_are_rejected_in_direct_grouped_and_expression_positions() {
    let public = root_public_names("pub struct Tensor; pub mod operation; pub(crate) mod memory;");

    for fixture in [
        "use crate::memory::pool::X;",
        "use crate::{Tensor, memory::pool::X as Alias};",
        "fn value() { crate::memory::pool::new(); }",
        "use crate::*;",
    ] {
        assert!(check_paths(fixture, "io", &public).is_err(), "{fixture}");
    }

    check_paths(
        "use crate::{Tensor, operation::Operation, io::private::X};",
        "io",
        &public,
    )
    .unwrap();
}

#[test]
fn feature_gates_cover_items_scopes_and_grouped_imports() {
    for fixture in [
        "#[cfg(feature = \"cuda\")] pub mod cuda;",
        "#[cfg(all(test, feature = \"cuda\"))] fn run() { crate::cuda::run(); }",
        "#[cfg(feature = \"io\")] mod nested { use crate::{io::Archive, Tensor}; }",
        "#![cfg(feature = \"io\")] use crate::io::Archive; fn run() { crate::io::run(); }",
        "#[cfg(any(all(test, feature = \"io\"), feature = \"io\"))] mod io;",
    ] {
        check_feature_gates(&tokens(fixture), 0).unwrap();
    }
}

#[test]
fn missing_negated_disjunctive_and_leaked_gates_are_rejected() {
    for fixture in [
        "mod cuda;",
        "use crate::io::Archive;",
        "use crate::{Tensor, cuda::Artifact};",
        "#[cfg(not(feature = \"cuda\"))] mod cuda;",
        "#[cfg(any(test, feature = \"cuda\"))] mod cuda;",
        "#[cfg_attr(docsrs, doc(cfg(feature = \"cuda\")))] mod cuda;",
        "#[cfg(feature = \"io\")] mod cuda;",
        "#[cfg(feature = \"cuda\")] fn fine() {} mod cuda;",
        "#[cfg(feature = \"cuda\")] use crate::cuda::Artifact; mod cuda;",
        "fn run(#[cfg(feature = \"cuda\")] yes: crate::cuda::Artifact, no: crate::cuda::Artifact) {}",
    ] {
        assert!(
            check_feature_gates(&tokens(fixture), 0).is_err(),
            "{fixture}"
        );
    }
}

#[test]
fn comments_strings_and_characters_do_not_create_paths_or_gates() {
    let fixture = r####"
        // mod cuda; use crate::memory::X;
        /* nested /* crate::io::X */ comment */
        let text = "mod cuda; crate::memory::X;";
        let raw = r###"#[cfg(feature = "cuda")] mod cuda; crate::memory::X;"###;
        let bytes = br#"crate::io::X"#;
        let character = '}'; let escaped = '\'';
        fn borrow<'a>(value: &'a str) -> &'a str { value }
    "####;

    let public = root_public_names("pub struct Tensor;");
    check_paths(fixture, "io", &public).unwrap();
    check_feature_gates(&tokens(fixture), 0).unwrap();

    let ungated = format!("{fixture} mod cuda;");
    assert!(check_feature_gates(&tokens(&ungated), 0).is_err());
}
