//! Workspace policy gate; no Cargo subprocess, TOML crate, or host utility is needed.
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

fn root() -> &'static Path {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest.ancestors().nth(2).unwrap()
}

fn read(path: impl AsRef<Path>) -> String {
    fs::read_to_string(path).unwrap()
}

fn rejects(result: Result<(), String>, package: &str) {
    let error = result.unwrap_err();
    assert!(error.contains(package), "{error}");
}

#[derive(Debug, Default)]
struct Table<'a> {
    name: Vec<&'a str>,
    entries: Vec<(Vec<&'a str>, Vec<&'a str>)>,
}

fn tokens(source: &str, rust: bool) -> Vec<&str> {
    let bytes = source.as_bytes();
    let mut output = Vec::new();
    let mut offset = 0;

    while offset < bytes.len() {
        let start = offset;
        let byte = bytes[offset];

        if byte.is_ascii_whitespace() && (rust || byte != b'\n') {
            offset += 1;
            continue;
        }

        if (!rust && byte == b'#') || (rust && source[offset..].starts_with("//")) {
            offset += source[offset..].find('\n').unwrap_or(bytes.len() - offset);
            continue;
        }

        if rust && source[offset..].starts_with("/*") {
            offset += 2;
            let mut depth = 1;

            while depth > 0 {
                let remaining = &source[offset..];
                let opening = remaining.find("/*").unwrap_or(remaining.len());
                let closing = remaining.find("*/").expect("unterminated block comment");

                if opening < closing {
                    depth += 1;
                    offset += opening + 2;
                } else {
                    depth -= 1;
                    offset += closing + 2;
                }
            }

            continue;
        }

        let raw_start = offset + usize::from(rust && source[offset..].starts_with("br"));
        let hashes = if rust && bytes[raw_start] == b'r' {
            bytes[raw_start + 1..]
                .iter()
                .take_while(|&&value| value == b'#')
                .count()
        } else {
            0
        };

        if rust && bytes[raw_start] == b'r' && bytes.get(raw_start + 1 + hashes) == Some(&b'"') {
            let end = format!("\"{}", "#".repeat(hashes));
            offset = raw_start + 2 + hashes;
            offset += source[offset..].find(&end).expect("raw string terminator") + end.len();
        } else if byte == b'"' || (byte == b'\'' && (!rust || is_character(&source[offset..]))) {
            offset += 1;

            while bytes[offset] != byte {
                offset += if bytes[offset] == b'\\' && (rust || byte == b'"') {
                    2
                } else {
                    1
                };
            }

            offset += 1;
        } else if byte.is_ascii_alphanumeric() || byte == b'_' || (!rust && byte == b'-') {
            offset += 1;

            while bytes.get(offset).is_some_and(|value| {
                value.is_ascii_alphanumeric() || *value == b'_' || (!rust && *value == b'-')
            }) {
                offset += 1;
            }
        } else {
            offset += source[offset..].chars().next().unwrap().len_utf8();
        }

        output.push(&source[start..offset]);
    }

    output
}

fn is_character(source: &str) -> bool {
    source[1..].starts_with('\\') || source[1..].chars().nth(1) == Some('\'')
}

fn text(token: &str) -> &str {
    let quote = token.as_bytes()[0];
    assert!(matches!(quote, b'"' | b'\'') && token.as_bytes().last() == Some(&quote));

    let value = &token[1..token.len() - 1];
    assert!(
        !value.contains(['\\', '\n', '\r']),
        "unsupported TOML string: {token}"
    );
    value
}

fn key(token: &str) -> &str {
    if token.starts_with(['"', '\'']) {
        text(token)
    } else {
        token
    }
}

fn names<'a>(tokens: &[&'a str]) -> Vec<&'a str> {
    tokens
        .iter()
        .copied()
        .filter(|part| !matches!(*part, "[" | "]" | "."))
        .map(key)
        .collect()
}

fn tables(source: &str) -> Vec<Table<'_>> {
    let mut output = vec![Table::default()];
    let mut statement = Vec::new();
    let mut depth = 0;

    for token in tokens(source, false).into_iter().chain(["\n"]) {
        if token == "\n" {
            if depth != 0 || statement.is_empty() {
                continue;
            }
            if statement[0] == "[" {
                output.push(Table {
                    name: names(&statement),
                    entries: Vec::new(),
                });
            } else {
                let equals = statement
                    .iter()
                    .position(|part| *part == "=")
                    .expect("TOML assignment");
                let name = names(&statement[..equals]);
                let entries = &mut output.last_mut().unwrap().entries;
                entries.push((name, statement[equals + 1..].to_vec()));
            }
            statement.clear();
        } else {
            match token {
                "[" | "{" => depth += 1,
                "]" | "}" => depth -= 1,
                _ => {}
            }
            statement.push(token);
        }
    }

    assert!(
        statement.is_empty() && depth == 0,
        "unfinished TOML statement"
    );

    output
}

fn field<'a>(table: &Table<'a>, name: &str) -> Option<&'a str> {
    let (_, value) = table.entries.iter().find(|(path, _)| path == &[name])?;
    assert_eq!(value.len(), 1, "expected scalar {name}");
    Some(text(value[0]))
}

fn table<'a, 'b>(document: &'b [Table<'a>], name: &str) -> &'b Table<'a> {
    document.iter().find(|table| table.name == [name]).unwrap()
}

fn members(root: &Path) -> BTreeMap<String, PathBuf> {
    let manifest = read(root.join("Cargo.toml"));
    let document = tables(&manifest);
    let workspace = table(&document, "workspace");

    let (_, paths) = workspace
        .entries
        .iter()
        .find(|(name, _)| name == &["members"])
        .unwrap();

    let mut output = BTreeMap::new();
    for token in paths
        .iter()
        .filter(|token| !matches!(**token, "[" | "]" | ","))
    {
        let path = text(token);

        assert!(
            !path.contains(['*', '?']),
            "expand workspace globs in this policy gate first"
        );

        let directory = root.join(path).canonicalize().unwrap();
        let manifest = read(directory.join("Cargo.toml"));
        let document = tables(&manifest);
        let package = table(&document, "package");

        output.insert(field(package, "name").unwrap().to_string(), directory);
    }
    assert!(!output.is_empty());
    output
}

fn check_lock(source: &str, members: &BTreeMap<String, PathBuf>) -> Result<(), String> {
    for table in tables(source)
        .iter()
        .filter(|table| table.name == ["package"])
    {
        let name = field(table, "name").ok_or("lockfile package without name")?;

        if table.entries.iter().any(|(key, _)| key == &["source"]) {
            return Err(format!("{name}: Cargo.lock package has a source"));
        }

        if !members.contains_key(name) {
            return Err(format!("{name}: lockfile package outside workspace"));
        }
    }

    Ok(())
}

fn is_dependency_table(name: &str) -> bool {
    ["dependencies", "dev-dependencies", "build-dependencies"].contains(&name)
}

fn check_manifest(
    source: &str,
    directory: &Path,
    members: &BTreeMap<String, PathBuf>,
) -> Result<(), String> {
    let mut dependencies = BTreeMap::<Vec<&str>, BTreeMap<&str, &str>>::new();

    for table in tables(source) {
        if let Some(position) = table.name.iter().position(|part| is_dependency_table(part))
            && table.name.len() == position + 2
        {
            dependencies.entry(table.name.clone()).or_default();
        }

        for (name, value) in table.entries {
            let path: Vec<_> = table.name.iter().copied().chain(name).collect();
            let Some(position) = path.iter().position(|part| is_dependency_table(part)) else {
                continue;
            };

            let tail = &path[position + 1..];
            let &name = tail.first().ok_or("dependency table without a name")?;

            let attributes = dependencies
                .entry(path[..position + 2].to_vec())
                .or_default();

            if tail.len() == 2 {
                if value.len() == 1 {
                    attributes.insert(tail[1], value[0]);
                }
            } else if tail.len() == 1 && value.first() == Some(&"{") && value.last() == Some(&"}") {
                let mut depth = 0;
                for (index, token) in value.iter().enumerate() {
                    match *token {
                        "{" | "[" => depth += 1,
                        "}" | "]" => depth -= 1,
                        _ => {}
                    }
                    if depth == 1 && value.get(index + 1) == Some(&"=") {
                        attributes.insert(key(token), value[index + 2]);
                    }
                }
            } else {
                return Err(format!("{name}: dependency must declare a workspace path"));
            }
        }
    }

    for (path, attributes) in dependencies {
        let name = *path.last().unwrap();

        if ["git", "registry", "registry-index"]
            .iter()
            .any(|key| attributes.contains_key(key))
        {
            return Err(format!("{name}: third-party dependency source"));
        }

        let path = attributes
            .get("path")
            .ok_or_else(|| format!("{name}: dependency has no path"))?;
        let package = attributes.get("package").map_or(name, |value| text(value));
        let expected = members
            .get(package)
            .ok_or_else(|| format!("{package}: dependency is not a workspace member"))?;

        let actual = directory
            .join(text(path))
            .canonicalize()
            .map_err(|error| format!("{name}: {error}"))?;

        if &actual != expected {
            return Err(format!("{package}: wrong workspace path"));
        }
    }
    Ok(())
}

fn command_arguments(source: &str) -> Vec<String> {
    let tokens = tokens(source, true);
    let mut output = Vec::new();

    for (index, window) in tokens.windows(5).enumerate() {
        if window != ["Command", ":", ":", "new", "("] {
            continue;
        }

        let start = index + 5;
        let mut end = start;
        let mut depth = 1;

        while depth != 0 {
            match tokens[end] {
                "(" => depth += 1,
                ")" => depth -= 1,
                _ => {}
            }
            end += 1;
        }

        output.push(tokens[start..end - 1].concat());
    }

    output
}

// Legacy sites plus B3b's explicitly required Python worker and independent-oracle launches.
// Exact arguments and counts prevent new calls from silently inheriting approval.
fn existing_commands() -> BTreeMap<(&'static str, &'static str), usize> {
    let baseline = include_str!("zero_dependencies/approved_commands.txt");
    let mut output = BTreeMap::new();

    for line in baseline.trim().lines() {
        let site = line.split_once(" | ").unwrap();
        *output.entry(site).or_default() += 1;
    }

    output
}

fn check_commands(path: &str, source: &str) -> Result<(), String> {
    let arguments = command_arguments(source);
    let mut existing = existing_commands();

    for argument in &arguments {
        if matches!(argument.as_str(), "\"cmake\"" | "\"nvidia-smi\"") {
            continue;
        }

        match existing.get_mut(&(path, argument.as_str())) {
            Some(remaining) if *remaining > 0 => *remaining -= 1,
            _ => return Err(format!("{path}: unapproved Command::new({argument})")),
        }
    }

    Ok(())
}

fn check_sources(crates: &Path) {
    let mut directories = vec![crates.to_path_buf()];

    while let Some(directory) = directories.pop() {
        for entry in fs::read_dir(directory).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                directories.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs")
                && path.file_name().unwrap() != "build.rs"
            {
                let relative = path.strip_prefix(crates).unwrap().to_string_lossy();
                let relative = relative.replace('\\', "/");
                check_commands(&relative, &read(path)).unwrap();
            }
        }
    }
}

#[test]
fn workspace_has_only_workspace_path_dependencies_and_approved_commands() {
    let root = root();
    let members = members(root);

    assert_eq!(
        members.keys().map(String::as_str).collect::<Vec<_>>(),
        [
            "train-station",
            "train-station-examples",
            "train-station-validation",
        ]
    );

    check_lock(&read(root.join("Cargo.lock")), &members).unwrap();
    check_manifest(&read(root.join("Cargo.toml")), root, &members).unwrap();

    for entry in fs::read_dir(root.join("crates")).unwrap() {
        let directory = entry.unwrap().path();
        let manifest = directory.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }

        let canonical = directory.canonicalize().unwrap();
        assert!(members.values().any(|member| *member == canonical));

        let contents = read(manifest);
        if canonical != members["train-station"] {
            let document = tables(&contents);
            let entries = &table(&document, "package").entries;
            assert!(
                entries
                    .iter()
                    .any(|(name, value)| name == &["publish"] && value == &["false"]),
                "{}: non-core package must declare publish = false",
                directory.display()
            );
        }

        check_manifest(&contents, &directory, &members).unwrap();
    }

    check_sources(&root.join("crates"));
}

#[test]
fn manifest_fixture_rejects_serde_in_every_dependency_table() {
    let members = BTreeMap::new();

    for header in [
        "dependencies",
        "dev-dependencies",
        "build-dependencies",
        "target.'cfg(windows)'.dependencies",
        "workspace.dependencies",
    ] {
        let fixture = format!("[{header}]\nserde = \"1\"\n");
        rejects(check_manifest(&fixture, Path::new("."), &members), "serde");
    }

    let original = read(root().join("crates/train-station/Cargo.toml"));
    let fixture = original.replacen("[dependencies]", "[dependencies]\nserde = \"1\"", 1);
    rejects(check_manifest(&fixture, Path::new("."), &members), "serde");
}

#[test]
fn lockfile_fixture_rejects_registry_source_and_unknown_package() {
    let members = members(root());
    let original = read(root().join("Cargo.lock"));
    let package = members.keys().next().unwrap();
    let name = format!("name = {package:?}");

    let replacement =
        format!("{name}\nsource = \"registry+https://github.com/rust-lang/crates.io-index\"");
    let fixture = original.replacen(&name, &replacement, 1);

    let error = check_lock(&fixture, &members).unwrap_err();
    assert!(error.contains("source"), "{error}");
    assert!(error.contains(package.as_str()), "{error}");

    rejects(check_lock(&original, &BTreeMap::new()), package);
}

#[test]
fn command_fixture_rejects_new_utilities_and_ignores_comments_and_strings() {
    for fixture in [
        r#"Command::new("sha256sum");"#,
        "std::process::Command /* gap */ :: new (\"git\");",
        "Command::new(program);",
    ] {
        rejects(check_commands("new.rs", fixture), "new.rs");
    }

    let fixture = r###"// Command::new("sha256sum")
        /* outer /* Command::new("git") */ comment */
        let example = r#"Command::new("sha256sum")"#;
        let example = "Command::new(\"git\")";
        Command::new("cmake"); Command::new("nvidia-smi");
    "###;
    check_commands("new.rs", fixture).unwrap();

    let legacy = "train-station/src/runtime/tests/support.rs";
    let fixture = r#"Command::new("taskset"); Command::new("taskset");"#;
    assert!(check_commands(legacy, fixture).is_err());
}
