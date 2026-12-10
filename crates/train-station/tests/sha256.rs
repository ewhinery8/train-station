#![cfg(feature = "io")]

//! FIPS 180-4 examples and NIST CAVP byte-message vectors, with streaming and
//! archive-integrity regressions. Expected digests are independent of our bodies.
use std::io::Cursor;

use train_station::default_runtime;
use train_station::io::{Archive, IoErrorKind, Limits, LoadContext, Sha256};

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn hashers() -> impl Iterator<Item = Sha256> {
    std::iter::once(Sha256::new_portable()).chain(Sha256::try_new_sha_ni())
}

#[test]
fn fips_vectors_match_with_both_bodies() {
    // NIST's abc and 448-bit preprocessing/compression examples:
    // https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Standards-and-Guidelines/documents/examples/SHA256.pdf
    let vectors: &[(&[u8], &str)] = &[
        (
            b"",
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            b"abc",
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
        (
            concat!(
                "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn",
                "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
            )
            .as_bytes(),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        ),
    ];

    for &(message, expected) in vectors {
        assert_eq!(hex(&Sha256::digest(message)), expected);

        for mut hasher in hashers() {
            hasher.update(message);
            assert_eq!(hex(&hasher.finalize()), expected);
        }
    }
}

#[test]
fn one_million_a_matches_with_both_bodies() {
    for mut hasher in hashers() {
        for _ in 0..1000 {
            hasher.update(&[b'a'; 1000]);
        }

        assert_eq!(
            hex(&hasher.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
        );
    }
}

#[test]
fn cavp_long_message_matches_with_both_bodies() {
    // CAVS 11.0 SHA256LongMsg.rsp, final record (Len = 51200).
    // https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Algorithm-Validation-Program/documents/shs/shabytetestvectors.zip
    let message = include_bytes!("fixtures/sha256-cavp-long.bin");
    let expected = "33b6229592ca719e4e46f35b287617fedadd3b7c38be3c8c1c9f446d2d9085b3";
    assert_eq!(message.len(), 6400);
    assert_eq!(hex(&Sha256::digest(message)), expected);

    for chunk_bytes in [1, 7, 55, 56, 63, 64, 65, 127, 6400] {
        for mut hasher in hashers() {
            for chunk in message.chunks(chunk_bytes) {
                hasher.update(chunk);
                hasher.update(&[]);
            }

            assert_eq!(hex(&hasher.finalize()), expected, "chunks of {chunk_bytes}");
        }
    }
}

#[test]
fn every_split_through_257_bytes_preserves_the_digest() {
    let message: Vec<u8> = (0..257).map(|index| (index * 137 + 29) as u8).collect();

    for length in 0..=257 {
        let message = &message[..length];
        let expected = Sha256::digest(message);

        for split in 0..=length {
            for mut hasher in hashers() {
                hasher.update(&[]);
                hasher.update(&message[..split]);
                hasher.update(&[]);
                hasher.update(&message[split..]);
                hasher.update(&[]);
                assert_eq!(
                    hasher.finalize(),
                    expected,
                    "length {length}, split {split}"
                );
            }
        }
    }
}

#[test]
fn sha_ni_and_portable_agree_for_unaligned_multiblock_inputs() {
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        Sha256::try_new_sha_ni().is_some(),
        std::arch::is_x86_feature_detected!("sha") && std::arch::is_x86_feature_detected!("sse4.1"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    assert!(Sha256::try_new_sha_ni().is_none());

    let message: Vec<u8> = (0..4113)
        .map(|index| (index * 197 + index / 251) as u8)
        .collect();

    for offset in 0..16 {
        for length in [0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 255, 256, 257, 4097] {
            let bytes = &message[offset..offset + length];
            let mut portable = Sha256::new_portable();
            portable.update(bytes);
            let expected = portable.finalize();

            assert_eq!(
                Sha256::digest(bytes),
                expected,
                "offset {offset}, length {length}"
            );

            for mut hasher in hashers() {
                hasher.update(bytes);
                assert_eq!(
                    hasher.finalize(),
                    expected,
                    "offset {offset}, length {length}"
                );
            }

            for mut hasher in hashers() {
                for chunk in bytes.chunks(61) {
                    hasher.update(chunk);
                }

                assert_eq!(
                    hasher.finalize(),
                    expected,
                    "streamed offset {offset}, length {length}"
                );
            }
        }
    }
}

#[test]
fn cloned_streams_keep_independent_prefix_state() {
    for mut original in hashers() {
        let prefix = [0x91; 129];
        original.update(&prefix);
        let mut cloned = original.clone();
        original.update(b"first");
        cloned.update(b"second");

        assert_eq!(
            original.finalize(),
            Sha256::digest(&[&prefix[..], b"first"].concat())
        );
        assert_eq!(
            cloned.finalize(),
            Sha256::digest(&[&prefix[..], b"second"].concat())
        );
    }

    assert_eq!(Sha256::default().finalize(), Sha256::digest(b""));
}

#[test]
fn flipped_archive_payload_is_rejected_on_load() {
    let runtime = default_runtime().unwrap();
    let context = LoadContext::new(&runtime);
    let bytes = include_bytes!("fixtures/binary/v1/v1-digests.safetensors");
    let mut archive = Archive::open(Cursor::new(bytes.as_slice()), Limits::default()).unwrap();

    assert_eq!(archive.load_all(&context).unwrap().len(), 4);
    let entry = archive.entry("f32").unwrap();
    let header_bytes = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let payload_byte = 8 + header_bytes + entry.wire_range().start;
    let mut corrupt = bytes.to_vec();
    corrupt[payload_byte] ^= 1;

    let mut archive = Archive::open(Cursor::new(corrupt), Limits::default()).unwrap();
    let error = archive.load_all(&context).err().unwrap();
    assert_eq!(error.kind(), IoErrorKind::Integrity);
}

#[test]
fn archive_and_ledger_digests_match_z1_goldens() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");

    for record in include_str!("fixtures/serde-golden/sha256.txt").lines() {
        let (expected, relative) = record.split_once("  ").unwrap();
        let path = if relative.starts_with("binary/") {
            root.join(relative)
        } else {
            root.join("serde-golden").join(relative)
        };
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(hex(&Sha256::digest(&bytes)), expected, "{relative}");

        for mut hasher in hashers() {
            hasher.update(&bytes);
            assert_eq!(hex(&hasher.finalize()), expected, "{relative}");
        }
    }
}
