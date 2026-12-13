use train_station::io::Sha256;

use super::{CHUNKS, SELECTOR, digest, hex, match_receipt, receipt, require_digest};

#[test]
fn frozen_sha_protocol_completes_offsets_chunks_and_all_digest_bytes() {
    let proof = receipt(&[0, 55, 56, 63, 64, 65, 129, 257]).unwrap();
    let text = std::str::from_utf8(&proof).unwrap();
    let rows: Vec<_> = text.lines().skip(1).collect();

    assert_eq!(rows.len(), 8 * 2 * CHUNKS.len());

    for row in rows {
        let columns: Vec<_> = row.split('\t').collect();
        assert_eq!(columns.len(), 15);
        assert_eq!(columns[0], SELECTOR);
        assert_eq!(columns[5], "1");
        assert_eq!(columns[6], "1");
        assert_eq!(columns[9], "32");
        assert_eq!(columns[10].len(), 64);
        if columns[7] == "1" {
            assert_eq!(columns[10], columns[11]);
            assert_eq!(columns[12], "executed-sha-ni");
        } else {
            assert_eq!(columns[7], "0");
            assert_eq!(columns[11], "absent");
            assert!(columns[12].starts_with("hardware-deferred:"));
        }
    }

    match_receipt(&proof, &proof).unwrap();
}

#[test]
fn sha_protocol_rejects_altered_missing_and_extra_receipt_bytes() {
    let proof = receipt(&[65]).unwrap();
    let mut altered = proof.clone();
    altered[0] ^= 1;

    assert!(match_receipt(&proof, &altered).is_err());
    assert!(match_receipt(&proof, &proof[..proof.len() - 1]).is_err());

    let mut extra = proof.clone();
    extra.extend_from_slice(b"extra\n");
    assert!(match_receipt(&proof, &extra).is_err());
}

#[test]
fn sha_protocol_observes_exact_digest_and_rejects_a_planted_bit_fault() {
    let expected = digest(Sha256::new_portable(), b"abc", 0);
    assert_eq!(
        hex(expected),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    );

    for chunk in CHUNKS {
        require_digest(expected, digest(Sha256::new_portable(), b"abc", chunk)).unwrap();
        if let Some(hasher) = Sha256::try_new_sha_ni() {
            require_digest(expected, digest(hasher, b"abc", chunk)).unwrap();
        }
    }

    let mut fault = expected;
    fault[31] ^= 1;

    assert!(require_digest(expected, fault).is_err());
}
