use super::{MAX_REPORT_BYTES, ReportReader, load_with_budget};

#[test]
fn report_limits_refuse_bytes_frames_and_retained_storage() {
    let path = std::env::temp_dir().join(format!("report-limits-{}", std::process::id()));
    let file = std::fs::File::create(&path).unwrap();
    file.set_len(MAX_REPORT_BYTES + 1).unwrap();
    assert!(
        ReportReader::open(&path)
            .err()
            .unwrap()
            .message()
            .contains("byte budget")
    );

    file.set_len(0).unwrap();
    std::fs::write(&path, b"{\"retained\":\"storage\"}\n").unwrap();
    assert!(
        load_with_budget(&path, 1)
            .unwrap_err()
            .message()
            .contains("decoded storage")
    );

    std::fs::write(
        &path,
        vec![b' '; crate::ProtocolLimits::DEFAULT.max_frame() + 1],
    )
    .unwrap();
    assert!(
        ReportReader::open(&path)
            .unwrap()
            .next()
            .unwrap_err()
            .message()
            .contains("input limit")
    );

    std::fs::write(&path, b"null\n").unwrap();
    let mut reader = ReportReader::open(&path).unwrap();
    reader.records = super::MAX_RECORDS;
    assert!(
        reader
            .next()
            .unwrap_err()
            .message()
            .contains("record count")
    );

    std::fs::remove_file(path).unwrap();
}
