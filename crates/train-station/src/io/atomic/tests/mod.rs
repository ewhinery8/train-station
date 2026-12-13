use super::*;

#[test]
fn post_replacement_sync_failure_is_committed_but_unconfirmed() {
    let directory = std::env::temp_dir().join(format!(
        "train-station-persistence-atomic-{}",
        std::process::id()
    ));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("target.json");
    fs::write(&path, b"old").unwrap();

    let (temporary, mut file) = create_temporary(&path).unwrap();
    file.write_all(b"new").unwrap();
    drop(file);

    let error = commit((&temporary, &path), Durability::Sync, |_| {
        Err(io::Error::other("directory sync fault"))
    })
    .unwrap_err();

    assert_eq!(error.kind(), IoErrorKind::Durability);
    assert_eq!(fs::read(&path).unwrap(), b"new");
    assert!(!temporary.exists());

    let (temporary, file) = create_temporary(&path).unwrap();
    drop(file);
    fs::create_dir(directory.join("occupied")).unwrap();
    let occupied = directory.join("occupied");
    let error = commit((&temporary, &occupied), Durability::Sync, |_| Ok(())).unwrap_err();
    assert_eq!(error.kind(), IoErrorKind::FileCommit);
    assert!(!temporary.exists());

    fs::remove_dir_all(&directory).unwrap();
}

#[test]
fn an_unwind_or_error_in_the_writer_removes_the_temporary_and_keeps_the_destination() {
    let directory = std::env::temp_dir().join(format!(
        "train-station-persistence-unwind-{}",
        std::process::id()
    ));
    fs::create_dir_all(&directory).unwrap();
    let path = directory.join("target.bin");
    fs::write(&path, b"old").unwrap();
    let entries = || fs::read_dir(&directory).unwrap().count();

    let unwound = std::panic::catch_unwind(|| {
        write_atomic(&path, Durability::Flush, |file| {
            file.write_all(b"partial").unwrap();
            panic!("writer unwind")
        })
    });
    assert!(unwound.is_err());

    let error = write_atomic(&path, Durability::Sync, |file| {
        file.write_all(b"partial").unwrap();
        Err(IoError::new(IoErrorKind::MalformedData, "writer error"))
    })
    .unwrap_err();

    assert_eq!(error.kind(), IoErrorKind::MalformedData);
    assert_eq!(fs::read(&path).unwrap(), b"old");
    assert_eq!(entries(), 1);

    write_atomic(&path, Durability::Flush, |file| {
        file.write_all(b"new").map_err(IoError::from)
    })
    .unwrap();

    assert_eq!(fs::read(&path).unwrap(), b"new");
    assert_eq!(entries(), 1);

    fs::remove_dir_all(&directory).unwrap();
}
