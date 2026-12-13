use std::ffi::OsStr;
use std::mem::{offset_of, size_of};

use crate::ErrorKind;
use crate::cuda::ffi::{Api, KernelNodeParams, Library};

/// The driver reads this struct by offset: any drift corrupts every graph node.
#[test]
fn kernel_node_params_match_the_cuda_13_v2_layout() {
    assert_eq!(size_of::<KernelNodeParams>(), 72);
    assert_eq!(offset_of!(KernelNodeParams, function), 0);
    assert_eq!(offset_of!(KernelNodeParams, grid), 8);
    assert_eq!(offset_of!(KernelNodeParams, block), 20);
    assert_eq!(offset_of!(KernelNodeParams, shared_bytes), 32);
    assert_eq!(offset_of!(KernelNodeParams, kernel_params), 40);
    assert_eq!(offset_of!(KernelNodeParams, extra), 48);
    assert_eq!(offset_of!(KernelNodeParams, kernel), 56);
    assert_eq!(offset_of!(KernelNodeParams, context), 64);
}

#[test]
fn missing_library_reports_device_error_and_installation_hint() {
    let error = Api::try_load(
        [c"libtrain_station_y2_missing_driver.so", c"libc.so.6"],
        [None, None],
    )
    .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(
        error
            .message()
            .contains("libtrain_station_y2_missing_driver.so"),
        "{error}"
    );
    assert!(
        error.message().contains("cannot open shared object file"),
        "{error}"
    );
    assert!(
        error
            .message()
            .contains("install a CUDA 13-capable NVIDIA driver"),
        "{error}"
    );
    assert!(error.message().contains("NVRTC 13.x"), "{error}");
}

#[test]
fn missing_symbol_reports_device_error_and_loader_message() {
    let library = Library::try_open(c"libc.so.6", None).unwrap();
    let error = library
        .symbol(c"train_station_y2_missing_symbol")
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(
        error.message().contains("train_station_y2_missing_symbol"),
        "{error}"
    );
    assert!(error.message().contains("libc.so.6"), "{error}");
    assert!(error.message().contains("undefined symbol"), "{error}");
    assert!(
        error
            .message()
            .contains("install a CUDA 13-capable NVIDIA driver"),
        "{error}"
    );
}

#[test]
fn incomplete_symbol_table_is_rejected() {
    // Both libraries can open, but the first absent driver symbol rejects the table.
    let error = Api::try_load([c"libc.so.6", c"libc.so.6"], [None, None]).unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(error.message().contains("cuInit"), "{error}");
    assert!(error.message().contains("libc.so.6"), "{error}");
    assert!(error.message().contains("undefined symbol"), "{error}");
}

#[test]
fn missing_second_library_rejects_the_whole_load() {
    let error = Api::try_load(
        [c"libc.so.6", c"libtrain_station_y2_missing_nvrtc.so"],
        [None, None],
    )
    .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(
        error
            .message()
            .contains("libtrain_station_y2_missing_nvrtc.so"),
        "{error}"
    );
    assert!(
        error.message().contains("cannot open shared object file"),
        "{error}"
    );
}

#[test]
fn system_search_precedes_runtime_directories() {
    let library = Library::try_open(
        c"libc.so.6",
        Some(OsStr::new("/train-station-y2-missing-directory")),
    )
    .unwrap();

    assert_eq!(library.path.as_c_str(), c"libc.so.6");
    assert!(!library.symbol(c"malloc").unwrap().is_null());
}

#[test]
fn missing_library_reports_runtime_directories_in_order() {
    let error = Library::try_open(
        c"libtrain_station_y2_missing_driver.so",
        Some(OsStr::new(
            "/train-station-y2-first:/train-station-y2-second",
        )),
    )
    .unwrap_err();
    let message = error.message();
    let system = message
        .find("libtrain_station_y2_missing_driver.so:")
        .unwrap();
    let first = message.find("/train-station-y2-first/").unwrap();
    let second = message.find("/train-station-y2-second/").unwrap();

    assert_eq!(error.kind(), ErrorKind::Device);
    assert!(system < first && first < second, "{error}");
}
