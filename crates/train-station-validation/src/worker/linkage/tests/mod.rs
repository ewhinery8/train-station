use std::env;
use std::path::Path;

use super::{names_torch, needed_libraries};

#[test]
fn current_executable_needed_does_not_name_torch() {
    let path = env::current_exe().unwrap();
    if let Ok(needed) = needed_libraries(&path) {
        assert!(needed.iter().all(|name| !names_torch(name)));
    }
    let _ = Path::new("/bin/true");
    assert!(names_torch("libtorch_cpu.so"));
    assert!(!names_torch("libc.so.6"));
}
