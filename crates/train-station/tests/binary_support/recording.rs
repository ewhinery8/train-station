//! The instrumented reader shared by the selection and limit tests: every read it serves is
//! logged as (absolute start, bytes returned).
use std::cell::RefCell;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::rc::Rc;

/// Every read as (absolute start, bytes returned).
pub type Log = Rc<RefCell<Vec<(u64, usize)>>>;
pub struct Recording {
    inner: Cursor<Vec<u8>>,
    log: Log,
}

impl Recording {
    pub fn new(bytes: Vec<u8>) -> (Self, Log) {
        let log = Log::default();
        (
            Self {
                inner: Cursor::new(bytes),
                log: Rc::clone(&log),
            },
            log,
        )
    }
}

impl Read for Recording {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let start = self.inner.position();
        let count = self.inner.read(buffer)?;
        self.log.borrow_mut().push((start, count));
        Ok(count)
    }
}

impl Seek for Recording {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.inner.seek(position)
    }
}

pub fn bytes_read(log: &Log) -> usize {
    log.borrow().iter().map(|read| read.1).sum()
}
