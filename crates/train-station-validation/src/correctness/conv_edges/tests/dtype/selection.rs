//! Exact diagnostic case selection shared by both strict convolution censuses.

use std::collections::BTreeSet;

pub(super) struct Selection(Option<BTreeSet<String>>);

impl Selection {
    pub(super) fn from_env() -> Self {
        let single = std::env::var("TS_TEST_CONV_CASE").ok();
        let multiple = std::env::var("TS_TEST_CONV_CASES").ok();

        assert!(
            single.is_none() || multiple.is_none(),
            "TS_TEST_CONV_CASE and TS_TEST_CONV_CASES are mutually exclusive"
        );

        let requested = if let Some(single) = single {
            Some(vec![single])
        } else {
            multiple.map(|names| {
                names
                    .split(',')
                    .map(str::trim)
                    .map(str::to_string)
                    .collect()
            })
        };

        Self(requested.map(|names| {
            assert!(
                names.iter().all(|name| !name.is_empty()),
                "empty convolution case selector"
            );

            let count = names.len();
            let unique: BTreeSet<_> = names.into_iter().collect();
            assert_eq!(unique.len(), count, "duplicate convolution case selectors");
            unique
        }))
    }

    pub(super) fn includes(&self, name: &str) -> bool {
        self.0
            .as_ref()
            .is_none_or(|requested| requested.contains(name))
    }

    pub(super) fn assert_matched(&self, matched: &[String]) {
        if let Some(requested) = &self.0 {
            let actual: BTreeSet<_> = matched.iter().cloned().collect();
            assert_eq!(
                actual.len(),
                matched.len(),
                "a selected case executed more than once"
            );
            assert_eq!(
                &actual, requested,
                "requested convolution cases must all execute exactly once"
            );
            assert_eq!(matched.len(), requested.len());
        }
    }
}
