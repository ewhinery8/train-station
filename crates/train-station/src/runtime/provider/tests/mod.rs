use std::collections::HashSet;

use super::ProviderIdentity;

#[test]
fn instances_distinguish_ownership_without_changing_implementation_identity() {
    let provider = ProviderIdentity::of::<()>("1.0.0").with_portable_name("test::provider");
    let first = provider.with_instance(1);
    let second = provider.with_instance(2);
    let identities = HashSet::from([provider, first, first, second]);

    assert_eq!(identities.len(), 3);
    assert_eq!(first.instance(), 1);
    assert_eq!(first.portable_name(), Some("test::provider"));
    assert_eq!(second.portable_name(), Some("test::provider"));
}
