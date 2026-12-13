use crate::gradtrack::mode::{GradMode, ModeScopes};

#[test]
fn scope_storage_reuses_vacancies_and_releases_overflow() {
    let mut scopes = ModeScopes::new();
    let older = scopes.enter(GradMode::DarkTerritory);
    let middle = scopes.enter(GradMode::Highball);
    assert_eq!(scopes.overflow.capacity(), 0);

    let newer = scopes.enter(GradMode::DarkTerritory);
    let capacity = scopes.overflow.capacity();
    assert!(capacity > 0);
    assert_eq!(scopes.leave(middle), GradMode::DarkTerritory);
    let replacement = scopes.enter(GradMode::Highball);
    assert_eq!(replacement, middle);
    assert_eq!(scopes.overflow.len(), 1);
    assert_eq!(scopes.overflow.capacity(), capacity);

    assert_eq!(scopes.leave(replacement), GradMode::DarkTerritory);
    assert_eq!(scopes.leave(older), GradMode::DarkTerritory);
    assert_eq!(scopes.overflow.capacity(), capacity);
    assert_eq!(scopes.leave(newer), GradMode::Highball);
    assert_eq!(scopes.overflow.capacity(), 0);
}
