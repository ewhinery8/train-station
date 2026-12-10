use super::*;

#[test]
fn median_and_deviation_follow_the_definitions() {
    assert_eq!(median(&[]), 0);
    assert_eq!(median(&[7]), 7);
    assert_eq!(median(&[9, 1, 5]), 5);
    assert_eq!(median(&[4, 1, 3, 2]), 2);
    assert_eq!(deviation(&[1, 2, 3, 4, 100], 3), 1);
    assert_eq!(narrow(u64::MAX), u32::MAX);
}

#[test]
fn a_saving_must_exceed_the_larger_of_the_relative_and_noise_margins() {
    let quiet = Summary::of(&[(1000, 900); 5]);
    assert_eq!((quiet.saving(), quiet.noise, quiet.pairs), (100, 0, 5));
    assert_eq!(quiet.margin(50), 50);
    assert!(quiet.wins(50));
    assert!(
        !quiet.wins(200),
        "a 20 percent margin rejects a 10 percent gain"
    );

    let noisy = Summary::of(&[
        (1000, 900),
        (1300, 700),
        (800, 1000),
        (1100, 600),
        (900, 950),
    ]);
    assert!(noisy.noise > 0);
    assert!(!noisy.wins(50), "the noise swallows the apparent gain");
    assert!(!Summary::default().wins(50), "no pairs is no evidence");
}
