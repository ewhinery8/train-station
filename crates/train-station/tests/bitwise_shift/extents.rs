//! Operand extents and the in-place dtype rule against the LibTorch probe.
use super::*;

#[test]
fn extents_match_libtorch() {
    let ext = rows("ext", 2);
    let ones = |shape: &[usize]| tensor(&vec![1; shape.iter().product()], shape, "i32");
    let (mut bad, mut checked) = (Mismatches::default(), 0);

    on_runtimes(&DispatchMode::automatic(), || {
        for (name, op, _) in BINARY {
            let cases = [
                (
                    "rank9",
                    op(
                        &ones(&[1, 2, 1, 2, 1, 2, 1, 2, 1]),
                        &ones(&[2, 1, 2, 1, 2, 1, 2, 1, 2]),
                    ),
                ),
                ("empty", op(&ones(&[0, 3]), &ones(&[1]))),
                ("invalid", op(&ones(&[2]), &ones(&[3]))),
                ("rank0", op(&ones(&[]), &ones(&[]))),
            ];

            for (case, result) in cases {
                bad.check(
                    || format!("{name} {case}"),
                    (&render(result), &ext[&format!("{name} {case}")]),
                );
                checked += 1;
            }
        }

        bad.check(
            || "not empty".into(),
            (&render(ones(&[0, 3]).bitwise_not()), &ext["not empty"]),
        );
        bad.check(
            || "not rank0".into(),
            (&render(ones(&[]).bitwise_not()), &ext["not rank0"]),
        );
        checked += 2;
    });

    bad.finish(checked);
}

#[test]
fn in_place_dtype_rule_matches_libtorch() {
    let expected = rows("inpl", 3);
    let (mut bad, mut checked) = (Mismatches::default(), 0);

    on_runtimes(&DispatchMode::automatic(), || {
        for (name, _, op) in BINARY {
            for left in DTYPES {
                for right in DTYPES {
                    let mut target = tensor(&SMALL, &[6], left);
                    let other = tensor(&SMALL, &[6], right);

                    let got = match op(&mut target, &other) {
                        Ok(()) => render(Ok(target)),
                        Err(_) => "ERR".into(),
                    };

                    let key = format!("{name} {left} {right}");
                    let want = if expected[&key] == "ERR"
                        && wide_dtype(left).is_some()
                        && got != "ERR"
                        && name.starts_with("sh")
                    {
                        // No ATen shift kernel at an unsigned 16-, 32- or 64-bit dtype.
                        let operands = SMALL.map(|value| read(left, value));
                        let counts = SMALL.map(|value| read(right, value));
                        along_reference((name, left), &operands, &counts)
                    } else {
                        expected[&key].clone()
                    };

                    bad.check(|| format!("inpl {key}"), (&got, &want));
                    checked += 1;
                }
            }
        }
    });

    bad.finish(checked);
}
