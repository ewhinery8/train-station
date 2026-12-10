use std::sync::mpsc::channel;

use super::{ENGINES, Event, Gate, count, process_cpu_set, release_cohorts};

#[test]
fn experiment_cohorts_preserve_the_frozen_process_count_and_force_in_every_child() {
    let source = super::super::lifecycle::two_processes((2, false), (true, 1)).unwrap();
    assert_eq!(count(&source), Some(2));

    for (definition, force) in [
        ("trial-spin", "arm-spin-0"),
        ("trial-spin", "arm-spin-64"),
        ("trial-spin", "arm-spin-256"),
        ("trial-spin", "arm-spin-1024"),
        ("trial-placement", "arm-placement-control"),
        ("trial-placement", "arm-placement-unpinned"),
        ("trial-placement", "arm-placement-pinned"),
    ] {
        for arm in ["control", "trial"] {
            let bound = super::super::experiment::requests::bind(&source, (definition, arm, force));
            assert_eq!(count(&bound), Some(2));
            assert_eq!(bound.fixture(), source.fixture());
            assert_eq!(bound.attributes(), source.attributes());

            for _ in 0..count(&bound).unwrap() {
                let child = super::super::execute::prepare(&bound).unwrap();
                assert_eq!(child.force_path(), bound.force_path());
                assert_eq!(child.fixture(), bound.fixture());
                assert_eq!(child.timing(), bound.timing());
            }
        }
    }

    let renamed = super::super::experiment::requests::bind(
        &source,
        ("unowned-alias", "trial", "arm-spin-64"),
    );
    assert_eq!(count(&renamed), None);

    let mismatched =
        super::super::experiment::requests::bind(&source, ("trial-spin", "trial", "arm-spin-64"))
            .with_force_path("arm-spin-256", "1.0.0");
    assert_eq!(count(&mismatched), None);
}

#[cfg(target_os = "linux")]
#[test]
fn experiment_gate_accepts_only_children_with_the_common_actual_cpu_set() {
    let pid = std::process::id();
    let cpu_set = process_cpu_set(pid).unwrap();
    let (ready, arrivals) = channel();
    let (start, receiver) = channel();
    start.send(()).unwrap();
    let gate = Gate {
        index: 0,
        ready,
        start: receiver,
        cpu_set: Some(cpu_set),
    };

    gate.ready("candidate", pid).unwrap();
    assert!(
        matches!(arrivals.try_recv().unwrap(), Event::Ready(0, "candidate", observed) if observed == pid)
    );

    let (ready, arrivals) = channel();
    let (_, receiver) = channel();
    let gate = Gate {
        index: 0,
        ready,
        start: receiver,
        cpu_set: Some("999999".into()),
    };

    assert!(gate.ready("candidate", pid).is_err());
    assert!(arrivals.try_recv().is_err());
}

#[test]
fn start_gate_requires_two_distinct_ready_children_for_each_engine() {
    let (first, first_receiver) = channel();
    let (second, second_receiver) = channel();
    let starts = [first, second];
    let (sender, receiver) = channel();

    for (role, engine) in ENGINES.into_iter().enumerate() {
        for index in 0..2 {
            sender
                .send(Event::Ready(index, engine, (10 + 2 * role + index) as u32))
                .unwrap();
        }
    }
    drop(sender);

    assert_eq!(release_cohorts(&receiver, &starts).unwrap().len(), 6);
    assert_eq!(first_receiver.try_iter().count(), 3);
    assert_eq!(second_receiver.try_iter().count(), 3);

    for events in [
        vec![Event::Ready(0, "candidate", 10)],
        vec![
            Event::Ready(0, "candidate", 10),
            Event::Ready(0, "candidate", 11),
        ],
        vec![
            Event::Ready(0, "candidate", 10),
            Event::Ready(1, "candidate", 10),
        ],
        vec![
            Event::Ready(0, "candidate", 10),
            Event::Ready(1, "libtorch", 11),
        ],
        vec![
            Event::Ready(0, "candidate", 10),
            Event::Failed("skipped child".into()),
        ],
    ] {
        let (sender, receiver) = channel();

        for event in events {
            sender.send(event).unwrap();
        }
        drop(sender);
        assert!(release_cohorts(&receiver, &starts).is_err());
    }
}
