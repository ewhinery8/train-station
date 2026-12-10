//! Controller CLI entry points: the `doctor` and `validate` commands and their router.

use std::io::Write;

use super::argv::{
    parse_benchmark, parse_catalog, parse_compare, parse_doctor, parse_memory, parse_preflight,
    parse_replay, parse_validate,
};
use super::car_knocker;
use super::doctor::DoctorRequest;
use crate::ValidationError;

const BENCH_LIST_HELP: &str = "\
bench-list [--cases PREFIX,...] [--scopes SCOPE,...] [--workers N] [--backend cpu|cuda:0]
           [--matrix PATH ...] [--workload-fixtures DIR]
  List frozen benchmark cell metadata as TSV. No worker paths or comparator are needed.
  Supply the existing workload export to list its concrete rows. CUDA is conditional.";

const VALIDATE_HELP: &str = "\
validate --operation OP[,OP] --profile release-cpu --candidate PATH --reference PATH --output NEW_DIR
         [--pass all|forward|backward] [--all-dispatch-paths] [--exhaustive]
  Correctness of the named operations against the reference. --pass forward or backward runs and
  publishes only that pass's obligations: a diagnostic report, not a release certificate.";

const COMPARE_HELP: &str = "\
compare --comparator native|python --candidate PATH --reference PATH --python PATH --wheel PATH
        --output NEW_DIR [--check | --validated-run DIR] [--profile PROFILE] [--repeats N] [--blocks N]
        [--case-id ID --scope SCOPE --workers N | [--quick] --cases PREFIX,... --scopes SCOPE,...]
        [--matrix PATH ...] [--workload-fixtures DIR]
  Copy the exact case_id, scope, and requested_workers from bench-list (0 is automatic).
  --check admits the selected recipes and invocation tickets without timing.
  A single cell or --quick selection is diagnostic; it does not certify the release.";

/// Routes the first argument to its command (`doctor`, `validate`, `benchmark`, `ledger`, `report`,
/// `replay`, `memory-child`) and parses the rest with the matching `argv` parser.
pub fn run_validate<I, S>(args: I) -> Result<(), ValidationError>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut args = args.into_iter();
    let command = args.next().ok_or_else(|| {
        ValidationError::parse("expected doctor, validate, ledger, or benchmark command")
    })?;
    let tail: Vec<String> = args.map(|arg| arg.as_ref().to_string()).collect();
    let args = tail.iter();

    match command.as_ref() {
        "help" | "--help" | "-h" if tail.is_empty() => {
            writeln!(
                std::io::stdout().lock(),
                "train-station-validate COMMAND\n\
                Commands: doctor, validate, operations, benchmark, bench-list, compare, preflight, ledger, report, replay\n\n\
                {VALIDATE_HELP}\n\n{BENCH_LIST_HELP}\n\n{COMPARE_HELP}"
            ).map_err(|error| ValidationError::process(error.to_string()))
        }
        "bench-list" | "compare" if matches!(tail.as_slice(), [flag] if flag == "--help" || flag == "-h") =>
        {
            writeln!(
                std::io::stdout().lock(),
                "{}",
                if command.as_ref() == "bench-list" {
                    BENCH_LIST_HELP
                } else {
                    COMPARE_HELP
                }
            ).map_err(|error| ValidationError::process(error.to_string()))
        }
        "operations" if tail.is_empty() => {
            let mut out = std::io::stdout().lock();
            crate::correctness::shipped_operations()
                .iter()
                .try_for_each(|name| writeln!(out, "{name}"))
                .map_err(|error| ValidationError::process(error.to_string()))
        }
        "report" if tail.len() == 2 && tail[0] == "--verify" => {
            crate::report::verify_bundle(std::path::Path::new(&tail[1]))
        }
        "replay" => crate::report::replay::run(parse_replay(&tail)?),
        "benchmark" if tail.iter().any(|arg| arg == "--memory") => {
            crate::benchmark::memory::run(parse_memory(&tail)?)
        }
        "memory-child" if tail.len() == 4 => crate::benchmark::memory::child(
            (&tail[0], &tail[1]),
            tail[2]
                .parse()
                .map_err(|_| ValidationError::parse("invalid child workers"))?,
            std::path::Path::new(&tail[3]),
        ),
        "doctor" => run_doctor(parse_doctor(args)?),
        "ledger" => crate::support_ledger::run_command(&tail),
        "validate" => crate::correctness::run_validate_command(parse_validate(args)?),
        "compare" => crate::benchmark::preflight::compare(parse_compare(args)?),
        "bench-list" => crate::benchmark::preflight::list(parse_catalog(args)?),
        "preflight" => crate::benchmark::preflight::run(parse_preflight(args)?),
        "preflight-replay"
            if tail.len() == 8
                && tail[0] == "--input"
                && tail[2] == "--candidate"
                && tail[4] == "--reference"
                && tail[6] == "--python" =>
        {
            crate::benchmark::preflight::replay(
                std::path::Path::new(&tail[1]),
                (
                    std::path::Path::new(&tail[3]),
                    std::path::Path::new(&tail[5]),
                    std::path::Path::new(&tail[7]),
                ),
            )
        }
        "benchmark" => crate::benchmark::run(parse_benchmark(args)?),
        "promotion-preflight" => crate::benchmark::promotions::run(&tail),
        _ => Err(ValidationError::parse("unknown command")),
    }
}

/// Runs environment/linkage inspection and writes doctor output.
pub fn run_doctor(request: DoctorRequest) -> Result<(), ValidationError> {
    let report = car_knocker(&request)?;
    crate::worker::doctor::write_report(&request, &report)
}
