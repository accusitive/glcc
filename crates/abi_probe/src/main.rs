//! ABI conformance prober.
//!
//! Each case lowers a C module through the real pipeline
//! (frontend -> MIR -> backend object) for one target, links it against
//! a C harness, runs the result (natively or under qemu-user), and diffs
//! stdout. Green across the matrix means our calling conventions match
//! the platform C ABI in both directions. See [`cases`] for the matrix
//! and how to add a row.
//!
//! Requirements: `cc`; `zig` and the matching `qemu-<arch>` for the
//! cross machines. A machine whose toolchain is missing is reported as
//! SKIP instead of failing.

mod build;
mod cases;
mod compare;
mod run;

use std::path::{Path, PathBuf};

use cases::Case;
use run::Machine;

const WORKDIR: &str = "/tmp/opencode/abi_probe";

const USAGE: &str = "\
Usage: abi-probe [OPTIONS]

Run the ABI conformance matrix.

Options:
  --filter=SUBSTR   only run cases whose <case>_<machine> id contains SUBSTR
  --target=NAME     only run one machine: x86_64, aarch64, or riscv64
  --list            list the case matrix and exit
  -h, --help        print this help and exit
";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        print!("{USAGE}");
        return;
    }
    if args.iter().any(|arg| arg == "--list") {
        for case in cases::cases() {
            let machines: Vec<&str> = case.machines.iter().map(|machine| machine.name()).collect();
            println!("{:<16} {}", case.name, machines.join(","));
        }
        return;
    }

    let filter = args.iter().find_map(|arg| arg.strip_prefix("--filter="));
    let only_machine = args.iter().find_map(|arg| arg.strip_prefix("--target="));
    let workdir = PathBuf::from(WORKDIR);
    std::fs::create_dir_all(&workdir).expect("create workdir");

    let mut totals = compare::Totals::default();
    for case in cases::cases() {
        for &machine in case.machines {
            if only_machine.is_some_and(|only| machine.name() != only) {
                continue;
            }
            let id = case.id(machine);
            if filter.is_some_and(|filter| !id.contains(filter)) {
                continue;
            }
            if let Some(tool) = run::missing_tool(machine) {
                totals.skip(&id, tool);
                continue;
            }
            let result = run_case(&case, machine, &id, &workdir);
            totals.record(&id, result, case.expects_failure(machine));
        }
    }
    totals.summary();
    if totals.failed > 0 {
        std::process::exit(1);
    }
}

fn run_case(case: &Case, machine: Machine, id: &str, workdir: &Path) -> Result<(), String> {
    let object = workdir.join(format!("{id}.o"));
    build::build_module_object(case.module_src, machine.target(), &object)?;

    let harness = workdir.join(format!("{id}_harness.c"));
    std::fs::write(&harness, case.harness_src).map_err(|error| format!("write {}: {error}", harness.display()))?;

    let exe = workdir.join(format!("{id}_t"));
    run::link(&harness, &object, machine, case.needs_glccrt, &exe, workdir)?;
    let stdout = run::execute(&exe, machine)?;
    compare::diff_stdout(case.expected_stdout, &stdout)
}
