#!/usr/bin/env python3
"""glcc's build driver, modeled on rust-lang/rust's x.py.

One entry point for the common build, test, bootstrap, and install workflows.
The individual tools under tools/ remain the source of truth; this script
sequences them with the right features and environment so a from-scratch
checkout has an obvious command to run.

Stages (see docs/edg-mir-backend.md):

  stage1   glcpp built by the host C++ compiler (cargo -p glcc_cxx)
  stage2   glcpp built by stage1, compiling EDG's own C++ sources
  stage3   glcpp built by stage2; stage2 and stage3 objects must match
  stage4   an extra fixpoint check on Linux (stage3 vs stage4)

`bootstrap` defaults to stage3, the usual self-hosting criterion.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def host_windows() -> bool:
    if os.name == "nt":
        return True
    system = platform.system().lower()
    return system.startswith(("mingw", "msys", "cygwin"))


class Failure(Exception):
    """A user-facing error; main() turns it into exit status 1."""


def bash_path(bash: str) -> str:
    """The PATH that lets a directly launched bash find its own tools.

    A bash.exe started from Windows inherits PATH without the install's
    /usr/bin, so basic tools disappear. The sibling directories of the
    install put them back: MSYS2 keeps bash in <root>/usr/bin, Git for
    Windows in <root>/bin, and both put the mingw toolchain in
    <root>/mingw64/bin.
    """
    exe_dir = Path(bash).parent
    root = exe_dir.parent.parent if exe_dir.parent.name == "usr" else exe_dir.parent
    dirs = [exe_dir, root / "usr" / "bin", root / "mingw64" / "bin"]
    return os.pathsep.join(str(d) for d in dirs if d.is_dir())


def bash_is_msys(bash: str) -> bool:
    env = dict(os.environ)
    if host_windows():
        env["PATH"] = bash_path(bash) + os.pathsep + env.get("PATH", "")
    try:
        proc = subprocess.run(
            [bash, "-c", "uname -s"],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    host = proc.stdout.strip().upper()
    return proc.returncode == 0 and host.startswith(("MINGW", "MSYS", "CYGWIN"))


@lru_cache(maxsize=1)
def find_bash() -> str | None:
    """The bash used for the shell tools, or None when there is no usable one.

    On Windows the `bash` on PATH is usually WSL's launcher: it reports a
    Linux host and sees the checkout under /mnt/c, while tools/stage2.bash
    and the suite scripts expect an MSYS/Cygwin host. Prefer an MSYS2 or
    Git-for-Windows install and accept a candidate only when its `uname -s`
    identifies one of those.
    """
    override = os.environ.get("GLCC_BASH")
    if override:
        return override
    if not host_windows():
        return shutil.which("bash")
    candidates: list[str] = []
    for root in (
        os.environ.get("MSYS2_ROOT"),
        os.environ.get("MSYS_ROOT"),
        r"C:\msys64",
        r"C:\msys32",
    ):
        if root:
            candidates.append(str(Path(root) / "usr/bin/bash.exe"))
    for root in (
        os.environ.get("ProgramFiles"),
        os.environ.get("ProgramFiles(x86)"),
        os.path.join(os.environ["LOCALAPPDATA"], "Programs")
        if os.environ.get("LOCALAPPDATA")
        else None,
    ):
        if root:
            candidates.append(str(Path(root) / "Git/bin/bash.exe"))
    candidates.append(shutil.which("bash") or "")
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and bash_is_msys(candidate):
            return candidate
    return None


def resolve_bash() -> str:
    bash = find_bash()
    if bash is not None:
        return bash
    if host_windows():
        raise Failure(
            "no MSYS2 or Git-for-Windows bash found; install one or set "
            "GLCC_BASH (the WSL `bash` on PATH cannot run tools/stage2.bash)"
        )
    raise Failure("bash is required to run the shell tools; install bash")


def bash_env() -> dict[str, str]:
    """PATH additions for the bash subprocess (see `bash_path`)."""
    bash = find_bash()
    if bash is None or not host_windows():
        return {}
    return {"PATH": bash_path(bash) + os.pathsep + os.environ.get("PATH", "")}


EXE = ".exe" if host_windows() else ""
BOOTSTRAP_DIR = Path("target/bootstrap")

SUITES = {
    "cargo": "workspace unit/integration tests (the default)",
    "c-testsuite": "c-testsuite single-exec tests (tools/ctestsuite.bash)",
    "cpp": "EDG C++ end-to-end corpus (tests/cpp/run.sh)",
    "llvm-cxx": "LLVM test-suite C++ programs (tests/run-llvm-cxx.sh)",
    "torture": "gcc-c-torture execute tests (tools/torture.bash)",
    "pp-diff": "preprocessor differential tests vs clang (tools/pp-diff.bash)",
    "gnumake": "GNU make compatibility suite (tools/gnumake-tests.bash)",
    "gxx": "GCC C++ testsuite, g++.dg (tools/gxx-testsuite.bash)",
    "sqlite": "SQLite veryquick suite (tests/sqlite/download-sqlite.sh)",
    "abi": "ABI conformance matrix (cargo run -p abi_probe)",
    "kernel": "Linux kernel bring-up build (tools/kernel.bash)",
    "kernel-boot": "kernel build + QEMU boot test (tools/kernel-test.bash)",
    "kselftest": "upstream kernel selftests vs glcc kernel (tools/kselftest.bash)",
    "all": "cargo + c-testsuite + cpp",
}

ALIASES = {
    "c": "c-testsuite",
    "ctestsuite": "c-testsuite",
    "cxx": "cpp",
    "llvm": "llvm-cxx",
    "pp": "pp-diff",
    "make": "gnumake",
    "unit": "cargo",
}

CXX_SUITES = {"cpp", "llvm-cxx", "gxx"}
VALID_BACKENDS = ("native", "cranelift", "template")


def bash_tool(path: str) -> list[str]:
    # The suite scripts are checked out with CRLF on Windows when git's
    # autocrlf is on; `-o igncr` keeps bash from choking on the stray CR.
    crlf = ["-o", "igncr"] if host_windows() else []
    return [resolve_bash(), *crlf, (ROOT / path).as_posix()]


def cargo(*args: str) -> list[str]:
    return [os.environ.get("CARGO", "cargo"), *args]


def profile_args(args: argparse.Namespace) -> list[str]:
    return ["--release"] if getattr(args, "release", False) else []


def jobs_args(args: argparse.Namespace) -> list[str]:
    jobs = getattr(args, "jobs", None)
    return ["--jobs", str(jobs)] if jobs else []


def feature_args(names: list[str]) -> list[str]:
    return ["--features", ",".join(names)] if names else []


def locked_args(args: argparse.Namespace) -> list[str]:
    return ["--locked"] if getattr(args, "locked", False) else []


def binary_path(args: argparse.Namespace, name: str) -> Path:
    profile = "release" if getattr(args, "release", False) else "debug"
    return Path("target") / profile / (name + EXE)


def build_features(args: argparse.Namespace) -> list[str]:
    features = []
    if getattr(args, "cranelift", False):
        features.append("glcc/cranelift")
    if getattr(args, "template", False):
        features.append("glcc/template")
    if getattr(args, "cxx", False):
        features.append("cxx")
    return features


class Driver:
    def __init__(self, args: argparse.Namespace):
        self.verbose = getattr(args, "verbose", False) or getattr(args, "dry_run", False)
        self.dry_run = getattr(args, "dry_run", False)
        self.base_env = os.environ.copy()

    def run(
        self,
        cmd: list[str | Path],
        *,
        env: dict[str, str] | None = None,
    ) -> int:
        cmd = [str(part) for part in cmd]
        if self.verbose:
            prefix = ""
            if env:
                changed = {
                    k: v for k, v in env.items() if self.base_env.get(k) != v
                }
                if changed:
                    prefix = " ".join(
                        f"{k}={shlex.quote(str(v))}" for k, v in sorted(changed.items())
                    ) + " "
            print(f"+ {prefix}{' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        if self.dry_run:
            return 0
        merged = {**self.base_env, **(env or {})}
        if cmd and cmd[0] == find_bash():
            merged = {**merged, **bash_env()}
        proc = subprocess.run(cmd, cwd=ROOT, env=merged)
        if proc.returncode != 0:
            raise Failure(
                f"command failed with status {proc.returncode}: "
                f"{' '.join(shlex.quote(c) for c in cmd)}"
            )
        return proc.returncode


def ensure_edg() -> None:
    src = ROOT / "edg" / "src"
    runtime = ROOT / "edg" / "lib_src"
    if not any(src.glob("*.c")) or not any(runtime.glob("*.c")):
        raise Failure(
            "the edg/ submodule is not initialized; run "
            "`git submodule update --init edg` first"
        )


def require_binary(driver: Driver, path: Path) -> None:
    if driver.dry_run:
        return
    if not (ROOT / path).is_file():
        raise Failure(f"{path} not found (drop --no-build or build it first)")


def remove_tree(driver: Driver, path: Path) -> None:
    if driver.dry_run:
        print(f"+ rm -rf {path}", flush=True)
        return
    shutil.rmtree(ROOT / path, ignore_errors=True)


def selected_suites(args: argparse.Namespace) -> list[str]:
    raw = list(args.suites) + list(args.suite_opts)
    if not raw:
        raw = ["cargo"]
    expanded: list[str] = []
    for name in raw:
        name = ALIASES.get(name, name)
        if name == "all":
            expanded.extend(["cargo", "c-testsuite", "cpp"])
        elif name in SUITES:
            expanded.append(name)
        else:
            raise Failure(
                f"unknown suite '{name}' (choose from: {', '.join(SUITES)})"
            )
    seen: set[str] = set()
    unique: list[str] = []
    for name in expanded:
        if name in seen:
            continue
        seen.add(name)
        unique.append(name)
    return unique


def parse_backends(args: argparse.Namespace) -> list[str]:
    """Return the backends to run an external suite under."""
    if getattr(args, "backends", None):
        names = [part.strip() for part in args.backends.split(",") if part.strip()]
        bad = [name for name in names if name not in VALID_BACKENDS]
        if bad or not names:
            raise Failure(
                f"unknown backend(s): {', '.join(bad) or '(none)'} "
                f"(choose from: {', '.join(VALID_BACKENDS)})"
            )
        return names
    if getattr(args, "cranelift", False):
        return ["cranelift", "native"]
    return ["native"]


def backend_env(
    backend: str | None, glcc: Path | None = None
) -> dict[str, str]:
    env: dict[str, str] = {}
    if glcc is not None:
        env["GLCC"] = (ROOT / glcc).as_posix()
    if backend is not None:
        existing = env.get("CFLAGS_EXTRA", "")
        env["CFLAGS_EXTRA"] = f"{existing} -fbackend={backend}".strip()
    return env


def build_workspace(
    args: argparse.Namespace,
    driver: Driver,
    *,
    packages: list[str] | None = None,
    features: list[str] | None = None,
    forwarded: list[str] | None = None,
) -> None:
    cmd = cargo("build")
    if packages is None:
        cmd.append("--workspace")
    else:
        for package in packages:
            cmd += ["-p", package]
    cmd += profile_args(args) + jobs_args(args) + locked_args(args)
    cmd += feature_args(build_features(args) if features is None else features)
    cmd += list(getattr(args, "extras", [])) if forwarded is None else forwarded
    driver.run(cmd)


def build_cxx(
    args: argparse.Namespace,
    driver: Driver,
    *,
    required: bool = False,
) -> None:
    if required:
        ensure_edg()
    cmd = cargo("build", "-p", "glcc_cxx", "--features", "cxx")
    cmd += profile_args(args) + jobs_args(args) + locked_args(args)
    driver.run(cmd)


def cmd_build(args: argparse.Namespace, driver: Driver) -> None:
    if getattr(args, "cxx", False):
        ensure_edg()
    build_workspace(args, driver)
    if getattr(args, "cxx", False):
        print(f"x.py: built {binary_path(args, 'glcpp')}")
    print(f"x.py: built {binary_path(args, 'glcc')}")


def cmd_check(args: argparse.Namespace, driver: Driver) -> None:
    if getattr(args, "cxx", False):
        ensure_edg()
    cmd = cargo("check", "--workspace")
    cmd += profile_args(args) + jobs_args(args) + locked_args(args)
    cmd += feature_args(build_features(args))
    cmd += list(getattr(args, "extras", []))
    driver.run(cmd)


def run_cargo_tests(args: argparse.Namespace, driver: Driver) -> None:
    def test_cmd(features: list[str]) -> list[str]:
        cmd = cargo("test", "--workspace")
        cmd += profile_args(args) + jobs_args(args) + locked_args(args)
        cmd += feature_args(features)
        if args.extras:
            cmd += ["--", *args.extras]
        return cmd

    features = build_features(args)
    if args.cranelift and not args.cxx:
        # Match CI: the native-only configuration, then both backends, so a
        # native-only build break cannot hide behind the additive feature.
        driver.run(test_cmd([f for f in features if f != "glcc/cranelift"]))
        driver.run(test_cmd(features))
    else:
        driver.run(test_cmd(features))


def build_for_suites(
    args: argparse.Namespace, driver: Driver, suites: list[str]
) -> None:
    packages = ["glcc"]
    if any(name in {"gnumake", "kernel", "kernel-boot", "kselftest"} for name in suites):
        packages.append("glcc_make")
    features = build_features(args)
    for backend in parse_backends(args):
        feature = f"glcc/{backend}"
        if backend != "native" and feature not in features:
            features.append(feature)
    build_workspace(
        args, driver, packages=packages, features=features, forwarded=[]
    )
    if any(name in CXX_SUITES for name in suites):
        build_cxx(args, driver, required=True)


def run_suite(args: argparse.Namespace, driver: Driver, name: str) -> None:
    extras = list(args.extras)
    glcc = binary_path(args, "glcc")
    glcpp = binary_path(args, "glcpp")

    if name == "c-testsuite":
        for backend in parse_backends(args):
            call = bash_tool("tools/ctestsuite.bash")
            call += ["--no-build"]
            if args.jobs:
                call += ["-j", str(args.jobs)]
            if backend == "native":
                call.append("--allow=00204")
            call += extras
            driver.run(call, env=backend_env(backend, glcc))

    elif name == "torture":
        for backend in parse_backends(args):
            call = bash_tool("tools/torture.bash")
            call += ["--no-build"]
            if args.jobs:
                call += ["-j", str(args.jobs)]
            call += extras
            driver.run(call, env=backend_env(backend, glcc))

    elif name == "pp-diff":
        call = bash_tool("tools/pp-diff.bash")
        call += ["--no-build"] + extras
        driver.run(call, env=backend_env(None, glcc))

    elif name == "gnumake":
        call = bash_tool("tools/gnumake-tests.bash")
        call += ["--make", (ROOT / binary_path(args, "glccmake")).as_posix()]
        if args.jobs:
            call += ["-j", str(args.jobs)]
        call += extras
        driver.run(call)

    elif name in {"cpp", "llvm-cxx"}:
        require_binary(driver, glcpp)
        script = "tests/cpp/run.sh" if name == "cpp" else "tests/run-llvm-cxx.sh"
        env = {"GLCPP_TEST_FLAGS": " ".join(extras)} if extras else {}
        driver.run(bash_tool(script) + [(ROOT / glcpp).as_posix()], env=env)

    elif name == "gxx":
        require_binary(driver, glcpp)
        call = bash_tool("tools/gxx-testsuite.bash")
        call += ["--no-build"]
        if args.jobs:
            call += ["-j", str(args.jobs)]
        call += extras
        driver.run(call, env={"GLCPP": (ROOT / glcpp).as_posix()})

    elif name == "sqlite":
        if extras:
            raise Failure("the sqlite suite takes no arguments")
        for backend in parse_backends(args):
            driver.run(
                bash_tool("tests/sqlite/download-sqlite.sh"),
                env=backend_env(backend, glcc),
            )

    elif name == "abi":
        if args.no_build:
            binary = binary_path(args, "abi_probe")
            require_binary(driver, binary)
            call = [str(ROOT / binary)]
        else:
            call = cargo("run", "-p", "abi_probe")
            call += profile_args(args) + locked_args(args)
            if extras:
                call.append("--")
        call += extras
        driver.run(call)

    elif name == "kernel":
        call = bash_tool("tools/kernel.bash") + ["all"] + extras
        driver.run(call, env=backend_env(None, glcc))

    elif name == "kernel-boot":
        call = bash_tool("tools/kernel-test.bash") + extras
        driver.run(call, env=backend_env(None, glcc))

    elif name == "kselftest":
        call = bash_tool("tools/kselftest.bash") + extras
        driver.run(call, env=backend_env(None, glcc))

    else:
        raise AssertionError(f"unhandled suite {name}")


def cmd_test(args: argparse.Namespace, driver: Driver) -> None:
    suites = selected_suites(args)
    if getattr(args, "cxx", False) or any(name in CXX_SUITES for name in suites):
        ensure_edg()
    if "cargo" in suites:
        run_cargo_tests(args, driver)
    external = [name for name in suites if name != "cargo"]
    if not external:
        return
    if not args.no_build:
        build_for_suites(args, driver, external)
    for name in external:
        run_suite(args, driver, name)


def cmd_bootstrap(args: argparse.Namespace, driver: Driver) -> None:
    ensure_edg()
    resolve_bash()
    if args.host_cc:
        # build.rs scrapes GLCPP_HOST_CC; cc-rs builds the bridge/runtime
        # with CXX. Keep both pointed at the same compiler.
        driver.base_env["GLCPP_HOST_CC"] = args.host_cc
        driver.base_env["CXX"] = args.host_cc

    stage1 = binary_path(args, "glcpp")
    print(f"x.py: stage1 (host C++ compiler) -> {stage1}")
    # The C++ front end turns on glcc's Cranelift feature (the EDG MIR path
    # needs it), and the Windows runtime staging compiles COFF with glcc.
    # Build the driver binary with that feature first so the staging does not
    # have to fall back on a stale native-only binary.
    build_workspace(args, driver, packages=["glcc"], features=["glcc/cranelift"])
    build_cxx(args, driver)

    current = stage1
    built: list[tuple[int, Path, Path]] = []
    for stage in range(2, args.stage + 1):
        out = BOOTSTRAP_DIR / f"stage{stage}"
        if not args.no_clean:
            remove_tree(driver, out)
        env = {
            "GLCPP": (ROOT / current).as_posix(),
            "STAGE2_OUT": (ROOT / out).as_posix(),
            "STAGE2_BACKEND": args.backend,
        }
        if args.jobs:
            env["STAGE2_JOBS"] = str(args.jobs)
        if args.host_bridge:
            env["STAGE2_HOST_BRIDGE"] = "1"
        print(f"x.py: stage{stage} ({args.backend} backend) -> {out}")
        driver.run(bash_tool("tools/stage2.bash") + ["link"], env=env)
        stage_bin = out / ("glcpp-stage2" + EXE)
        built.append((stage, out, stage_bin))
        current = stage_bin

    if args.stage >= 3 and not args.no_compare:
        for stage in range(3, args.stage + 1):
            previous = BOOTSTRAP_DIR / f"stage{stage - 1}"
            current_dir = BOOTSTRAP_DIR / f"stage{stage}"
            print(f"x.py: comparing stage{stage - 1} and stage{stage}")
            driver.run(
                bash_tool("tools/stage2-compare.bash")
                + [previous.as_posix(), current_dir.as_posix()]
            )

    if args.smoke:
        for stage, _out, stage_bin in built:
            print(f"x.py: smoke test stage{stage} ({stage_bin})")
            driver.run(bash_tool("tests/cpp/run.sh") + [(ROOT / stage_bin).as_posix()])

    if args.stage == 1:
        print("x.py: stage1 built")
    else:
        print(
            f"x.py: bootstrap finished at stage{args.stage}; "
            f"binaries under {BOOTSTRAP_DIR}"
        )


def cmd_install(args: argparse.Namespace, driver: Driver) -> None:
    env = None
    if args.no_build:
        glcc = None
        for profile in ("release", "debug"):
            candidate = ROOT / "target" / profile / ("glcc" + EXE)
            if candidate.is_file():
                glcc = candidate
                break
        if glcc is None:
            raise Failure("no built glcc to install")
        env = {"GLCC": glcc.as_posix()}
    driver.run(bash_tool("install.sh"), env=env)


def cmd_fmt(args: argparse.Namespace, driver: Driver) -> None:
    cmd = cargo("fmt", "--all")
    if args.check:
        cmd += ["--", "--check"]
    cmd += list(args.extras)
    driver.run(cmd)


def cmd_clippy(args: argparse.Namespace, driver: Driver) -> None:
    if getattr(args, "cxx", False):
        ensure_edg()
    cmd = cargo("clippy", "--workspace", "--all-targets")
    cmd += profile_args(args) + jobs_args(args) + locked_args(args)
    cmd += feature_args(build_features(args))
    cmd += ["--", *args.extras] if args.extras else []
    driver.run(cmd)


def cmd_clean(args: argparse.Namespace, driver: Driver) -> None:
    if args.bootstrap:
        for path in (
            BOOTSTRAP_DIR,
            Path("target/stage2"),
            Path("target/stage3"),
            Path("target/stage4"),
        ):
            remove_tree(driver, path)
        return
    driver.run(cargo("clean") + list(args.extras))


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print each command"
    )
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="print commands without running them",
    )
    parser.add_argument("-j", "--jobs", type=int, metavar="N", help="parallel jobs")
    parser.add_argument(
        "--locked", action="store_true", help="pass --locked to cargo"
    )


def add_backend_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cranelift",
        action="store_true",
        help="enable the Cranelift backend (for test: runs both configurations)",
    )
    parser.add_argument(
        "--template",
        action="store_true",
        help="enable the reference template backend",
    )
    parser.add_argument(
        "--cxx",
        action="store_true",
        help="include the EDG-backed glcpp (needs edg/)",
    )


def build_parser() -> argparse.ArgumentParser:
    epilog = """examples:
  ./x.py build --cranelift
  ./x.py test --cranelift
  ./x.py test c-testsuite -- --targets=x86_64
  ./x.py test cpp -- -O2
  ./x.py bootstrap
  ./x.py bootstrap --stage 4 --smoke
  ./x.py clean --bootstrap
"""
    parser = argparse.ArgumentParser(
        prog="x.py",
        description="Build, test, and bootstrap glcc.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    build = sub.add_parser(
        "build", help="build the workspace", description="Build the workspace."
    )
    add_common(build)
    build.add_argument("--release", action="store_true", help="release profile")
    add_backend_options(build)
    build.set_defaults(func=cmd_build)

    check = sub.add_parser(
        "check", help="cargo check the workspace", description="Check the workspace."
    )
    add_common(check)
    check.add_argument("--release", action="store_true", help="release profile")
    add_backend_options(check)
    check.set_defaults(func=cmd_check)

    test = sub.add_parser(
        "test",
        help="run test suites",
        description=(
            "Run test suites. With no arguments the workspace cargo tests run.\n\n"
            + "\n".join(f"  {name:<12} {desc}" for name, desc in SUITES.items())
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common(test)
    test.add_argument("suites", nargs="*", metavar="SUITE", help="suite name(s)")
    test.add_argument(
        "--suite", action="append", default=[], dest="suite_opts", metavar="NAME"
    )
    test.add_argument("--release", action="store_true", help="release profile")
    add_backend_options(test)
    test.add_argument(
        "--backends",
        metavar="LIST",
        help="comma-separated backends for external suites (native,cranelift)",
    )
    test.add_argument(
        "--no-build", action="store_true", help="use existing binaries"
    )
    test.set_defaults(func=cmd_test)

    bootstrap = sub.add_parser(
        "bootstrap",
        help="self-host EDG through a stage2/stage3 fixpoint",
        description=(
            "Build glcpp with the host compiler, then rebuild EDG's own C++ "
            "sources with the previous stage's glcpp. Stage3 compares the "
            "stage2 and stage3 objects (the bootstrap fixpoint)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_common(bootstrap)
    bootstrap.add_argument(
        "--stage",
        type=int,
        choices=(1, 2, 3, 4),
        default=3,
        help="last stage to build (default: 3)",
    )
    bootstrap.add_argument(
        "--backend",
        choices=("native", "cranelift"),
        default="native",
        help="backend used to compile EDG in each stage (default: native)",
    )
    bootstrap.add_argument(
        "--host-cc",
        metavar="CC",
        help="host C++ compiler for EDG (sets GLCPP_HOST_CC and CXX)",
    )
    bootstrap.add_argument(
        "--host-bridge",
        action="store_true",
        help="keep the bridge on the host compiler (for bisecting)",
    )
    bootstrap.add_argument(
        "--no-compare",
        action="store_true",
        help="skip the stage2/stage3 object comparison",
    )
    bootstrap.add_argument(
        "--no-clean", action="store_true", help="reuse stage directories"
    )
    bootstrap.add_argument(
        "--smoke",
        action="store_true",
        help="run the C++ corpus with each newly built stage",
    )
    bootstrap.set_defaults(func=cmd_bootstrap)

    install = sub.add_parser(
        "install", help="stage runtimes in ~/.local/lib/glcc"
    )
    add_common(install)
    install.add_argument(
        "--no-build",
        action="store_true",
        help="pass an existing glcc to install.sh instead of rebuilding",
    )
    install.set_defaults(func=cmd_install)

    fmt = sub.add_parser("fmt", help="run cargo fmt")
    add_common(fmt)
    fmt.add_argument("--check", action="store_true", help="check only")
    fmt.set_defaults(func=cmd_fmt)

    clippy = sub.add_parser("clippy", help="run cargo clippy")
    add_common(clippy)
    clippy.add_argument("--release", action="store_true", help="release profile")
    add_backend_options(clippy)
    clippy.set_defaults(func=cmd_clippy)

    clean = sub.add_parser("clean", help="remove build artifacts")
    add_common(clean)
    clean.add_argument(
        "--bootstrap",
        action="store_true",
        help="remove only bootstrap/stage directories",
    )
    clean.set_defaults(func=cmd_clean)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extras: list[str] = []
    if "--" in argv:
        split = argv.index("--")
        argv, extras = argv[:split], argv[split + 1 :]

    parser = build_parser()
    args = parser.parse_args(argv)
    args.extras = extras
    driver = Driver(args)
    try:
        args.func(args, driver)
    except Failure as error:
        print(f"x.py: error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("x.py: interrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
