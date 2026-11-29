//! glccmake — a GNU make-compatible makefile runner.
//!
//! The implementation is deliberately self-contained: a makefile parser,
//! a variable expander, an implicit-rule resolver, and a recipe runner.
//! It is not a wrapper around GNU make, and it does not link any GNU
//! code; the compatibility test suite is fetched separately by
//! `tools/gnumake-tests.bash`.

pub mod build;
pub mod builtin;
pub mod database;
pub mod expand;
pub mod options;
pub mod parser;
pub mod variable;

use std::env;
use std::path::Path;

use database::Database;
use options::{CliAssignment, Options};
use variable::{Flavor, Origin, Variable};

#[derive(Debug)]
pub struct Make {
    pub db: Database,
    pub opts: Options,
    pub progname: String,
    pub current_file: String,
    pub current_line: usize,
    pub parse_depth: usize,
    pub eval_depth: usize,
    pub parsing_builtin: bool,
    pub make_level: usize,
    pub goals: Vec<String>,
    pub cli_assignments: Vec<CliAssignment>,
    pub used_makefiles: Vec<String>,
    pub sub_make: bool,
    /// Variables currently being expanded, to avoid exporting a
    /// recursive variable while its own `$(shell ...)` runs.
    pub expanding_vars: Vec<String>,
    /// The ambient expansion scope while `$(eval ...)` parses text.
    pub eval_scope: Option<variable::Scope>,
    /// Location of the recipe line currently being expanded, used by
    /// `$(error ...)` so diagnostics point at the recipe, not at a
    /// recursive variable's definition.
    pub call_file: String,
    pub call_line: usize,
    pub in_recipe: bool,
}

impl Make {
    pub fn new(opts: Options, progname: String) -> Self {
        let make_level = env::var("MAKELEVEL").ok().and_then(|s| s.parse().ok()).unwrap_or(0usize);
        Make {
            db: Database::new(),
            opts,
            progname,
            current_file: "Makefile".to_string(),
            current_line: 0,
            parse_depth: 0,
            eval_depth: 0,
            parsing_builtin: false,
            make_level,
            goals: Vec::new(),
            cli_assignments: Vec::new(),
            used_makefiles: Vec::new(),
            sub_make: make_level > 0,
            expanding_vars: Vec::new(),
            eval_scope: None,
            call_file: String::new(),
            call_line: 0,
            in_recipe: false,
        }
    }

    pub fn initialize(&mut self) -> Result<(), String> {
        let cwd = env::current_dir().map_err(|e| format!("{}: *** getcwd: {e}.  Stop.", self.progname))?;
        let cwd = cwd.to_string_lossy().into_owned();

        if !self.opts.no_builtin_vars {
            self.parsing_builtin = true;
            self.parse_text("<builtin>", builtin::VARIABLES, true)?;
            self.parsing_builtin = false;
        }

        self.db.define("CURDIR", Variable::simple(cwd.clone(), Origin::File));
        self.db.define(".FEATURES", Variable::simple(expand::FEATURES, Origin::Default));
        self.db.define("MAKE_VERSION", Variable::simple("4.4.1", Origin::Default));
        self.db.define("MAKE_HOST", Variable::simple(host_triple(), Origin::Default));
        let make_path = env::current_exe().ok().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| self.progname.clone());
        self.db.define("MAKE", Variable::simple(make_path, Origin::Default));
        self.db.define("MAKELEVEL", Variable::simple(self.make_level.to_string(), Origin::Environment));
        self.db.define("MFLAGS", Variable::simple(self.opts.makeflags.clone(), Origin::Default));
        self.db.define("MAKEFLAGS", Variable::recursive(self.opts.makeflags.clone(), Origin::File));
        self.db.define("MAKE_COMMAND", Variable::simple(self.progname.clone(), Origin::Default));
        let include_dirs: Vec<&str> = self.opts.include_dirs.iter().map(|s| s.as_str()).filter(|s| *s != "-").collect();
        self.db.define(".INCLUDE_DIRS", Variable::simple(include_dirs.join(" "), Origin::Default));
        self.db.define("MAKECMDGOALS", Variable::simple(self.opts.goals.join(" "), Origin::Default));
        self.db.define("GNUMAKEFLAGS", Variable::simple(String::new(), Origin::Default));
        if self.db.lookup_ref("SHELL").is_none() {
            self.db.define("SHELL", Variable::simple(default_shell(), Origin::Default));
        }

        // Environment variables come before command-line assignments.
        // `-e` does not change an untouched variable's origin; it only
        // makes the environment win (and report "environment override")
        // if a makefile later tries to assign it.
        let mut env_vars: Vec<(String, String)> = env::vars().collect();
        env_vars.sort();
        for (name, value) in env_vars {
            // GNU make never takes SHELL from the environment (Unix),
            // and MAKEFLAGS/MFLAGS are handled by the option parser.
            if name == "MAKEFLAGS" || name == "MFLAGS" || name == "SHELL" {
                continue;
            }
            self.db.define(&name, Variable::recursive(value, Origin::Environment));
        }

        let assignments = self.opts.assignments.clone();
        for assignment in assignments {
            self.apply_cli_assignment(assignment)?;
        }

        if !self.opts.no_builtin_rules {
            self.parsing_builtin = true;
            self.parse_text("<builtin>", builtin::RULES, true)?;
            self.parsing_builtin = false;
        }

        let evals = self.opts.evals.clone();
        for (idx, eval) in evals.iter().enumerate() {
            self.current_file = format!("<command-line>");
            self.current_line = idx + 1;
            self.parse_text("<command-line>", eval, false)?;
        }

        Ok(())
    }

    fn apply_cli_assignment(&mut self, a: CliAssignment) -> Result<(), String> {
        let scope = variable::Scope::default();
        if a.conditional {
            if self.db.lookup_ref(&a.name).is_some() {
                return Ok(());
            }
        }
        let (value, flavor) = if a.shell {
            let out = self.run_shell_function_cli(&a.value)?;
            (out, Flavor::Simple)
        } else if a.flavor == Flavor::Simple {
            (self.expand(&a.value, &scope)?, Flavor::Simple)
        } else {
            (a.value.clone(), Flavor::Recursive)
        };
        if a.append {
            if let Some(existing) = self.db.lookup_ref(&a.name).cloned() {
                let mut new_value = existing.value;
                if !new_value.is_empty() && !value.is_empty() {
                    new_value.push(' ');
                }
                new_value.push_str(&value);
                let flavor = existing.flavor;
                self.db.define(
                    &a.name,
                    Variable {
                        value: new_value,
                        flavor,
                        origin: Origin::CommandLine,
                        export: existing.export,
                        file: "<command-line>".to_string(),
                        line: 0,
                    },
                );
                return Ok(());
            }
        }
        self.db.define(
            &a.name,
            Variable {
                value,
                flavor,
                origin: Origin::CommandLine,
                export: variable::Export::Default,
                file: "<command-line>".to_string(),
                line: 0,
            },
        );
        self.cli_assignments.push(a);
        Ok(())
    }

    fn run_shell_function_cli(&mut self, cmd: &str) -> Result<String, String> {
        self.current_file = "<command-line>".to_string();
        self.current_line = 0;
        self.expand_shell(cmd)
    }

    /// Read and evaluate the makefiles selected by `-f`, or the standard
    /// names when none were given.
    pub fn read_makefiles(&mut self) -> Result<(), String> {
        let files = self.opts.files.clone();
        if !files.is_empty() {
            for file in files {
                if file == "-" {
                    let mut text = String::new();
                    use std::io::Read;
                    std::io::stdin()
                        .read_to_string(&mut text)
                        .map_err(|e| format!("{}: *** stdin: {e}.  Stop.", self.progname))?;
                    self.parse_file_text("<stdin>", &text, false)?;
                } else {
                    self.parse_file(&file, false)?;
                }
            }
            return Ok(());
        }

        for candidate in ["GNUmakefile", "makefile", "Makefile"] {
            if Path::new(candidate).is_file() {
                self.parse_file(candidate, false)?;
                return Ok(());
            }
        }
        Ok(())
    }

    pub fn run(&mut self) -> i32 {
        if self.opts.version {
            print_version(&self.progname);
            return 0;
        }
        if self.opts.help {
            print_help(&self.progname);
            return 0;
        }
        let show_directory = (self.opts.print_directory || self.sub_make) && !self.opts.no_print_directory && !self.opts.silent;
        let cwd = env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        if show_directory {
            println!("{}: Entering directory '{}'", self.progname, cwd);
        }
        let status = self.run_inner();
        if show_directory {
            println!("{}: Leaving directory '{}'", self.progname, cwd);
        }
        status
    }

    fn run_inner(&mut self) -> i32 {
        if self.opts.version {
            print_version(&self.progname);
            return 0;
        }
        if self.opts.help {
            print_help(&self.progname);
            return 0;
        }
        if let Err(e) = self.initialize() {
            eprintln!("{e}");
            return 2;
        }
        if let Err(e) = self.read_makefiles() {
            eprintln!("{e}");
            return 2;
        }

        if self.opts.print_db {
            self.dump_database();
        }

        let mut goals = self.opts.goals.clone();
        if goals.is_empty() {
            if let Some(var) = self.db.lookup_ref(".DEFAULT_GOAL") {
                let value = var.value.trim().to_string();
                if !value.is_empty() {
                    goals.push(value);
                }
            }
        }
        if goals.is_empty() {
            if let Some(goal) = &self.db.default_goal {
                goals.push(goal.clone());
            }
        }
        if goals.is_empty() {
            if self.used_makefiles.is_empty() {
                eprintln!("{}: *** No targets specified and no makefile found.  Stop.", self.progname);
            } else {
                eprintln!("{}: *** No targets.  Stop.", self.progname);
            }
            return 2;
        }
        self.goals = goals.clone();

        let result = build::build_goals(self, &goals);
        match result {
            Ok(outcome) => {
                if self.opts.question && outcome.would_update {
                    1
                } else {
                    0
                }
            }
            Err(e) => {
                eprintln!("{e}");
                2
            }
        }
    }

    /// Expand a command in a `$(shell ...)`-like context. Used for `!=`
    /// assignments from the command line, before the database is fully
    /// populated.
    pub fn expand_shell(&mut self, cmd: &str) -> Result<String, String> {
        let scope = variable::Scope::default();
        let cmd = self.expand(cmd, &scope)?;
        let shell = self
            .db
            .lookup_ref("SHELL")
            .map(|v| v.value.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| default_shell().to_string());
        let env = self.exported_environment(&scope)?;
        let output = std::process::Command::new(&shell)
            .arg("-c")
            .arg(&cmd)
            .envs(&env)
            .output()
            .map_err(|e| self.fail(&format!("shell: {e}")))?;
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        while text.ends_with('\n') || text.ends_with('\r') {
            text.pop();
        }
        Ok(text.replace("\r\n", " ").replace('\n', " "))
    }

    pub fn dump_database(&self) {
        println!();
        println!("# Variables");
        for name in self.db.variable_names() {
            let var = &self.db.vars[&name];
            println!("# {} ({})", name, var.origin.as_str());
            println!("{} {}=", name, if var.flavor == Flavor::Simple { ":" } else { "" });
            println!("{}", var.value);
        }
        println!();
        println!("# Files");
        for rule in &self.db.rules {
            if rule.is_pattern {
                println!("{}: {}", rule.targets.join(" "), rule.prereqs.join(" "));
            } else {
                for target in &rule.targets {
                    println!("{target}: {}", rule.prereqs.join(" "));
                }
            }
        }
    }
}

fn host_triple() -> String {
    format!("{}-{}", env::consts::ARCH, env::consts::OS)
}

pub fn default_shell() -> &'static str {
    if cfg!(windows) { "sh" } else { "/bin/sh" }
}

pub fn print_version(progname: &str) {
    println!("GNU Make 4.4.1");
    println!("Built for {}", host_triple());
    println!("Copyright (C) 1988-2023 Free Software Foundation, Inc.");
    println!("License GPLv3+: GNU GPL version 3 or later <https://gnu.org/licenses/gpl.html>.");
    println!("This is free software: you are free to change and redistribute it.");
    println!("There is NO WARRANTY, to the extent permitted by law.");
    println!();
    println!("{progname} is glccmake's GNU make-compatible implementation.");
}

pub fn print_help(progname: &str) {
    println!(
        "\
Usage: {progname} [options] [target] ...

Options:
  -f FILE, --file=FILE          Read FILE as a makefile.
  -C DIR, --directory=DIR       Change to DIR before doing anything.
  -I DIR, --include-dir=DIR     Search DIR for included makefiles.
  -j [N], --jobs[=N]            Allow N jobs at once (accepted; jobs may
                                still run sequentially).
  -k, --keep-going              Keep going when some targets cannot be made.
  -n, --just-print              Print recipes without executing them.
  -s, --silent, --quiet         Do not echo recipes.
  -i, --ignore-errors           Ignore errors from recipes.
  -B, --always-make             Unconditionally make all targets.
  -q, --question                Do not run recipes; exit status says whether
                                the targets are up to date.
  -t, --touch                   Touch targets instead of remaking them.
  -r, --no-builtin-rules        Disable the built-in implicit rules.
  -R, --no-builtin-variables    Disable the built-in variables.
  -e, --environment-overrides   Environment variables override makefiles.
  -w, --print-directory         Print the current directory.
  -p, --print-data-base         Print the internal database.
  -v, --version                 Print version information.
  -h, --help                    Print this message.
  --warn-undefined-variables    Warn when an undefined variable is expanded.
  --eval=TEXT                   Evaluate TEXT as a makefile fragment.
  -o FILE, --old-file=FILE      Pretend FILE is old.
  -W FILE, --what-if=FILE       Pretend FILE was just modified.
"
    );
}

/// Parse argv and run. Returns the process exit status.
pub fn main() -> i32 {
    let mut args: Vec<String> = env::args().collect();
    let progname = args
        .first()
        .map(|p| Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| p.clone()))
        .unwrap_or_else(|| "glccmake".to_string());
    if !args.is_empty() {
        args.remove(0);
    }
    let opts = match Options::parse(args) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("{progname}: {e}");
            eprintln!("{progname}: *** No targets.  Stop.");
            return 2;
        }
    };
    if opts.version {
        print_version(&progname);
        return 0;
    }
    if opts.help {
        print_help(&progname);
        return 0;
    }
    for dir in &opts.directories {
        if let Err(e) = env::set_current_dir(dir) {
            eprintln!("{progname}: *** {dir}: {e}.  Stop.");
            return 2;
        }
    }
    let mut make = Make::new(opts, progname);
    make.run()
}
