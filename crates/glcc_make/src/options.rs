//! Command-line and environment option handling.
//!
//! The parser is hand-written rather than derived from a crate so that
//! option clustering (`-nsk`, `-j4`, `-f-`) and GNU make's "assignments
//! are operands too" rule behave exactly like the real tool.

use crate::variable::Flavor;

#[derive(Debug, Clone)]
pub struct CliAssignment {
    pub name: String,
    pub value: String,
    pub flavor: Flavor,
    pub append: bool,
    pub conditional: bool,
    pub shell: bool,
}

#[derive(Debug, Clone, Default)]
pub struct Options {
    pub files: Vec<String>,
    pub directories: Vec<String>,
    pub include_dirs: Vec<String>,
    pub goals: Vec<String>,
    pub assignments: Vec<CliAssignment>,
    pub evals: Vec<String>,
    pub old_files: Vec<String>,
    pub new_files: Vec<String>,

    pub always_make: bool,
    pub print_only: bool,
    pub silent: bool,
    pub keep_going: bool,
    pub ignore_errors: bool,
    pub question: bool,
    pub touch: bool,
    pub print_db: bool,
    pub no_builtin_rules: bool,
    pub no_builtin_vars: bool,
    pub environment_overrides: bool,
    pub warn_undefined: bool,
    pub check_symlink_times: bool,
    pub print_directory: bool,
    pub no_print_directory: bool,
    pub trace: bool,
    pub debug: String,
    pub jobs: usize,
    pub load_average: Option<f64>,
    pub output_sync: Option<String>,
    pub shuffle: Option<String>,
    pub version: bool,
    pub help: bool,
    pub makeflags: String,
    pub jobserver_auth: Option<String>,
    /// Original command-line variable assignments, for `MAKEFLAGS --`.
    pub command_vars: Vec<String>,
}

impl Options {
    pub fn parse(args: Vec<String>) -> Result<Options, String> {
        let mut opts = Options { jobs: 1, ..Options::default() };
        let env_makeflags = std::env::var("MAKEFLAGS").unwrap_or_default();
        let mut all = Vec::new();
        if !env_makeflags.trim().is_empty() {
            all.extend(split_makeflags(&env_makeflags));
        }
        all.extend(args);

        let mut i = 0;
        let mut end_of_options = false;
        while i < all.len() {
            let arg = all[i].clone();
            i += 1;

            if end_of_options {
                opts.add_operand(&arg)?;
                continue;
            }
            if arg == "--" {
                end_of_options = true;
                continue;
            }
            if !arg.starts_with('-') || arg == "-" {
                opts.add_operand(&arg)?;
                continue;
            }
            if let Some(long) = arg.strip_prefix("--") {
                opts.parse_long(long, &all, &mut i)?;
                continue;
            }

            // Short option cluster. Options that take an argument consume
            // the rest of the cluster, or the next argv entry.
            let chars: Vec<char> = arg[1..].chars().collect();
            let mut j = 0;
            while j < chars.len() {
                let c = chars[j];
                j += 1;
                let rest: String = chars[j..].iter().collect();
                match c {
                    'f' | 'C' | 'I' | 'o' | 'W' => {
                        let value = if !rest.is_empty() {
                            j = chars.len();
                            rest
                        } else {
                            take_arg(&all, &mut i, c)?
                        };
                        match c {
                            'f' => opts.files.push(value),
                            'C' => opts.directories.push(value),
                            'I' => opts.include_dirs.push(value),
                            'o' => opts.old_files.push(value),
                            'W' => opts.new_files.push(value),
                            _ => unreachable!(),
                        }
                    }
                    'j' => {
                        // The argument is optional and may be attached
                        // (`-j4`) or a separate numeric word.
                        let value = if !rest.is_empty() {
                            j = chars.len();
                            Some(rest)
                        } else if all.get(i).is_some_and(|a| a.chars().all(|c| c.is_ascii_digit())) {
                            let value = all[i].clone();
                            i += 1;
                            Some(value)
                        } else {
                            None
                        };
                        opts.jobs = match value {
                            Some(v) if !v.is_empty() => v.parse().map_err(|_| "the `-j' option requires a positive integer argument")?,
                            _ => usize::MAX,
                        };
                        if opts.jobs == 0 {
                            opts.jobs = usize::MAX;
                        }
                    }
                    'L' => opts.check_symlink_times = true,
                    'l' => {
                        let value = if !rest.is_empty() {
                            j = chars.len();
                            Some(rest)
                        } else if all.get(i).is_some_and(|a| a.parse::<f64>().is_ok()) {
                            let value = all[i].clone();
                            i += 1;
                            Some(value)
                        } else {
                            None
                        };
                        if let Some(value) = value {
                            opts.load_average = Some(value.parse().map_err(|_| format!("invalid load average `{value}`"))?);
                        }
                    }
                    'b' | 'm' => {}
                    'd' => opts.debug = "all".to_string(),
                    'e' => opts.environment_overrides = true,
                    'h' => opts.help = true,
                    'i' => opts.ignore_errors = true,
                    'k' => opts.keep_going = true,
                    'n' => opts.print_only = true,
                    'p' => opts.print_db = true,
                    'q' => opts.question = true,
                    'r' => opts.no_builtin_rules = true,
                    'R' => opts.no_builtin_vars = true,
                    's' => opts.silent = true,
                    't' => opts.touch = true,
                    'v' => opts.version = true,
                    'w' => {
                        opts.print_directory = true;
                        opts.no_print_directory = false;
                    }
                    'O' => {
                        if !rest.is_empty() {
                            opts.output_sync = Some(rest.clone());
                            j = chars.len();
                        } else {
                            opts.output_sync = Some("target".to_string());
                        }
                    }
                    'S' => opts.keep_going = false,
                    other => return Err(format!("invalid option -- '{other}'")),
                }
            }
        }

        opts.makeflags = opts.compose_makeflags();
        Ok(opts)
    }

    fn parse_long(&mut self, long: &str, argv: &[String], i: &mut usize) -> Result<(), String> {
        let (name, value) = match long.split_once('=') {
            Some((n, v)) => (n, Some(v.to_string())),
            None => (long, None),
        };
        let mut need = |value: Option<String>| -> Result<String, String> {
            match value {
                Some(v) => Ok(v),
                None => take_arg(argv, i, '-'),
            }
        };
        match name {
            "always-make" => self.always_make = true,
            "directory" => self.directories.push(need(value)?),
            "file" | "makefile" => self.files.push(need(value)?),
            "include-dir" => self.include_dirs.push(need(value)?),
            "jobs" => {
                self.jobs = match value {
                    Some(v) if !v.is_empty() => v.parse().map_err(|_| "the `--jobs' option requires a positive integer argument")?,
                    _ => usize::MAX,
                };
                if self.jobs == 0 {
                    self.jobs = usize::MAX;
                }
            }
            "load-average" | "max-load" => {
                if let Some(v) = value {
                    self.load_average = Some(v.parse().map_err(|_| format!("invalid load average `{v}`"))?);
                }
            }
            "eval" => self.evals.push(need(value)?),
            "old-file" | "assume-old" => self.old_files.push(need(value)?),
            "new-file" | "assume-new" | "what-if" => self.new_files.push(need(value)?),
            "dry-run" | "just-print" | "recon" => self.print_only = true,
            "silent" | "quiet" => self.silent = true,
            "no-silent" => self.silent = false,
            "keep-going" => self.keep_going = true,
            "no-keep-going" | "stop" => self.keep_going = false,
            "ignore-errors" => self.ignore_errors = true,
            "no-ignore-errors" => self.ignore_errors = false,
            "question" => self.question = true,
            "touch" => self.touch = true,
            "print-data-base" => self.print_db = true,
            "no-builtin-rules" => self.no_builtin_rules = true,
            "no-builtin-variables" => self.no_builtin_vars = true,
            "environment-overrides" => self.environment_overrides = true,
            "warn-undefined-variables" => self.warn_undefined = true,
            "print-directory" => {
                self.print_directory = true;
                self.no_print_directory = false;
            }
            "no-print-directory" => {
                self.no_print_directory = true;
                self.print_directory = false;
            }
            "trace" => self.trace = true,
            "debug" => self.debug = value.unwrap_or_else(|| "basic".to_string()),
            "output-sync" => self.output_sync = Some(value.unwrap_or_else(|| "target".to_string())),
            "shuffle" => self.shuffle = Some(value.unwrap_or_else(|| "random".to_string())),
            "jobserver-auth" | "jobserver-fds" => self.jobserver_auth = Some(need(value)?),
            "version" => self.version = true,
            "help" => self.help = true,
            // Accepted and ignored: these only affect diagnostics or
            // features implemented by GNU make's runtime (Guile, load).
            "no-warn-undefined-variables" => self.warn_undefined = false,
            "no-print-data-base" => self.print_db = false,
            "check-symlink-times" => self.check_symlink_times = true,
            "no-check-symlink-times" => self.check_symlink_times = false,
            "sync-mutex" => {}
            "no-sync-mutex" => {}
            _ => {
                // GNU make also accepts a small set of aliases for
                // compatibility with older releases. Unknown long
                // options are errors, as they are in GNU make.
                return Err(format!("unrecognized option '--{name}'"));
            }
        }
        Ok(())
    }

    fn add_operand(&mut self, arg: &str) -> Result<(), String> {
        if let Some(assign) = parse_cli_assignment(arg) {
            self.command_vars.push(arg.to_string());
            self.assignments.push(assign);
        } else {
            self.goals.push(arg.to_string());
        }
        Ok(())
    }

    /// Merge flags from a makefile assignment to MAKEFLAGS into the
    /// active option set, then regenerate the canonical MAKEFLAGS text.
    /// GNU make never discards command-line flags because a makefile
    /// assigns to MAKEFLAGS.
    pub fn apply_makeflags_value(&mut self, value: &str) {
        let tokens = split_makeflags(value);
        let mut i = 0;
        while i < tokens.len() {
            let token = tokens[i].clone();
            i += 1;
            if let Some(long) = token.strip_prefix("--") {
                let (name, value) = match long.split_once('=') {
                    Some((n, v)) => (n, Some(v.to_string())),
                    None => (long, None),
                };
                match name {
                    "trace" => self.trace = true,
                    "warn-undefined-variables" => self.warn_undefined = true,
                    "no-print-directory" => {
                        self.no_print_directory = true;
                        self.print_directory = false;
                    }
                    "print-directory" => {
                        self.print_directory = true;
                        self.no_print_directory = false;
                    }
                    "silent" | "quiet" => self.silent = true,
                    "no-silent" => self.silent = false,
                    "keep-going" => self.keep_going = true,
                    "ignore-errors" => self.ignore_errors = true,
                    "question" => self.question = true,
                    "touch" => self.touch = true,
                    "always-make" => self.always_make = true,
                    "environment-overrides" => self.environment_overrides = true,
                    "no-builtin-rules" => self.no_builtin_rules = true,
                    "no-builtin-variables" => self.no_builtin_vars = true,
                    "debug" => self.debug = value.unwrap_or_else(|| "basic".to_string()),
                    "output-sync" => self.output_sync = Some(value.unwrap_or_else(|| "target".to_string())),
                    _ => {}
                }
                continue;
            }
            if !token.starts_with('-') || token == "-" {
                continue;
            }
            let chars: Vec<char> = token[1..].chars().collect();
            let mut j = 0;
            while j < chars.len() {
                let c = chars[j];
                j += 1;
                let rest: String = chars[j..].iter().collect();
                match c {
                    'I' | 'l' | 'j' | 'O' => {
                        let value = if !rest.is_empty() {
                            j = chars.len();
                            rest
                        } else {
                            // MAKEFLAGS is whitespace-separated, so an
                            // argument-taking option may have its value
                            // as the next token.
                            if i < tokens.len() && !tokens[i].starts_with('-') {
                                let v = tokens[i].clone();
                                i += 1;
                                v
                            } else {
                                String::new()
                            }
                        };
                        match c {
                            'I' => {
                                if !self.include_dirs.contains(&value) {
                                    self.include_dirs.push(value);
                                }
                            }
                            'l' => self.load_average = value.parse().ok(),
                            'j' => self.jobs = if value.is_empty() { usize::MAX } else { value.parse().unwrap_or(usize::MAX) },
                            'O' => self.output_sync = Some(if value.is_empty() { "target".to_string() } else { value }),
                            _ => unreachable!(),
                        }
                    }
                    'B' => self.always_make = true,
                    'd' => self.debug = "all".to_string(),
                    'e' => self.environment_overrides = true,
                    'i' => self.ignore_errors = true,
                    'L' => self.check_symlink_times = true,
                    'k' => self.keep_going = true,
                    'n' => self.print_only = true,
                    'q' => self.question = true,
                    'r' => self.no_builtin_rules = true,
                    'R' => self.no_builtin_vars = true,
                    's' => self.silent = true,
                    't' => self.touch = true,
                    'w' => {
                        self.print_directory = true;
                        self.no_print_directory = false;
                    }
                    _ => {}
                }
            }
        }
        self.makeflags = self.compose_makeflags();
    }

    fn compose_makeflags(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        // GNU make groups single-letter options into one word without a
        // leading dash; options that take arguments keep their spelling.
        let mut letters = String::new();
        if self.always_make {
            letters.push('B');
        }
        if !self.debug.is_empty() {
            letters.push('d');
        }
        if self.environment_overrides {
            letters.push('e');
        }
        if self.ignore_errors {
            letters.push('i');
        }
        if self.check_symlink_times {
            letters.push('L');
        }
        if self.keep_going {
            letters.push('k');
        }
        if self.print_only {
            letters.push('n');
        }
        if self.question {
            letters.push('q');
        }
        if self.no_builtin_rules {
            letters.push('r');
        }
        if self.no_builtin_vars {
            letters.push('R');
        }
        if self.silent {
            letters.push('s');
        }
        if self.touch {
            letters.push('t');
        }
        if self.print_directory {
            letters.push('w');
        }
        let has_letters = !letters.is_empty();
        if has_letters {
            parts.push(letters);
        }
        let mut seen_dirs = std::collections::HashSet::new();
        for dir in &self.include_dirs {
            if seen_dirs.insert(dir.clone()) {
                parts.push(format!("-I{dir}"));
            }
        }
        if let Some(load) = self.load_average {
            parts.push(format!("-l{load}"));
        }
        if self.jobs != 1 {
            parts.push(if self.jobs == usize::MAX { "-j".to_string() } else { format!("-j{}", self.jobs) });
        }
        if let Some(sync) = &self.output_sync {
            parts.push(format!("--output-sync={sync}"));
        }
        if self.trace {
            parts.push("--trace".to_string());
        }
        if self.warn_undefined {
            parts.push("--warn-undefined-variables".to_string());
        }
        if self.no_print_directory {
            parts.push("--no-print-directory".to_string());
        }
        if !self.debug.is_empty() && self.debug != "all" {
            parts.push(format!("--debug={}", self.debug));
        }
        if let Some(auth) = &self.jobserver_auth {
            parts.push(format!("--jobserver-auth={auth}"));
        }
        if !self.command_vars.is_empty() {
            parts.push("--".to_string());
            // GNU lists command-line variable assignments in reverse
            // order in MAKEFLAGS.
            parts.extend(self.command_vars.iter().rev().cloned());
        }
        if parts.is_empty() {
            return String::new();
        }
        // GNU's canonical form has a leading space when there is no
        // single-letter flag word.
        if !has_letters { format!(" {}", parts.join(" ")) } else { parts.join(" ") }
    }
}

fn take_arg(argv: &[String], i: &mut usize, opt: char) -> Result<String, String> {
    if *i >= argv.len() {
        return Err(format!("option requires an argument -- '{opt}'"));
    }
    let value = argv[*i].clone();
    *i += 1;
    Ok(value)
}

/// Split the value of MAKEFLAGS. GNU make allows both `-abc` clusters
/// and long options; quoted values are not part of MAKEFLAGS in
/// practice, so a simple whitespace split is sufficient here.
fn split_makeflags(s: &str) -> Vec<String> {
    let mut words: Vec<String> = s.split_whitespace().map(str::to_string).collect();
    if let Some(first) = words.first_mut() {
        // GNU make's normal form puts the single-letter flags in a word
        // without a leading dash (`erR`, `w`, ...). Accept both forms.
        if !first.starts_with('-') && !first.contains('=') && !first.is_empty() && first.chars().all(|c| c.is_ascii_alphabetic()) {
            *first = format!("-{first}");
        }
    }
    words
}

pub fn parse_cli_assignment(arg: &str) -> Option<CliAssignment> {
    let (name, op, value) = split_assignment(arg)?;
    let name = name.trim();
    if name.is_empty() || name.contains(char::is_whitespace) || name.contains(':') || name.contains('#') {
        return None;
    }
    let (flavor, append, conditional, shell) = match op {
        "=" => (Flavor::Recursive, false, false, false),
        ":=" | "::=" | ":::=" => (Flavor::Simple, false, false, false),
        "+=" => (Flavor::Recursive, true, false, false),
        "?=" => (Flavor::Recursive, false, true, false),
        "!=" => (Flavor::Simple, false, false, true),
        _ => return None,
    };
    Some(CliAssignment {
        name: name.to_string(),
        value: value.to_string(),
        flavor,
        append,
        conditional,
        shell,
    })
}

/// Find a top-level assignment operator. `$(...)` and `${...}` are
/// skipped so that values such as `$(subst a=b,c)` do not confuse the
/// parser. Returns the operator spelling and the byte offset.
pub fn split_assignment(s: &str) -> Option<(&str, &'static str, &str)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' if i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') => {
                let open = bytes[i + 1];
                let close = if open == b'(' { b')' } else { b'}' };
                i += 2;
                let mut depth = 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == open {
                        depth += 1;
                    } else if bytes[i] == close {
                        depth -= 1;
                    }
                    i += 1;
                }
            }
            b'#' => break,
            b'=' => {
                let start = i;
                if i > 0 {
                    match bytes[i - 1] {
                        b':' => {
                            if i > 2 && bytes[i - 2] == b':' && bytes[i - 3] == b':' {
                                return Some((&s[..i - 3], ":::=", &s[i + 1..]));
                            }
                            if i > 1 && bytes[i - 2] == b':' {
                                return Some((&s[..i - 2], "::=", &s[i + 1..]));
                            }
                            return Some((&s[..i - 1], ":=", &s[i + 1..]));
                        }
                        b'?' => return Some((&s[..i - 1], "?=", &s[i + 1..])),
                        b'+' => return Some((&s[..i - 1], "+=", &s[i + 1..])),
                        b'!' => return Some((&s[..i - 1], "!=", &s[i + 1..])),
                        _ => {}
                    }
                }
                return Some((&s[..start], "=", &s[i + 1..]));
            }
            _ => i += 1,
        }
    }
    None
}

/// Locate a top-level colon (used to separate rule targets from
/// prerequisites). The `&:` grouped-target marker and `::` double-colon
/// separator are reported via the returned tuple.
pub fn find_rule_colon(s: &str) -> Option<(usize, bool, bool)> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' if i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') => {
                let open = bytes[i + 1];
                let close = if open == b'(' { b')' } else { b'}' };
                i += 2;
                let mut depth = 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == open {
                        depth += 1;
                    } else if bytes[i] == close {
                        depth -= 1;
                    }
                    i += 1;
                }
            }
            b'#' => return None,
            b':' => {
                let double = i + 1 < bytes.len() && bytes[i + 1] == b':';
                let grouped = i > 0 && bytes[i - 1] == b'&';
                return Some((i, double, grouped));
            }
            _ => i += 1,
        }
    }
    None
}

/// Find a top-level semicolon, which starts an inline recipe.
pub fn find_top_semicolon(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' if i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') => {
                let open = bytes[i + 1];
                let close = if open == b'(' { b')' } else { b'}' };
                i += 2;
                let mut depth = 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == open {
                        depth += 1;
                    } else if bytes[i] == close {
                        depth -= 1;
                    }
                    i += 1;
                }
            }
            b'#' => return None,
            b';' => return Some(i),
            _ => i += 1,
        }
    }
    None
}
