//! Variable expansion and GNU make's built-in functions.
//!
//! Expansion is performed on demand, which is what makes recursive
//! variables recursive: the stored text is re-expanded in the scope in
//! which it is used, not where it was defined.

use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::Make;
use crate::variable::{Flavor, Origin, Scope, Variable};

pub const FEATURES: &str = "target-specific order-only second-expansion else-if \
    shortest-stem undefine oneshell nocomment grouped-target extra-prereqs \
    notintermediate shell-export check-symlink";

impl Make {
    pub fn fail(&self, msg: &str) -> String {
        format!("{}:{}: *** {}.  Stop.", self.current_file, self.current_line, msg)
    }

    pub fn warn(&self, msg: &str) {
        eprintln!("{}:{}: warning: {}", self.current_file, self.current_line, msg);
    }

    pub fn expand(&mut self, text: &str, scope: &Scope) -> Result<String, String> {
        let mut out = String::with_capacity(text.len());
        self.expand_into(text, scope, &mut out)?;
        Ok(out)
    }

    fn expand_into(&mut self, text: &str, scope: &Scope, out: &mut String) -> Result<(), String> {
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] != b'$' {
                out.push(bytes[i] as char);
                i += 1;
                continue;
            }
            if i + 1 >= bytes.len() {
                out.push('$');
                break;
            }
            match bytes[i + 1] {
                b'$' => {
                    out.push('$');
                    i += 2;
                }
                b'(' | b'{' => {
                    let open = bytes[i + 1];
                    let close = if open == b'(' { b')' } else { b'}' };
                    let start = i + 2;
                    let mut depth = 1usize;
                    let mut j = start;
                    while j < bytes.len() {
                        if bytes[j] == open {
                            depth += 1;
                        } else if bytes[j] == close {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        j += 1;
                    }
                    if depth != 0 {
                        return Err(self.fail("unterminated variable reference"));
                    }
                    let inner = &text[start..j];
                    let value = self.expand_reference(inner, scope)?;
                    out.push_str(&value);
                    i = j + 1;
                }
                other => {
                    let name = (other as char).to_string();
                    out.push_str(&self.expand_variable(&name, scope)?);
                    i += 2;
                }
            }
        }
        Ok(())
    }

    fn expand_reference(&mut self, inner: &str, scope: &Scope) -> Result<String, String> {
        // A function call is recognized by a known name followed by
        // whitespace. A bare word is always a variable reference.
        if let Some((name, rest)) = split_function_call(inner) {
            if is_function(name) {
                return self.call_function(name, rest, scope);
            }
        }

        if let Some((name, pattern, replacement)) = split_substitution_ref(inner) {
            let name = self.expand(name, scope)?;
            let value = self.expand_variable(&name, scope)?;
            let pattern = self.expand(pattern, scope)?;
            let replacement = self.expand(replacement, scope)?;
            let mut words = Vec::new();
            for word in split_words(&value) {
                words.push(subst_reference(&pattern, &replacement, word));
            }
            return Ok(words.join(" "));
        }

        let name = self.expand(inner, scope)?;
        self.expand_variable(&name, scope)
    }

    fn expand_variable(&mut self, name: &str, scope: &Scope) -> Result<String, String> {
        if let Some(value) = scope.automatic.get(name) {
            return Ok(value.clone());
        }
        let var = match self.db.lookup(name, scope) {
            Some(var) => var,
            None => {
                if self.opts.warn_undefined && name != "@" && name != "<" {
                    self.warn(&format!("undefined variable '{name}'"));
                }
                return Ok(String::new());
            }
        };
        match var.flavor {
            Flavor::Simple => Ok(var.value),
            Flavor::Recursive => {
                self.expanding_vars.push(name.to_string());
                let result = if !var.file.is_empty() {
                    let saved_file = std::mem::replace(&mut self.current_file, var.file.clone());
                    let saved_line = std::mem::replace(&mut self.current_line, var.line);
                    let result = self.expand(&var.value, scope);
                    self.current_file = saved_file;
                    self.current_line = saved_line;
                    result
                } else {
                    self.expand(&var.value, scope)
                };
                self.expanding_vars.pop();
                result
            }
        }
    }

    fn call_function(&mut self, name: &str, argtext: &str, scope: &Scope) -> Result<String, String> {
        let args = split_args_limited(argtext, function_arg_limit(name));
        let expand_arg = |make: &mut Make, idx: usize| -> Result<String, String> {
            match args.get(idx) {
                Some(a) => make.expand(a, scope),
                None => Ok(String::new()),
            }
        };

        match name {
            "subst" => {
                let from = expand_arg(self, 0)?;
                let to = expand_arg(self, 1)?;
                let text = expand_arg(self, 2)?;
                if from.is_empty() { Ok(text) } else { Ok(text.replace(&from, &to)) }
            }
            "patsubst" => {
                let pattern = expand_arg(self, 0)?;
                let replacement = expand_arg(self, 1)?;
                let text = expand_arg(self, 2)?;
                Ok(split_words(&text)
                    .into_iter()
                    .map(|w| pattern_replace(&pattern, &replacement, w).unwrap_or_else(|| w.to_string()))
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "strip" => {
                let text = expand_arg(self, 0)?;
                Ok(normalize_spaces(&text))
            }
            "findstring" => {
                let find = expand_arg(self, 0)?;
                let text = expand_arg(self, 1)?;
                if text.contains(&find) { Ok(find) } else { Ok(String::new()) }
            }
            "filter" | "filter-out" => {
                let patterns = expand_arg(self, 0)?;
                let text = expand_arg(self, 1)?;
                let patterns = split_words(&patterns);
                let negate = name == "filter-out";
                let out: Vec<String> = split_words(&text)
                    .into_iter()
                    .filter(|word| {
                        let matched = patterns.iter().any(|p| pattern_match(p, word).is_some());
                        matched != negate
                    })
                    .map(str::to_string)
                    .collect();
                Ok(out.join(" "))
            }
            "sort" => {
                let text = expand_arg(self, 0)?;
                let mut words = split_words(&text);
                words.sort();
                words.dedup();
                Ok(words.join(" "))
            }
            "words" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text).len().to_string())
            }
            "word" => {
                let raw = expand_arg(self, 0)?;
                let n = self.parse_word_index(&raw, "word", "first", false)?;
                let text = expand_arg(self, 1)?;
                let words = split_words(&text);
                Ok(if n <= words.len() as u64 { words[n as usize - 1].to_string() } else { String::new() })
            }
            "wordlist" => {
                let start_raw = expand_arg(self, 0)?;
                let end_raw = expand_arg(self, 1)?;
                let start = self.parse_word_index(&start_raw, "wordlist", "first", false)?;
                let end = self.parse_word_index(&end_raw, "wordlist", "second", true)?;
                let text = expand_arg(self, 2)?;
                let words = split_words(&text);
                if start > end || start > words.len() as u64 {
                    return Ok(String::new());
                }
                let end = end.min(words.len() as u64);
                Ok(words[start as usize - 1..end as usize].join(" "))
            }
            "firstword" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text).first().map(|s| s.to_string()).unwrap_or_default())
            }
            "lastword" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text).last().map(|s| s.to_string()).unwrap_or_default())
            }
            "dir" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text)
                    .into_iter()
                    .map(|word| match word.rfind('/') {
                        Some(pos) => word[..=pos].to_string(),
                        None => "./".to_string(),
                    })
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "notdir" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text)
                    .into_iter()
                    .filter_map(|word| {
                        let base = word.rsplit('/').next().unwrap_or("");
                        if base.is_empty() { None } else { Some(base.to_string()) }
                    })
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "suffix" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text)
                    .into_iter()
                    .map(|word| {
                        let base = word.rsplit('/').next().unwrap_or("");
                        match base.rfind('.') {
                            Some(pos) if pos > 0 => base[pos..].to_string(),
                            _ => String::new(),
                        }
                    })
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "basename" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text)
                    .into_iter()
                    .map(|word| {
                        let base_start = word.rfind('/').map(|p| p + 1).unwrap_or(0);
                        match word[base_start..].rfind('.') {
                            Some(pos) => word[..base_start + pos].to_string(),
                            None => word.to_string(),
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "addsuffix" => {
                let suffix = expand_arg(self, 0)?;
                let text = expand_arg(self, 1)?;
                Ok(split_words(&text).into_iter().map(|w| format!("{w}{suffix}")).collect::<Vec<_>>().join(" "))
            }
            "addprefix" => {
                let prefix = expand_arg(self, 0)?;
                let text = expand_arg(self, 1)?;
                Ok(split_words(&text).into_iter().map(|w| format!("{prefix}{w}")).collect::<Vec<_>>().join(" "))
            }
            "join" => {
                let a = expand_arg(self, 0)?;
                let b = expand_arg(self, 1)?;
                let a = split_words(&a);
                let b = split_words(&b);
                let n = a.len().max(b.len());
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(format!("{}{}", a.get(i).map(|s| *s).unwrap_or(""), b.get(i).map(|s| *s).unwrap_or("")));
                }
                Ok(out.join(" "))
            }
            "wildcard" => {
                let text = expand_arg(self, 0)?;
                let mut out = Vec::new();
                for pattern in split_words(&text) {
                    out.extend(glob(&pattern));
                }
                Ok(out.join(" "))
            }
            "realpath" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text)
                    .into_iter()
                    .filter_map(|word| fs::canonicalize(&word).ok())
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect::<Vec<_>>()
                    .join(" "))
            }
            "abspath" => {
                let text = expand_arg(self, 0)?;
                Ok(split_words(&text).into_iter().map(|word| abspath(&word)).collect::<Vec<_>>().join(" "))
            }
            "if" => {
                let cond = expand_arg(self, 0)?;
                if !normalize_spaces(&cond).is_empty() {
                    expand_arg(self, 1)
                } else {
                    expand_arg(self, 2)
                }
            }
            "or" => {
                for i in 0..args.len().max(1) {
                    let value = expand_arg(self, i)?;
                    if !normalize_spaces(&value).is_empty() {
                        return Ok(value);
                    }
                }
                Ok(String::new())
            }
            "and" => {
                let mut last = String::new();
                for i in 0..args.len() {
                    last = expand_arg(self, i)?;
                    if normalize_spaces(&last).is_empty() {
                        return Ok(String::new());
                    }
                }
                Ok(last)
            }
            "foreach" => {
                if args.len() < 3 {
                    return Err(self.fail(&format!("insufficient number of arguments ({}) to function 'foreach'", args.len())));
                }
                let var_name = expand_arg(self, 0)?.trim().to_string();
                let list = expand_arg(self, 1)?;
                let body = args.get(2).map(|s| s.as_str()).unwrap_or("");
                let mut out = Vec::new();
                for word in split_words(&list) {
                    let mut inner = scope.clone();
                    inner.locals.insert(var_name.clone(), Variable::simple(word.to_string(), Origin::Automatic));
                    out.push(self.expand(body, &inner)?);
                }
                Ok(out.join(" "))
            }
            "let" => {
                if args.len() < 3 {
                    return Err(self.fail(&format!("insufficient number of arguments ({}) to function 'let'", args.len())));
                }
                let names = expand_arg(self, 0)?;
                let values = expand_arg(self, 1)?;
                let body = args.get(2).map(|s| s.as_str()).unwrap_or("");
                let names = split_words(&names);
                let ranges = word_ranges(&values);
                let mut inner = scope.clone();
                for (i, name) in names.iter().enumerate() {
                    let value = if i + 1 == names.len() {
                        ranges.get(i).map(|&(start, _)| values[start..].to_string()).unwrap_or_default()
                    } else {
                        ranges.get(i).map(|&(start, end)| values[start..end].to_string()).unwrap_or_default()
                    };
                    inner.locals.insert(name.to_string(), Variable::simple(value, Origin::Automatic));
                }
                self.expand(body, &inner)
            }
            "call" => {
                let var_name = expand_arg(self, 0)?;
                if is_function(&var_name) {
                    let call_args = args[1..].join(",");
                    return self.call_function(&var_name, &call_args, scope);
                }
                let var = match self.db.lookup(&var_name, scope) {
                    Some(var) => var,
                    None => return Ok(String::new()),
                };
                if var.flavor == Flavor::Simple {
                    return Ok(var.value);
                }
                let mut inner = scope.clone();
                // A called function only sees its own arguments; outer
                // $(1), $(2), ... are eclipsed, not inherited.
                inner.locals.retain(|name, _| !name.chars().all(|c| c.is_ascii_digit()));
                inner.locals.insert("0".to_string(), Variable::simple(var_name.clone(), Origin::Automatic));
                for i in 1..args.len() {
                    let value = self.expand(&args[i], scope)?;
                    inner.locals.insert(i.to_string(), Variable::simple(value, Origin::Automatic));
                }
                self.expanding_vars.push(var_name.clone());
                let result = self.expand(&var.value, &inner);
                self.expanding_vars.pop();
                result
            }
            "value" => {
                let var_name = expand_arg(self, 0)?;
                Ok(self.db.lookup(&var_name, scope).map(|v| v.value).unwrap_or_default())
            }
            "eval" => {
                let text = expand_arg(self, 0)?;
                let saved = self.eval_scope.replace(scope.clone());
                let result = self.parse_text("<eval>", &text, false);
                self.eval_scope = saved;
                result?;
                Ok(String::new())
            }
            "origin" => {
                let var_name = expand_arg(self, 0)?;
                Ok(self.db.origin(&var_name, scope).as_str().to_string())
            }
            "flavor" => {
                let var_name = expand_arg(self, 0)?;
                Ok(self.db.flavor(&var_name, scope).map(|f| f.as_str().to_string()).unwrap_or_else(|| "undefined".to_string()))
            }
            "shell" => {
                let cmd = expand_arg(self, 0)?;
                self.run_shell_function(&cmd, scope)
            }
            "info" => {
                let text = expand_arg(self, 0)?;
                println!("{text}");
                Ok(String::new())
            }
            "warning" => {
                let text = expand_arg(self, 0)?;
                eprintln!("{}:{}: {}", self.current_file, self.current_line, text);
                Ok(String::new())
            }
            "error" => {
                let text = expand_arg(self, 0)?;
                if self.call_line != 0 {
                    Err(format!("{}:{}: *** {}.  Stop.", self.call_file, self.call_line, text))
                } else {
                    Err(self.fail(&text))
                }
            }
            "file" => self.file_function(&args, scope),
            "intcmp" => {
                let a_raw = expand_arg(self, 0)?;
                let b_raw = expand_arg(self, 1)?;
                let a = self.parse_int(&a_raw, "first")?;
                let b = self.parse_int(&b_raw, "second")?;
                let ordering = cmp_decimal(&a, &b);
                if args.len() == 2 {
                    return Ok(if ordering.is_eq() { canonical_decimal(&a) } else { String::new() });
                }
                if args.len() == 3 {
                    return if ordering.is_lt() { expand_arg(self, 2) } else { Ok(String::new()) };
                }
                if args.len() == 4 {
                    return if ordering.is_lt() { expand_arg(self, 2) } else { expand_arg(self, 3) };
                }
                match ordering {
                    std::cmp::Ordering::Less => expand_arg(self, 2),
                    std::cmp::Ordering::Equal => expand_arg(self, 3),
                    std::cmp::Ordering::Greater => expand_arg(self, 4),
                }
            }
            "guile" => Err(self.fail("Guile is not supported in glccmake")),
            _ => Ok(String::new()),
        }
    }

    /// Variables that should be visible in a child process, expanded in
    /// the current scope. Recursive variables currently being expanded
    /// are skipped so an exported `$(shell ...)` cannot recurse forever.
    pub fn exported_environment(&mut self, scope: &Scope) -> Result<std::collections::HashMap<String, String>, String> {
        let mut env = std::collections::HashMap::new();
        let names = self.db.variable_names();
        let export_all = self.db.export_all;
        for name in names {
            if self.expanding_vars.contains(&name) {
                continue;
            }
            let var = match self.db.lookup_ref(&name) {
                Some(v) => v.clone(),
                None => continue,
            };
            let export = match var.export {
                crate::variable::Export::Yes => true,
                crate::variable::Export::No => false,
                crate::variable::Export::Default => export_all || var.is_exported_by_default(),
            };
            if !export {
                continue;
            }
            let value = match var.flavor {
                Flavor::Simple => var.value,
                Flavor::Recursive => {
                    self.expanding_vars.push(name.clone());
                    let result = self.expand(&var.value, scope);
                    self.expanding_vars.pop();
                    result?
                }
            };
            env.insert(name, value);
        }
        Ok(env)
    }

    fn parse_word_index(&self, raw: &str, function: &str, which: &str, allow_zero: bool) -> Result<u64, String> {
        if raw.trim().is_empty() {
            return Err(self.fail(&format!("invalid {which} argument to '{function}' function: empty value")));
        }
        let trimmed = raw.trim();
        let digits = trimmed.strip_prefix('+').unwrap_or(trimmed);
        if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
            match digits.parse::<u64>() {
                Ok(value) => {
                    if value > i64::MAX as u64 {
                        return Err(self.fail(&format!("invalid {which} argument to '{function}' function: '{raw}' out of range")));
                    }
                    if value == 0 && !allow_zero {
                        if function == "word" {
                            return Err(self.fail("first argument to 'word' function must be greater than 0"));
                        }
                        return Err(self.fail(&format!("invalid {which} argument to '{function}' function: '{raw}'")));
                    }
                    Ok(value)
                }
                Err(_) => Err(self.fail(&format!("invalid {which} argument to '{function}' function: '{raw}' out of range"))),
            }
        } else {
            Err(self.fail(&format!("invalid {which} argument to '{function}' function: '{raw}'")))
        }
    }

    fn parse_int(&self, raw: &str, which: &str) -> Result<(bool, String), String> {
        if raw.trim().is_empty() {
            return Err(self.fail(&format!("non-numeric {which} argument to 'intcmp' function: empty value")));
        }
        match normalize_decimal(raw) {
            Some(value) => Ok(value),
            None => Err(self.fail(&format!("non-numeric {which} argument to 'intcmp' function: '{raw}'"))),
        }
    }

    fn run_shell_function(&mut self, cmd: &str, scope: &Scope) -> Result<String, String> {
        let shell = self
            .db
            .lookup_ref("SHELL")
            .map(|v| v.value.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| crate::default_shell().to_string());
        let env = self.exported_environment(scope)?;
        // GNU make avoids the shell for simple commands. Besides being
        // faster, that is what lets it report a missing program itself.
        if let Some(argv) = simple_command(cmd) {
            match Command::new(&argv[0]).args(&argv[1..]).envs(&env).output() {
                Ok(out) => {
                    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
                    while text.ends_with('\n') || text.ends_with('\r') {
                        text.pop();
                    }
                    let text = text.replace("\r\n", " ").replace('\n', " ");
                    let status = exit_status_code(&out.status);
                    self.db.define(".SHELLSTATUS", Variable::simple(status.to_string(), Origin::Override));
                    return Ok(text);
                }
                Err(e) => {
                    eprintln!("{}: {}: {}", self.progname, argv[0], io_text(&e));
                    self.db.define(".SHELLSTATUS", Variable::simple("127", Origin::Override));
                    return Ok(String::new());
                }
            }
        }
        let output = Command::new(&shell).arg("-c").arg(cmd).envs(&env).output();
        match output {
            Ok(out) => {
                let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
                while text.ends_with('\n') || text.ends_with('\r') {
                    text.pop();
                }
                let text = text.replace("\r\n", " ").replace('\n', " ");
                let status = exit_status_code(&out.status);
                self.db.define(".SHELLSTATUS", Variable::simple(status.to_string(), Origin::Override));
                Ok(text)
            }
            Err(e) => Err(self.fail(&format!("shell: {e}"))),
        }
    }

    fn file_function(&mut self, args: &[String], scope: &Scope) -> Result<String, String> {
        let spec = self.expand(args.first().map(|s| s.as_str()).unwrap_or(""), scope)?;
        let spec = spec.trim();
        if let Some(path) = spec.strip_prefix(">>") {
            self.write_file(path, args, scope, true)
        } else if let Some(path) = spec.strip_prefix('>') {
            self.write_file(path, args, scope, false)
        } else if let Some(path) = spec.strip_prefix('<') {
            if args.len() > 1 {
                return Err(self.fail("file: too many arguments"));
            }
            let path = self.expand(path.trim(), scope)?;
            if path.is_empty() {
                return Err(self.fail("file: missing filename"));
            }
            let mut text = String::new();
            match fs::File::open(&path).and_then(|mut f| f.read_to_string(&mut text)) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
                Err(e) => {
                    return Err(self.fail(&format!("open: {path}: {}", io_text(&e))));
                }
            }
            // Reading removes at most one trailing newline; embedded
            // newlines remain so the result can be eval'd.
            if text.ends_with('\n') {
                text.pop();
                if text.ends_with('\r') {
                    text.pop();
                }
            }
            Ok(text)
        } else {
            Err(self.fail(&format!("file: invalid file operation: {spec}")))
        }
    }

    fn write_file(&mut self, raw_path: &str, args: &[String], scope: &Scope, append: bool) -> Result<String, String> {
        let path = self.expand(raw_path.trim(), scope)?;
        if path.is_empty() {
            return Err(self.fail("file: missing filename"));
        }
        let mut data = if args.len() > 1 { self.expand(&args[1], scope)? } else { String::new() };
        if args.len() > 1 && !data.ends_with('\n') {
            data.push('\n');
        }
        use std::io::Write;
        let mut options = fs::OpenOptions::new();
        options.create(true).write(true);
        if append {
            options.append(true);
        } else {
            options.truncate(true);
        }
        let mut f = options.open(&path).map_err(|e| self.fail(&format!("open: {path}: {}", io_text(&e))))?;
        f.write_all(data.as_bytes()).map_err(|e| self.fail(&format!("write: {path}: {}", io_text(&e))))?;
        Ok(String::new())
    }
}

fn simple_command(cmd: &str) -> Option<Vec<String>> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        return None;
    }
    const SHELL_CHARS: &str = "|&;<>()$`\\\"'*?[]{}~#\n\r";
    if trimmed.chars().any(|c| SHELL_CHARS.contains(c)) {
        return None;
    }
    Some(trimmed.split_whitespace().map(str::to_string).collect())
}

fn io_text(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(pos) => text[..pos].to_string(),
        None => text,
    }
}

fn exit_status_code(status: &std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    1
}

fn split_function_call(inner: &str) -> Option<(&str, &str)> {
    let end = inner.find(char::is_whitespace)?;
    let name = &inner[..end];
    let rest = &inner[end..];
    Some((name, rest.trim_start()))
}

fn is_function(name: &str) -> bool {
    matches!(
        name,
        "subst"
            | "patsubst"
            | "strip"
            | "findstring"
            | "filter"
            | "filter-out"
            | "sort"
            | "word"
            | "wordlist"
            | "words"
            | "firstword"
            | "lastword"
            | "dir"
            | "notdir"
            | "suffix"
            | "basename"
            | "addsuffix"
            | "addprefix"
            | "join"
            | "wildcard"
            | "realpath"
            | "abspath"
            | "if"
            | "or"
            | "and"
            | "foreach"
            | "let"
            | "call"
            | "value"
            | "eval"
            | "origin"
            | "flavor"
            | "shell"
            | "info"
            | "warning"
            | "error"
            | "file"
            | "intcmp"
            | "guile"
    )
}

fn split_substitution_ref(inner: &str) -> Option<(&str, &str, &str)> {
    let colon = find_top_level(inner, b':')?;
    let rest = &inner[colon + 1..];
    let eq = find_top_level(rest, b'=')?;
    Some((&inner[..colon], &rest[..eq], &rest[eq + 1..]))
}

fn find_top_level(s: &str, needle: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$' && i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') {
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
        } else if bytes[i] == needle {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

/// Split function arguments at top-level commas. Parentheses and braces
/// are balanced so that shell constructs in `$(shell ...)` survive.
/// Functions with a fixed arity keep extra commas in their last
/// argument, just like GNU make.
pub fn split_args(s: &str) -> Vec<String> {
    split_args_limited(s, None)
}

fn function_arg_limit(name: &str) -> Option<usize> {
    match name {
        "subst" | "patsubst" | "wordlist" | "foreach" | "let" | "if" => Some(3),
        "findstring" | "filter" | "filter-out" | "word" | "join" | "addsuffix" | "addprefix" | "file" => Some(2),
        "intcmp" => Some(5),
        "or" | "and" | "call" => None,
        _ => Some(1),
    }
}

fn split_args_limited(s: &str, max: Option<usize>) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut args = Vec::new();
    let mut start = 0;
    let mut depth = 0i32;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'$' if i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') => {
                let open = bytes[i + 1];
                let close = if open == b'(' { b')' } else { b'}' };
                i += 2;
                depth += 1;
                while i < bytes.len() && depth > 0 {
                    if bytes[i] == open {
                        depth += 1;
                    } else if bytes[i] == close {
                        depth -= 1;
                    }
                    i += 1;
                }
                continue;
            }
            b'(' | b'{' => depth += 1,
            b')' | b'}' => depth -= 1,
            b',' if depth == 0 => {
                if let Some(max) = max {
                    if args.len() + 1 >= max {
                        args.push(s[start..].to_string());
                        return args;
                    }
                }
                args.push(s[start..i].to_string());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    args.push(s[start..].to_string());
    args
}

fn normalize_decimal(raw: &str) -> Option<(bool, String)> {
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    let (negative, digits) = match text.as_bytes()[0] {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    let digits = if digits.is_empty() { "0" } else { digits };
    Some((negative && digits != "0", digits.to_string()))
}

fn cmp_decimal(a: &(bool, String), b: &(bool, String)) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    match (a.0, b.0) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) => a.1.len().cmp(&b.1.len()).then_with(|| a.1.cmp(&b.1)),
        (true, true) => b.1.len().cmp(&a.1.len()).then_with(|| b.1.cmp(&a.1)),
    }
}

fn canonical_decimal(value: &(bool, String)) -> String {
    if value.0 { format!("-{}", value.1) } else { value.1.clone() }
}

pub fn split_words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// Byte ranges of whitespace-separated words, preserving the original
/// text between and after them (used by `let`).
fn word_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i] as char).is_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let start = i;
        while i < bytes.len() && !(bytes[i] as char).is_whitespace() {
            i += 1;
        }
        ranges.push((start, i));
    }
    ranges
}

pub fn normalize_spaces(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Match a make pattern containing one `%` against a word, returning the
/// stem. A pattern without `%` matches only itself.
pub fn pattern_match(pattern: &str, word: &str) -> Option<String> {
    let Some(percent) = find_percent(pattern) else {
        return (unescape_percent(pattern) == word).then(|| String::new());
    };
    let prefix = unescape_percent(&pattern[..percent]);
    let suffix = unescape_percent(&pattern[percent + 1..]);
    if word.len() < prefix.len() + suffix.len() {
        return None;
    }
    if word.starts_with(prefix.as_str()) && word.ends_with(suffix.as_str()) {
        Some(word[prefix.len()..word.len() - suffix.len()].to_string())
    } else {
        None
    }
}

pub fn find_percent(pattern: &str) -> Option<usize> {
    let bytes = pattern.as_bytes();
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'%' {
            return Some(i);
        }
    }
    None
}

fn unescape_percent(s: &str) -> String {
    s.replace("\\%", "%")
}

/// Substitute the stem of a match into a replacement pattern.
pub fn substitute_percent(replacement: &str, stem: &str) -> String {
    match find_percent(replacement) {
        Some(pos) => format!("{}{}{}", unescape_percent(&replacement[..pos]), stem, unescape_percent(&replacement[pos + 1..])),
        None => replacement.to_string(),
    }
}

/// Implement $(patsubst pattern,replacement,word).
pub fn pattern_replace(pattern: &str, replacement: &str, word: &str) -> Option<String> {
    let stem = pattern_match(pattern, word)?;
    Some(substitute_percent(replacement, &stem))
}

/// Implement $(var:pattern=replacement), where the pattern is a suffix
/// replacement when it does not contain `%`.
pub fn subst_reference(pattern: &str, replacement: &str, word: &str) -> String {
    if pattern.contains('%') {
        return pattern_replace(pattern, replacement, word).unwrap_or_else(|| word.to_string());
    }
    if let Some(stem) = word.strip_suffix(pattern) {
        format!("{stem}{replacement}")
    } else {
        word.to_string()
    }
}

pub fn abspath(path: &str) -> String {
    if path.is_empty() {
        return String::new();
    }
    let path = if let Some(rest) = path.strip_prefix("~/") {
        format!("{}/{rest}", std::env::var("HOME").unwrap_or_default())
    } else {
        path.to_string()
    };
    let p = Path::new(&path);
    let absolute = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")).join(p)
    };
    let mut out = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out.to_string_lossy().into_owned()
}

/// A small glob implementation covering the metacharacters GNU make's
/// `wildcard` function supports: `*`, `?`, and bracket expressions.
pub fn glob(pattern: &str) -> Vec<String> {
    let pattern = if let Some(rest) = pattern.strip_prefix("~/") {
        format!("{}/{rest}", std::env::var("HOME").unwrap_or_default())
    } else {
        pattern.to_string()
    };
    if !has_glob_meta(&pattern) {
        return if Path::new(&pattern).exists() { vec![pattern] } else { Vec::new() };
    }

    let absolute = pattern.starts_with('/');
    let components: Vec<&str> = pattern.split('/').filter(|c| !c.is_empty()).collect();
    if components.is_empty() {
        return Vec::new();
    }
    let mut roots: Vec<String> = if absolute { vec!["/".to_string()] } else { vec![String::new()] };

    for (idx, component) in components.iter().enumerate() {
        let last = idx + 1 == components.len();
        let mut next = Vec::new();
        for root in &roots {
            if !has_glob_meta(component) {
                let candidate = join_path(root, component);
                if last {
                    if Path::new(&candidate).exists() {
                        next.push(candidate);
                    }
                } else if Path::new(&candidate).is_dir() {
                    next.push(candidate);
                }
                continue;
            }
            let dir = if root.is_empty() { "." } else { root.as_str() };
            let entries = match fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(_) => continue,
            };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.starts_with('.') && !component.starts_with('.') {
                    continue;
                }
                if glob_component_match(component, &name) {
                    let candidate = join_path(root, &name);
                    if last {
                        next.push(candidate);
                    } else if entry.path().is_dir() {
                        next.push(candidate);
                    }
                }
            }
        }
        roots = next;
        if roots.is_empty() {
            break;
        }
    }
    roots.sort();
    roots
}

fn join_path(root: &str, name: &str) -> String {
    if root.is_empty() {
        name.to_string()
    } else if root == "/" {
        format!("/{name}")
    } else {
        format!("{root}/{name}")
    }
}

fn has_glob_meta(s: &str) -> bool {
    let mut escaped = false;
    for c in s.chars() {
        if escaped {
            escaped = false;
        } else if c == '\\' {
            escaped = true;
        } else if matches!(c, '*' | '?' | '[') {
            return true;
        }
    }
    false
}

fn glob_component_match(pattern: &str, name: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    component_match_inner(&p, &n)
}

fn component_match_inner(p: &[char], n: &[char]) -> bool {
    if p.is_empty() {
        return n.is_empty();
    }
    match p[0] {
        '*' => {
            for i in 0..=n.len() {
                if component_match_inner(&p[1..], &n[i..]) {
                    return true;
                }
            }
            false
        }
        '?' => !n.is_empty() && component_match_inner(&p[1..], &n[1..]),
        '[' => {
            if n.is_empty() {
                return false;
            }
            let mut i = 1;
            let mut negate = false;
            if i < p.len() && (p[i] == '!' || p[i] == '^') {
                negate = true;
                i += 1;
            }
            let mut matched = false;
            let mut first = true;
            while i < p.len() && (p[i] != ']' || first) {
                first = false;
                if i + 2 < p.len() && p[i + 1] == '-' && p[i + 2] != ']' {
                    if n[0] >= p[i] && n[0] <= p[i + 2] {
                        matched = true;
                    }
                    i += 3;
                } else {
                    if n[0] == p[i] {
                        matched = true;
                    }
                    i += 1;
                }
            }
            if i >= p.len() {
                return false;
            }
            if matched != negate { component_match_inner(&p[i + 1..], &n[1..]) } else { false }
        }
        '\\' if p.len() > 1 => !n.is_empty() && n[0] == p[1] && component_match_inner(&p[2..], &n[1..]),
        c => !n.is_empty() && n[0] == c && component_match_inner(&p[1..], &n[1..]),
    }
}
