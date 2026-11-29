//! Target resolution and recipe execution.
//!
//! The builder walks the dependency graph depth-first. Explicit rules,
//! pattern (implicit) rules, static pattern rules, and `.DEFAULT` are
//! resolved into a `Plan`, prerequisites are built first, and then the
//! recipe is run if the target is out of date.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::Make;
use crate::database::Rule;
use crate::expand::{pattern_match, substitute_percent};
use crate::variable::Scope;

#[derive(Debug, Default)]
pub struct Outcome {
    pub would_update: bool,
}

pub fn build_goals(make: &mut Make, goals: &[String]) -> Result<Outcome, String> {
    let mut builder = Builder::new(make);
    let mut outcome = Outcome::default();
    let goals = goals.to_vec();
    for goal in &goals {
        let errors_before = builder.errors;
        let commands_before = builder.commands_run;
        match builder.build_target(goal, None, 0) {
            Ok(updated) => {
                if updated {
                    outcome.would_update = true;
                    if !builder.question && !builder.make.opts.silent && !builder.has_commands(goal) && builder.commands_run == commands_before {
                        println!("{}: Nothing to be done for '{}'.", builder.make.progname, goal);
                    }
                } else if builder.errors > errors_before {
                    eprintln!("{}: Target '{}' not remade because of errors.", builder.make.progname, goal);
                } else if !builder.question {
                    if builder.has_commands(goal) {
                        println!("{}: '{}' is up to date.", builder.make.progname, goal);
                    } else if !builder.make.opts.silent {
                        println!("{}: Nothing to be done for '{}'.", builder.make.progname, goal);
                    }
                }
            }
            Err(e) => {
                if builder.make.opts.keep_going {
                    if !e.is_empty() {
                        eprintln!("{e}");
                    }
                    builder.errors += 1;
                    outcome.would_update = true;
                    eprintln!("{}: Target '{}' not remade because of errors.", builder.make.progname, goal);
                } else {
                    return Err(e);
                }
            }
        }
    }

    if builder.errors > 0 {
        return Err(String::new());
    }
    Ok(outcome)
}

#[derive(Debug, Clone)]
struct Plan {
    prereqs: Vec<String>,
    order_only: Vec<String>,
    recipe: Vec<String>,
    recipe_lines: Vec<usize>,
    stem: String,
    file: String,
    line: usize,
    exists_rule: bool,
    grouped_siblings: Vec<String>,
}

#[derive(Debug, Clone)]
struct ImplicitMatch {
    rule: Rule,
    stem: String,
    prereqs: Vec<String>,
    order_only: Vec<String>,
}

enum State {
    Building,
    Done,
}

struct Builder<'a> {
    make: &'a mut Make,
    states: HashMap<String, State>,
    can_make_cache: HashMap<String, bool>,
    can_make_stack: HashSet<String>,
    errors: usize,
    commands_run: usize,
    question: bool,
}

impl<'a> Builder<'a> {
    fn new(make: &'a mut Make) -> Self {
        let question = make.opts.question;
        Builder {
            make,
            states: HashMap::new(),
            can_make_cache: HashMap::new(),
            can_make_stack: HashSet::new(),
            errors: 0,
            commands_run: 0,
            question,
        }
    }

    fn build_target(&mut self, target: &str, parent: Option<&str>, depth: usize) -> Result<bool, String> {
        if depth > 300 {
            return Err(self.make.fail("dependency graph is too deep"));
        }
        if self.make.opts.old_files.iter().any(|f| f == target) {
            return Ok(false);
        }
        match self.states.get(target) {
            Some(State::Done) => return Ok(false),
            Some(State::Building) => {
                if self.make.db.is_phony(target) {
                    return Ok(false);
                }
                eprintln!("{}: Circular {} <- {} dependency dropped.", self.make.progname, parent.unwrap_or(target), target);
                return Ok(false);
            }
            None => {}
        }

        let rules = self.explicit_rules(target);
        if !rules.is_empty() && rules.iter().all(|r| r.double_colon) {
            return self.build_double_colon(target, &rules, parent, depth);
        }

        let plan = self.resolve_plan(target, &rules, parent)?;
        let Some(plan) = plan else {
            return Ok(false);
        };

        self.states.insert(target.to_string(), State::Building);
        let mut pruned = plan.clone();

        let mut prereq_updated = false;
        let mut prereq_failed = false;
        for prereq in plan.prereqs.clone() {
            let resolved = self.resolve_prereq(&prereq);
            if resolved != prereq {
                for p in &mut pruned.prereqs {
                    if *p == prereq {
                        *p = resolved.clone();
                    }
                }
            }
            match self.build_target(&resolved, Some(target), depth + 1) {
                Ok(updated) => prereq_updated |= updated,
                Err(e) if self.make.opts.keep_going => {
                    if !e.is_empty() {
                        eprintln!("{e}");
                    }
                    self.errors += 1;
                    prereq_failed = true;
                }
                Err(e) => return Err(e),
            }
        }
        for prereq in plan.order_only.clone() {
            let resolved = self.resolve_prereq(&prereq);
            match self.build_target(&resolved, Some(target), depth + 1) {
                Ok(_) => {}
                Err(e) if self.make.opts.keep_going => {
                    if !e.is_empty() {
                        eprintln!("{e}");
                    }
                    self.errors += 1;
                    prereq_failed = true;
                }
                Err(e) => return Err(e),
            }
        }
        if prereq_failed {
            self.states.insert(target.to_string(), State::Done);
            return Ok(false);
        }

        // Prerequisites may have been substituted by VPATH during the
        // walk; use the pruned list for automatic variables and timestamps.
        let target_path = self.resolve_prereq(target);
        let target_exists = Path::new(&target_path).exists();
        let phony = self.make.db.is_phony(target);
        let forced = self.make.opts.always_make || self.make.opts.new_files.iter().any(|f| f == target);

        let newer = if !target_exists {
            true
        } else {
            let target_time = self.mtime(&target_path);
            plan.prereqs.iter().any(|p| {
                let p = self.resolve_prereq(p);
                self.mtime(&p) > target_time
            })
        };

        let needs_update = phony || forced || !target_exists || newer || (prereq_updated && !pruned.recipe.is_empty());

        if !needs_update {
            self.states.insert(target.to_string(), State::Done);
            return Ok(false);
        }

        let mut updated = (!target_exists && !phony) || (phony && prereq_updated);
        let scope = self.automatic_scope(target, &pruned, target_exists);

        if self.question {
            self.states.insert(target.to_string(), State::Done);
            return Ok(!pruned.recipe.is_empty());
        }

        if self.make.opts.trace {
            let reason = if !target_exists {
                "target does not exist"
            } else if forced {
                "target was forced"
            } else {
                "prerequisites are newer"
            };
            println!("{}:{}: update target '{}' due to: {}", plan.file, plan.line, target, reason);
        }

        if self.make.opts.touch && !phony && plan.exists_rule {
            if !self.make.opts.silent {
                println!("touch {target}");
            }
            if let Err(e) = touch_file(target) {
                return Err(self.make.fail(&format!("touch: {target}: {e}")));
            }
            self.commands_run += 1;
            updated = true;
        } else if !pruned.recipe.is_empty() {
            self.run_recipe(target, &pruned, &scope)?;
            updated = true;
        }

        for sibling in &plan.grouped_siblings {
            if sibling != target {
                self.states.insert(sibling.clone(), State::Done);
            }
        }
        self.states.insert(target.to_string(), State::Done);
        Ok(updated)
    }

    fn build_double_colon(&mut self, target: &str, rules: &[Rule], _parent: Option<&str>, depth: usize) -> Result<bool, String> {
        self.states.insert(target.to_string(), State::Building);
        let mut updated = false;
        for rule in rules {
            let mut plan = self.plan_from_rule(target, rule);
            let mut prereq_updated = false;
            for prereq in plan.prereqs.clone() {
                let resolved = self.resolve_prereq(&prereq);
                if resolved != prereq {
                    for p in &mut plan.prereqs {
                        if *p == prereq {
                            *p = resolved.clone();
                        }
                    }
                }
                if self.build_target(&resolved, Some(target), depth + 1)? {
                    prereq_updated = true;
                }
            }
            for prereq in plan.order_only.clone() {
                let resolved = self.resolve_prereq(&prereq);
                self.build_target(&resolved, Some(target), depth + 1)?;
            }
            let target_exists = Path::new(target).exists();
            let phony = self.make.db.is_phony(target);
            let forced = self.make.opts.always_make;
            let newer = if !target_exists {
                true
            } else {
                let target_time = self.mtime(target);
                plan.prereqs.iter().any(|p| {
                    let p = self.resolve_prereq(p);
                    self.mtime(&p) > target_time
                })
            };
            if phony || forced || !target_exists || newer || prereq_updated {
                let scope = self.automatic_scope(target, &plan, target_exists);
                if self.question {
                    updated = true;
                    continue;
                }
                if self.make.opts.touch && !phony {
                    if !self.make.opts.silent {
                        println!("touch {target}");
                    }
                    touch_file(target).map_err(|e| self.make.fail(&format!("touch: {target}: {e}")))?;
                    self.commands_run += 1;
                } else if !plan.recipe.is_empty() {
                    self.run_recipe(target, &plan, &scope)?;
                }
                updated = true;
            }
        }
        self.states.insert(target.to_string(), State::Done);
        Ok(updated)
    }

    fn has_commands(&self, target: &str) -> bool {
        self.make.db.rules_for(target).iter().any(|rule| !rule.recipe.is_empty())
    }

    fn explicit_rules(&self, target: &str) -> Vec<Rule> {
        self.make.db.rules_for(target).into_iter().cloned().collect()
    }

    fn plan_from_rule(&self, target: &str, rule: &Rule) -> Plan {
        let mut prereqs = rule.prereqs.clone();
        let mut stem = String::new();
        if let Some(pattern) = &rule.static_pattern {
            if let Some(s) = pattern_match(pattern, target) {
                stem = s;
                prereqs = prereqs.iter().map(|p| substitute_percent(p, &stem)).collect();
            }
        }
        if stem.is_empty() {
            stem = self.explicit_stem(target);
        }
        Plan {
            prereqs,
            order_only: rule.order_only.clone(),
            recipe: rule.recipe.clone(),
            recipe_lines: rule.recipe_lines.clone(),
            stem,
            file: rule.file.clone(),
            line: rule.line,
            exists_rule: true,
            grouped_siblings: if rule.grouped { rule.targets.clone() } else { Vec::new() },
        }
    }

    fn resolve_plan(&mut self, target: &str, rules: &[Rule], parent: Option<&str>) -> Result<Option<Plan>, String> {
        let mut prereqs = Vec::new();
        let mut order_only = Vec::new();
        let mut recipe = Vec::new();
        let mut recipe_lines = Vec::new();
        let mut stem = String::new();
        let mut recipe_file = self.make.current_file.clone();
        let mut recipe_line = self.make.current_line;
        let mut grouped_siblings = Vec::new();
        let mut has_rule = !rules.is_empty();
        let mut exists_rule = has_rule;

        for rule in rules {
            let p = self.plan_from_rule(target, rule);
            prereqs.extend(p.prereqs);
            order_only.extend(p.order_only);
            if !stem.is_empty() && p.stem.is_empty() {
                // keep the stem we already have
            } else if !p.stem.is_empty() {
                stem = p.stem;
            }
            if !rule.recipe.is_empty() {
                recipe = rule.recipe.clone();
                recipe_lines = rule.recipe_lines.clone();
                recipe_file = rule.file.clone();
                recipe_line = rule.line;
                grouped_siblings = if rule.grouped { rule.targets.clone() } else { Vec::new() };
            }
        }

        if recipe.is_empty() {
            if let Some(implicit) = self.find_implicit(target, 0)? {
                for p in &implicit.prereqs {
                    if !prereqs.contains(p) {
                        prereqs.push(p.clone());
                    }
                }
                order_only.extend(implicit.order_only);
                recipe = implicit.rule.recipe.clone();
                recipe_lines = implicit.rule.recipe_lines.clone();
                recipe_file = implicit.rule.file.clone();
                recipe_line = implicit.rule.line;
                stem = implicit.stem;
                if grouped_siblings.is_empty() {
                    grouped_siblings = if implicit.rule.grouped { implicit.rule.targets.clone() } else { Vec::new() };
                }
                exists_rule = true;
            }
        }

        let file_exists = Path::new(target).exists();
        if recipe.is_empty() && !has_rule && !file_exists {
            if let Some(default_rule) = self.make.db.rules_for(".DEFAULT").into_iter().find(|r| !r.recipe.is_empty()).cloned() {
                recipe = default_rule.recipe;
                recipe_lines = default_rule.recipe_lines;
                recipe_file = default_rule.file;
                recipe_line = default_rule.line;
                exists_rule = true;
            } else {
                let msg = match parent {
                    Some(parent) => format!("No rule to make target '{target}', needed by '{parent}'"),
                    None => format!("No rule to make target '{target}'"),
                };
                return Err(self.make.fail(&msg));
            }
        }

        if !has_rule && !exists_rule && file_exists {
            return Ok(None);
        }
        has_rule = true;
        let _ = has_rule;

        if stem.is_empty() {
            stem = self.explicit_stem(target);
        }

        Ok(Some(Plan {
            prereqs,
            order_only,
            recipe,
            recipe_lines,
            stem,
            file: recipe_file,
            line: recipe_line,
            exists_rule,
            grouped_siblings,
        }))
    }

    fn explicit_stem(&self, target: &str) -> String {
        for suffix in &self.make.db.suffixes {
            if let Some(stem) = target.strip_suffix(suffix.as_str()) {
                return stem.to_string();
            }
        }
        String::new()
    }

    fn find_implicit(&mut self, target: &str, depth: usize) -> Result<Option<ImplicitMatch>, String> {
        let mut candidates: Vec<(bool, usize, usize, ImplicitMatch)> = Vec::new();
        let pattern_rules: Vec<(usize, Rule)> = self.make.db.pattern_rules().into_iter().enumerate().map(|(order, rule)| (order, rule.clone())).collect();
        for (order, rule) in pattern_rules {
            if rule.recipe.is_empty() {
                continue;
            }
            let mut matched: Option<String> = None;
            for pattern in &rule.targets {
                if let Some(stem) = pattern_match(pattern, target) {
                    matched = Some(stem);
                    break;
                }
            }
            let Some(stem) = matched else {
                continue;
            };
            let prereqs: Vec<String> = rule.prereqs.iter().map(|p| substitute_percent(p, &stem)).collect();
            if prereqs.iter().any(|p| p == target) {
                continue;
            }
            let order_only = rule.order_only.iter().map(|p| substitute_percent(p, &stem)).collect();
            candidates.push((rule.builtin, stem.len(), order, ImplicitMatch { rule, stem, prereqs, order_only }));
        }
        // Prefer user rules, then the shortest stem, then definition
        // order. Checking viability lazily keeps the (potentially
        // recursive) search from exploring every rule chain.
        candidates.sort_by_key(|(builtin, stem_len, order, _)| (*builtin, *stem_len, *order));
        for (_, _, _, candidate) in candidates {
            let mut viable = true;
            for prereq in &candidate.prereqs {
                if !self.can_make(prereq, depth + 1) {
                    viable = false;
                    break;
                }
            }
            if viable {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    fn can_make(&mut self, name: &str, depth: usize) -> bool {
        if let Some(&cached) = self.can_make_cache.get(name) {
            return cached;
        }
        if depth > 10 || self.can_make_stack.contains(name) {
            return false;
        }
        if Path::new(name).exists() || self.make.db.is_phony(name) {
            return true;
        }
        if self.make.db.has_rule(name) {
            return true;
        }
        if self.make.db.rules_for(".DEFAULT").iter().any(|r| !r.recipe.is_empty()) {
            return true;
        }
        // Mark in-progress to break cycles; a real derived result
        // replaces this provisional value.
        self.can_make_cache.insert(name.to_string(), false);
        self.can_make_stack.insert(name.to_string());
        let result = match self.find_implicit(name, depth + 1) {
            Ok(Some(_)) => true,
            _ => false,
        };
        self.can_make_stack.remove(name);
        self.can_make_cache.insert(name.to_string(), result);
        result
    }

    fn resolve_prereq(&self, name: &str) -> String {
        if Path::new(name).exists() || self.make.db.is_phony(name) {
            return name.to_string();
        }
        if let Some(found) = self.vpath_search(name) {
            return found;
        }
        name.to_string()
    }

    fn vpath_search(&self, name: &str) -> Option<String> {
        if Path::new(name).is_absolute() {
            return None;
        }
        let mut dirs: Vec<String> = Vec::new();
        if let Some(vpath) = self.make.db.lookup_ref("VPATH") {
            for part in vpath.value.split([':', ' ', '\t']) {
                if !part.is_empty() {
                    dirs.push(part.to_string());
                }
            }
        }
        for (pattern, paths) in &self.make.db.vpaths {
            if pattern == "%" || pattern_match(pattern, name).is_some() {
                dirs.extend(paths.iter().cloned());
            }
        }
        for dir in dirs {
            let candidate = Path::new(&dir).join(name);
            if candidate.exists() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
        None
    }

    fn mtime(&self, path: &str) -> SystemTime {
        if self.make.opts.new_files.iter().any(|f| f == path) {
            return SystemTime::now() + Duration::from_secs(86400);
        }
        if self.make.opts.old_files.iter().any(|f| f == path) {
            return UNIX_EPOCH;
        }
        fs::metadata(path).and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH)
    }

    fn automatic_scope(&self, target: &str, plan: &Plan, target_exists: bool) -> Scope {
        let mut scope = self.make.db.target_scope(target);
        let target_time = if target_exists { self.mtime(target) } else { UNIX_EPOCH };
        let mut newer = Vec::new();
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for prereq in &plan.prereqs {
            if !target_exists || !Path::new(prereq).exists() || self.mtime(prereq) > target_time {
                newer.push(prereq.clone());
            }
            if seen.insert(prereq.clone()) {
                unique.push(prereq.clone());
            }
        }
        let first = plan.prereqs.first().cloned().unwrap_or_default();
        let all = plan.prereqs.join(" ");
        let unique = unique.join(" ");
        let newer = newer.join(" ");
        let order = plan.order_only.join(" ");
        scope.automatic.insert("@".to_string(), target.to_string());
        scope.automatic.insert("%".to_string(), String::new());
        scope.automatic.insert("<".to_string(), first);
        scope.automatic.insert("^".to_string(), unique);
        scope.automatic.insert("+".to_string(), all);
        scope.automatic.insert("?".to_string(), newer);
        scope.automatic.insert("|".to_string(), order);
        scope.automatic.insert("*".to_string(), plan.stem.clone());
        add_dir_file_variants(&mut scope.automatic);
        scope
    }

    fn run_recipe(&mut self, target: &str, plan: &Plan, scope: &Scope) -> Result<(), String> {
        let one_shell = self.make.db.one_shell;
        let mut lines = plan.recipe.clone();

        let mut line_numbers = plan.recipe_lines.clone();
        if one_shell {
            let mut combined = String::new();
            let mut first_prefixes = String::new();
            self.make.in_recipe = true;
            for (idx, line) in lines.iter().enumerate() {
                let line_no = line_numbers.get(idx).copied().unwrap_or(plan.line);
                self.make.current_file = plan.file.clone();
                self.make.current_line = line_no;
                self.make.call_file = plan.file.clone();
                self.make.call_line = line_no;
                let expanded = self.expand_recipe_line(line, scope)?;
                let (prefixes, command) = split_prefixes(&expanded);
                if idx == 0 {
                    first_prefixes = prefixes.clone();
                }
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str(command);
            }
            lines = vec![format!("{first_prefixes}{combined}")];
            line_numbers = vec![line_numbers.first().copied().unwrap_or(plan.line)];
        }

        // GNU make expands the whole recipe before executing its first
        // command. This makes `$(info)`/`$(warning)` side effects appear
        // before any command output and lets `eval` affect later lines.
        struct Prepared {
            raw: String,
            command: String,
            prefixes: String,
            line_no: usize,
        }
        let mut prepared = Vec::new();
        self.make.in_recipe = true;
        for (idx, line) in lines.into_iter().enumerate() {
            let line_no = line_numbers.get(idx).copied().unwrap_or(plan.line);
            self.make.current_file = plan.file.clone();
            self.make.current_line = line_no;
            self.make.call_file = plan.file.clone();
            self.make.call_line = line_no;
            let expanded = self.expand_recipe_line(&line, scope)?;
            for piece in split_expanded_recipe(&expanded) {
                let (prefixes, command) = split_prefixes(piece);
                let command = command.trim_end_matches(['\n', '\r']);
                if command.is_empty() {
                    continue;
                }
                prepared.push(Prepared {
                    raw: line.clone(),
                    command: command.to_string(),
                    prefixes,
                    line_no,
                });
            }
        }

        self.make.in_recipe = false;
        for item in prepared {
            let line_no = item.line_no;
            let command = item.command.as_str();
            let prefixes = item.prefixes.as_str();
            let recursive = item.raw.contains("$(MAKE)") || item.raw.contains("${MAKE}") || prefixes.contains('+');
            let silent = prefixes.contains('@') || self.make.opts.silent || self.make.db.all_silent || self.make.db.silent_targets.contains(target);
            let ignore = prefixes.contains('-') || self.make.opts.ignore_errors || self.make.db.all_ignore || self.make.db.ignore_targets.contains(target);

            self.commands_run += 1;
            if self.make.opts.print_only || self.make.opts.trace || !silent {
                println!("{command}");
            }
            use std::io::Write;
            let _ = std::io::stdout().flush();

            if self.make.opts.print_only && !recursive {
                continue;
            }

            let status = self.run_shell(target, command, scope)?;
            if !status.success() {
                let reason = match status.code() {
                    Some(code) => format!("Error {code}"),
                    None => "Terminated".to_string(),
                };
                if ignore {
                    if !self.make.opts.silent {
                        eprintln!("{}: [{}:{}: {}] {} (ignored)", self.make.progname, plan.file, line_no, target, reason);
                    }
                    continue;
                }
                if self.make.db.delete_on_error && !self.make.db.is_phony(target) && !self.make.db.precious.contains(target) {
                    let _ = fs::remove_file(target);
                }
                return Err(format!("{}: *** [{}:{}: {}] {}", self.make.progname, plan.file, line_no, target, reason));
            }
        }
        self.make.call_line = 0;
        Ok(())
    }

    fn expand_recipe_line(&mut self, line: &str, scope: &Scope) -> Result<String, String> {
        self.make.expand(line, scope)
    }

    fn run_shell(&mut self, target: &str, command: &str, scope: &Scope) -> Result<std::process::ExitStatus, String> {
        let shell = self
            .make
            .db
            .lookup("SHELL", scope)
            .map(|v| v.value)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| crate::default_shell().to_string());
        let shell = if shell.contains('$') { self.make.expand(&shell, scope)? } else { shell };
        let shellflags = self
            .make
            .db
            .lookup(".SHELLFLAGS", scope)
            .map(|v| v.value)
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| "-c".to_string());
        let shellflags = if shellflags.contains('$') { self.make.expand(&shellflags, scope)? } else { shellflags };
        let env = self.exported_environment(scope)?;
        let mut cmd = Command::new(&shell);
        for flag in shellflags.split_whitespace() {
            cmd.arg(flag);
        }
        cmd.arg(command);
        cmd.env_clear();
        cmd.envs(&env);
        cmd.stdin(Stdio::inherit());
        cmd.stdout(Stdio::inherit());
        cmd.stderr(Stdio::inherit());
        match cmd.status() {
            Ok(status) => Ok(status),
            Err(e) => Err(self.make.fail(&format!("{}: {}: {e}", target, shell))),
        }
    }

    fn exported_environment(&mut self, scope: &Scope) -> Result<HashMap<String, String>, String> {
        let mut env = self.make.exported_environment(scope)?;
        env.insert("MAKELEVEL".to_string(), (self.make.make_level + 1).to_string());
        let flags = self.make.db.lookup_ref("MAKEFLAGS").map(|v| v.value.clone()).unwrap_or_default();
        env.insert("MAKEFLAGS".to_string(), flags.clone());
        env.insert("MFLAGS".to_string(), flags);
        Ok(env)
    }
}

/// Split a fully expanded recipe at newlines, treating backslash-newline
/// as a continuation rather than a command separator.
fn split_expanded_recipe(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut pieces = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let mut slashes = 0;
            let mut j = i;
            while j > start && bytes[j - 1] == b'\\' {
                slashes += 1;
                j -= 1;
            }
            if slashes % 2 == 0 {
                pieces.push(&text[start..i]);
                start = i + 1;
            }
        }
        i += 1;
    }
    if start <= text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}

fn split_prefixes(line: &str) -> (String, &str) {
    let mut rest = line.trim_start();
    let mut prefixes = String::new();
    loop {
        if let Some(c) = rest.chars().next() {
            if matches!(c, '@' | '-' | '+') {
                prefixes.push(c);
                rest = &rest[c.len_utf8()..];
                continue;
            }
        }
        break;
    }
    (prefixes, rest)
}

fn add_dir_file_variants(map: &mut HashMap<String, String>) {
    for key in ["@", "<", "*", "%"] {
        if let Some(value) = map.get(key).cloned() {
            map.insert(format!("{key}D"), dir_name(&value));
            map.insert(format!("{key}F"), file_name(&value));
        }
    }
    for key in ["^", "+", "?", "|"] {
        if let Some(value) = map.get(key).cloned() {
            let dirs: Vec<String> = value.split_whitespace().map(dir_name).collect();
            let files: Vec<String> = value.split_whitespace().map(file_name).collect();
            map.insert(format!("{key}D"), dirs.join(" "));
            map.insert(format!("{key}F"), files.join(" "));
        }
    }
}

fn dir_name(value: &str) -> String {
    match value.rfind('/') {
        Some(0) => "/".to_string(),
        Some(pos) => value[..pos].to_string(),
        None => ".".to_string(),
    }
}

fn file_name(value: &str) -> String {
    value.rsplit('/').next().unwrap_or("").to_string()
}

fn touch_file(path: &str) -> std::io::Result<()> {
    if Path::new(path).exists() {
        let now = SystemTime::now();
        let _ = fs::OpenOptions::new().write(true).open(path).and_then(|f| f.set_modified(now));
        Ok(())
    } else {
        fs::File::create(path).map(|_| ())
    }
}
