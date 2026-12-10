//! Makefile reading and parsing.
//!
//! Parsing is fused with evaluation: conditionals, `include`, `define`,
//! and `$(eval)` are all processed as the file is read, which is what
//! makes recursive variables and `eval` work without a separate pass.

use std::fs;
use std::path::Path;

use crate::Make;
use crate::database::Rule;
use crate::expand::{find_percent, glob, split_words};
use crate::options::split_assignment;
use crate::variable::{Export, Flavor, Origin, Scope, Variable};

#[derive(Debug, Clone)]
struct CondFrame {
    parent_active: bool,
    active: bool,
    taken: bool,
    seen_else: bool,
}

impl Make {
    fn parser_scope(&self) -> Scope {
        self.eval_scope.clone().unwrap_or_default()
    }

    fn expand_parse(&mut self, text: &str) -> Result<String, String> {
        let scope = self.parser_scope();
        self.expand(text, &scope)
    }

    pub fn parse_file(&mut self, path: &str, optional: bool) -> Result<(), String> {
        let resolved = if Path::new(path).is_file() {
            Some(path.to_string())
        } else {
            self.resolve_include(path)
        };
        let Some(resolved) = resolved else {
            if optional {
                return Ok(());
            }
            return Err(self.fail(&format!("{path}: No such file or directory")));
        };
        let text = match fs::read(&resolved) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(e) => {
                if optional {
                    return Ok(());
                }
                return Err(self.fail(&format!("{resolved}: {e}")));
            }
        };
        self.parse_file_text(&resolved, &text, false)
    }

    pub fn parse_file_text(&mut self, filename: &str, text: &str, builtin: bool) -> Result<(), String> {
        if self.parse_depth > 200 {
            return Err(self.fail("makefile include nesting too deep"));
        }
        let saved_file = self.current_file.clone();
        let saved_line = self.current_line;
        let saved_builtin = self.parsing_builtin;
        self.current_file = filename.to_string();
        self.current_line = 0;
        if builtin {
            self.parsing_builtin = true;
        }
        self.used_makefiles.push(filename.to_string());
        self.db.makefile_list.push(filename.to_string());
        self.db.define("MAKEFILE_LIST", Variable::simple(self.db.makefile_list.join(" "), Origin::File));
        self.parse_depth += 1;
        let result = self.parse_text(filename, text, builtin);
        self.parse_depth -= 1;
        self.current_file = saved_file;
        self.current_line = saved_line;
        self.parsing_builtin = saved_builtin;
        result
    }

    pub fn parse_text(&mut self, filename: &str, text: &str, builtin: bool) -> Result<(), String> {
        let saved_builtin = self.parsing_builtin;
        if builtin {
            self.parsing_builtin = true;
        }
        let result = self.parse_text_inner(filename, text);
        self.parsing_builtin = saved_builtin;
        result
    }

    fn parse_text_inner(&mut self, filename: &str, text: &str) -> Result<(), String> {
        if filename != "<eval>" && filename != "<command-line>" {
            self.current_file = filename.to_string();
        }
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let mut conds: Vec<CondFrame> = Vec::new();
        let mut recipe_rule: Option<usize> = None;
        let mut i = 0usize;

        while i < lines.len() {
            let raw = lines[i];
            i += 1;
            self.current_line = i;
            let line = raw.strip_suffix('\n').unwrap_or(raw);
            let line = line.strip_suffix('\r').unwrap_or(line);

            let active = conds.last().is_none_or(|f| f.active);

            let trimmed_start = line.trim_start();
            if let Some(kind) = conditional_kind(trimmed_start) {
                self.handle_conditional(kind, trimmed_start, &mut conds)?;
                continue;
            }

            let define_header = definition_header(trimmed_start);
            if let Some(header) = define_header {
                let (body, next) = collect_define(&lines, i);
                i = next;
                if active {
                    self.do_define(&header, &body)?;
                    recipe_rule = None;
                }
                continue;
            }
            if !active {
                continue;
            }

            let recipe_prefix = self.recipe_prefix();
            if line.starts_with(recipe_prefix) {
                if let Some(idx) = recipe_rule {
                    let mut recipe = line[recipe_prefix.len_utf8()..].to_string();
                    while ends_with_continuation(&recipe) {
                        if i >= lines.len() {
                            break;
                        }
                        let next = lines[i];
                        i += 1;
                        let next = next.strip_suffix('\n').unwrap_or(next);
                        let next = next.strip_suffix('\r').unwrap_or(next);
                        recipe.push('\n');
                        if next.starts_with(recipe_prefix) {
                            recipe.push_str(&next[recipe_prefix.len_utf8()..]);
                        } else {
                            recipe.push_str(next);
                        }
                    }
                    self.db.rules[idx].recipe.push(recipe);
                    self.db.rules[idx].recipe_lines.push(self.current_line);
                    continue;
                }
                if trimmed_start.is_empty() {
                    continue;
                }
                return Err(self.fail("recipe commences before first target"));
            }

            // Fold backslash-newline continuations for non-recipe lines.
            let mut logical = line.to_string();
            while ends_with_continuation(&logical) {
                let without = logical.pop();
                debug_assert_eq!(without, Some('\\'));
                if i >= lines.len() {
                    break;
                }
                let next = lines[i];
                i += 1;
                let next = next.strip_suffix('\n').unwrap_or(next);
                let next = next.strip_suffix('\r').unwrap_or(next);
                logical.push(' ');
                logical.push_str(next.trim_start());
            }

            let trimmed = logical.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }

            let cooked = strip_comment(&logical);
            let cooked_trimmed = cooked.trim();
            if cooked_trimmed.is_empty() {
                continue;
            }

            if let Some(rest) = strip_keyword(cooked_trimmed, "include") {
                self.do_include(rest, false)?;
                recipe_rule = None;
                continue;
            }
            if let Some(rest) = strip_keyword(cooked_trimmed, "-include") {
                self.do_include(rest, true)?;
                recipe_rule = None;
                continue;
            }
            if let Some(rest) = strip_keyword(cooked_trimmed, "sinclude") {
                self.do_include(rest, true)?;
                recipe_rule = None;
                continue;
            }
            if let Some(rest) = strip_keyword(cooked_trimmed, "vpath") {
                self.do_vpath(rest)?;
                recipe_rule = None;
                continue;
            }

            if self.try_assignment(cooked_trimmed)? {
                recipe_rule = None;
                continue;
            }

            if crate::options::find_rule_colon(cooked_trimmed).is_none() {
                // GNU make expands a line that is neither an assignment
                // nor a rule; an empty result is ignored, while a
                // non-empty result is parsed as makefile text again.
                let expanded = self.expand_parse(cooked_trimmed)?;
                if expanded.trim().is_empty() {
                    recipe_rule = None;
                    continue;
                }
                if expanded.trim() == cooked_trimmed.trim() {
                    return Err(self.fail("missing separator"));
                }
                if self.eval_depth > 100 {
                    return Err(self.fail("expanded makefile line nesting too deep"));
                }
                self.eval_depth += 1;
                let result = self.parse_text("<eval>", &expanded, self.parsing_builtin);
                self.eval_depth -= 1;
                result?;
                recipe_rule = None;
                continue;
            }

            recipe_rule = self.parse_rule(cooked_trimmed)?;
        }
        Ok(())
    }

    fn recipe_prefix(&self) -> char {
        self.db.lookup_ref(".RECIPEPREFIX").and_then(|v| v.value.chars().next()).unwrap_or('\t')
    }

    fn resolve_include(&self, name: &str) -> Option<String> {
        if Path::new(name).is_file() {
            return Some(name.to_string());
        }
        for dir in &self.opts.include_dirs {
            let candidate = Path::new(dir).join(name);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
        for dir in ["/usr/local/include", "/usr/include"] {
            let candidate = Path::new(dir).join(name);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().into_owned());
            }
        }
        None
    }

    fn do_vpath(&mut self, rest: &str) -> Result<(), String> {
        let scope = self.parser_scope();
        let expanded = self.expand(rest, &scope)?;
        let words: Vec<&str> = expanded.split_whitespace().collect();
        if words.is_empty() {
            self.db.vpaths.clear();
            return Ok(());
        }
        let pattern = words[0].to_string();
        let dirs: Vec<String> = words[1..].join(" ").split([':', ' ', '\t']).filter(|s| !s.is_empty()).map(str::to_string).collect();
        if dirs.is_empty() {
            self.db.vpaths.retain(|(p, _)| p != &pattern);
        } else if let Some((_, existing)) = self.db.vpaths.iter_mut().find(|(p, _)| p == &pattern) {
            *existing = dirs;
        } else {
            self.db.vpaths.push((pattern, dirs));
        }
        Ok(())
    }

    fn do_include(&mut self, rest: &str, optional: bool) -> Result<(), String> {
        let scope = self.parser_scope();
        let expanded = self.expand(rest, &scope)?;
        let mut names = Vec::new();
        for word in split_words(&expanded) {
            let matches = glob(word);
            if matches.is_empty() {
                names.push(word.to_string());
            } else {
                names.extend(matches);
            }
        }
        for name in names {
            self.parse_file(&name, optional)?;
        }
        Ok(())
    }

    fn try_assignment(&mut self, line: &str) -> Result<bool, String> {
        let mut rest = line;
        let mut override_ = false;
        let mut export = None;

        loop {
            if let Some(after) = strip_keyword(rest, "override") {
                override_ = true;
                rest = after;
                continue;
            }
            if let Some(after) = strip_keyword(rest, "export") {
                if after.trim().is_empty() {
                    self.db.export_all = true;
                    return Ok(true);
                }
                export = Some(Export::Yes);
                rest = after;
                continue;
            }
            if let Some(after) = strip_keyword(rest, "unexport") {
                if after.trim().is_empty() {
                    for var in self.db.vars.values_mut() {
                        var.export = Export::No;
                    }
                    return Ok(true);
                }
                export = Some(Export::No);
                rest = after;
                continue;
            }
            if let Some(after) = strip_keyword(rest, "private") {
                rest = after;
                continue;
            }
            if let Some(after) = strip_keyword(rest, "undefine") {
                let name = self.expand_parse(after.trim())?;
                for name in split_words(&name) {
                    self.db.remove(name);
                }
                return Ok(true);
            }
            break;
        }

        let Some((lhs, op, rhs)) = split_assignment(rest) else {
            if let Some(export) = export {
                let name = self.expand_parse(rest.trim())?;
                for name in split_words(&name) {
                    self.db.mark_export(name, export);
                }
                return Ok(true);
            }
            return Ok(false);
        };

        if !valid_variable_name(lhs) {
            return Ok(false);
        }
        // A colon before the left-hand side means this is a
        // target-specific variable, handled by parse_rule. The `:` in
        // `:=`/`::=` is not a rule separator.
        if colon_before_assignment(lhs, rest) {
            return Ok(false);
        }

        let name = self.expand_parse(lhs.trim())?;
        if name.trim().is_empty() {
            return Err(self.fail("empty variable name"));
        }
        self.assign(&name, op, rhs.trim_start(), override_, export)?;
        Ok(true)
    }

    pub fn assign(&mut self, name: &str, op: &str, rhs: &str, override_: bool, export: Option<Export>) -> Result<(), String> {
        let origin = if self.parsing_builtin {
            Origin::Default
        } else if override_ {
            Origin::Override
        } else {
            Origin::File
        };
        if name == ".DEFAULT_GOAL" {
            let value = self.expand_parse(rhs.trim())?;
            let value = value.trim().to_string();
            self.db.default_goal = if value.is_empty() { None } else { Some(value) };
        }
        if name == "MAKEFLAGS" && !override_ {
            // The command line already established the flags.
        }
        let existing = self.db.lookup_ref(name).cloned();
        let was_environment = existing.as_ref().is_some_and(|v| matches!(v.origin, Origin::Environment | Origin::EnvironmentOverride));
        if let Some(existing) = &existing {
            if self.opts.environment_overrides && existing.origin == Origin::Environment && origin == Origin::File && !override_ {
                let mut var = existing.clone();
                var.origin = Origin::EnvironmentOverride;
                self.db.define(name, var);
                return Ok(());
            }
            if existing.origin > origin && existing.origin != Origin::Default {
                return Ok(());
            }
        }

        let scope = self.parser_scope();
        let var = match op {
            "?=" => {
                if existing.is_some() {
                    return Ok(());
                }
                Variable::recursive(rhs.to_string(), origin)
            }
            "!=" => {
                let out = self.expand_shell(rhs)?;
                Variable::simple(out, origin)
            }
            ":=" | "::=" | ":::=" => Variable::simple(self.expand(rhs, &scope)?, origin),
            "+=" => {
                if let Some(existing) = existing {
                    let mut value = existing.value;
                    let addition = if existing.flavor == Flavor::Simple {
                        self.expand(rhs, &scope)?
                    } else {
                        rhs.to_string()
                    };
                    if !value.is_empty() && !addition.is_empty() {
                        value.push(' ');
                    }
                    value.push_str(&addition);
                    Variable {
                        value,
                        flavor: existing.flavor,
                        origin: if origin == Origin::Override { Origin::Override } else { existing.origin },
                        export: existing.export,
                        file: String::new(),
                        line: 0,
                    }
                } else {
                    Variable::recursive(rhs.to_string(), origin)
                }
            }
            _ => Variable::recursive(rhs.to_string(), origin),
        };
        let mut var = var;
        if name == "MAKEFLAGS" {
            let value = if var.flavor == Flavor::Simple {
                var.value.clone()
            } else {
                self.expand(&var.value, &scope)?
            };
            self.opts.apply_makeflags_value(&value);
            var.value = self.opts.makeflags.clone();
            var.flavor = Flavor::Simple;
            let dirs: Vec<&str> = self.opts.include_dirs.iter().map(|s| s.as_str()).filter(|s| *s != "-").collect();
            self.db.define(".INCLUDE_DIRS", Variable::simple(dirs.join(" "), Origin::File));
        }
        if let Some(export) = export {
            var.export = export;
        } else if was_environment && var.export == Export::Default {
            // Values inherited from the environment stay exported even
            // when a makefile redefines them.
            var.export = Export::Yes;
        }
        var.file = self.current_file.clone();
        var.line = self.current_line;
        self.db.define(name, var);
        Ok(())
    }

    fn try_target_assignment(&mut self, targets: &[String], rest: &str) -> Result<bool, String> {
        let mut text = rest.trim();
        let mut override_ = false;
        let mut export = None;
        loop {
            if let Some(after) = strip_keyword(text, "override") {
                override_ = true;
                text = after;
                continue;
            }
            if let Some(after) = strip_keyword(text, "export") {
                export = Some(Export::Yes);
                text = after;
                continue;
            }
            if let Some(after) = strip_keyword(text, "unexport") {
                export = Some(Export::No);
                text = after;
                continue;
            }
            if let Some(after) = strip_keyword(text, "private") {
                text = after;
                continue;
            }
            break;
        }
        let Some((lhs, op, rhs)) = split_assignment(text) else {
            return Ok(false);
        };
        if !valid_variable_name(lhs) || colon_before_assignment(lhs, text) {
            return Ok(false);
        }
        let name = self.expand_parse(lhs.trim())?;
        if name.trim().is_empty() {
            return Err(self.fail("empty variable name"));
        }
        let rhs = rhs.trim_start();
        let scope = self.parser_scope();
        let origin = if override_ { Origin::Override } else { Origin::File };
        for target in targets {
            let is_pattern = target.contains('%');
            let current = if is_pattern {
                self.db.pattern_vars.iter().find(|(p, _)| p == target).and_then(|(_, vars)| vars.get(&name).cloned())
            } else {
                self.db.target_vars.get(target).and_then(|vars| vars.get(&name).cloned())
            }
            .or_else(|| self.db.lookup_ref(&name).cloned());

            let var = match op {
                "?=" => {
                    if current.is_some() {
                        continue;
                    }
                    Variable::recursive(rhs.to_string(), origin)
                }
                "!=" => {
                    let out = self.expand_shell(rhs)?;
                    Variable::simple(out, origin)
                }
                ":=" | "::=" | ":::=" => Variable::simple(self.expand(rhs, &scope)?, origin),
                "+=" => {
                    if let Some(existing) = current {
                        let mut value = existing.value;
                        let addition = if existing.flavor == Flavor::Simple {
                            self.expand(rhs, &scope)?
                        } else {
                            rhs.to_string()
                        };
                        if !value.is_empty() && !addition.is_empty() {
                            value.push(' ');
                        }
                        value.push_str(&addition);
                        Variable {
                            value,
                            flavor: existing.flavor,
                            origin,
                            export: existing.export,
                            file: String::new(),
                            line: 0,
                        }
                    } else {
                        Variable::recursive(rhs.to_string(), origin)
                    }
                }
                _ => Variable::recursive(rhs.to_string(), origin),
            };
            let mut var = var;
            if let Some(export) = export {
                var.export = export;
            }
            var.file = self.current_file.clone();
            var.line = self.current_line;
            self.db.set_target_var(target, &name, var, is_pattern);
        }
        Ok(true)
    }

    fn parse_rule(&mut self, line: &str) -> Result<Option<usize>, String> {
        let Some((colon, double_colon, grouped)) = crate::options::find_rule_colon(line) else {
            return Err(self.fail("missing separator"));
        };
        let mut target_text = &line[..colon];
        if grouped {
            target_text = target_text.trim_end();
            if let Some(stripped) = target_text.strip_suffix('&') {
                target_text = stripped;
            }
        }
        let after = &line[colon + 1 + usize::from(double_colon)..];
        let scope = self.parser_scope();
        let target_expanded = self.expand(target_text.trim(), &scope)?;
        let targets: Vec<String> = target_expanded.split_whitespace().map(str::to_string).collect();
        if targets.is_empty() {
            return Err(self.fail("missing target pattern"));
        }

        if self.try_target_assignment(&targets, after)? {
            return Ok(None);
        }

        let mut prereq_text = after;
        let mut inline_recipe = None;
        if let Some(semi) = crate::options::find_top_semicolon(prereq_text) {
            inline_recipe = Some(prereq_text[semi + 1..].trim_start().to_string());
            prereq_text = &prereq_text[..semi];
        }

        let mut static_pattern = None;
        if let Some((colon2, _, _)) = crate::options::find_rule_colon(prereq_text) {
            let pattern = self.expand(prereq_text[..colon2].trim(), &scope)?;
            static_pattern = Some(pattern.trim().to_string());
            prereq_text = &prereq_text[colon2 + 1..];
        }

        let prereq_expanded = self.expand(prereq_text.trim(), &scope)?;
        let mut prereqs = Vec::new();
        let mut order_only = Vec::new();
        let mut in_order_only = false;
        for word in split_words(&prereq_expanded) {
            if word == "|" {
                in_order_only = true;
                continue;
            }
            if word == ".WAIT" {
                continue;
            }
            if in_order_only {
                order_only.push(word.to_string());
            } else {
                prereqs.push(word.to_string());
            }
        }

        if self.in_recipe && (!prereqs.is_empty() || !order_only.is_empty()) {
            return Err(self.fail("prerequisites cannot be defined in recipes"));
        }

        let is_pattern = targets.iter().any(|t| t.contains('%'));

        for special in &targets {
            if special == ".SUFFIXES" {
                if prereqs.is_empty() {
                    self.db.suffixes.clear();
                } else {
                    for suffix in &prereqs {
                        if !self.db.suffixes.contains(suffix) {
                            self.db.suffixes.push(suffix.clone());
                        }
                    }
                }
            } else if special == ".PHONY" {
                for p in &prereqs {
                    self.db.phony.insert(p.clone());
                }
            } else if special == ".PRECIOUS" {
                for p in &prereqs {
                    self.db.precious.insert(p.clone());
                }
            } else if special == ".INTERMEDIATE" {
                for p in &prereqs {
                    self.db.intermediate.insert(p.clone());
                }
            } else if special == ".SECONDARY" {
                for p in &prereqs {
                    self.db.secondary.insert(p.clone());
                }
            } else if special == ".NOTINTERMEDIATE" {
                for p in &prereqs {
                    self.db.not_intermediate.insert(p.clone());
                }
            } else if special == ".DELETE_ON_ERROR" {
                self.db.delete_on_error = true;
            } else if special == ".ONESHELL" {
                self.db.one_shell = true;
            } else if special == ".POSIX" {
                self.db.posix = true;
            } else if special == ".EXPORT_ALL_VARIABLES" {
                self.db.export_all = true;
            } else if special == ".SILENT" {
                if prereqs.is_empty() {
                    self.db.all_silent = true;
                } else {
                    for p in &prereqs {
                        self.db.silent_targets.insert(p.clone());
                    }
                }
            } else if special == ".IGNORE" {
                if prereqs.is_empty() {
                    self.db.all_ignore = true;
                } else {
                    for p in &prereqs {
                        self.db.ignore_targets.insert(p.clone());
                    }
                }
            }
        }

        // Suffix rules: `.c.o:` means `%.o: %.c`.
        if !is_pattern && prereqs.is_empty() && static_pattern.is_none() && targets.len() == 1 {
            let t = &targets[0];
            if let Some(rule) = suffix_rule(t, &mut self.db.suffixes) {
                let mut rule = rule;
                rule.recipe = inline_recipe.into_iter().collect();
                rule.recipe_lines = if rule.recipe.is_empty() { Vec::new() } else { vec![self.current_line] };
                rule.builtin = self.parsing_builtin;
                rule.file = self.current_file.clone();
                rule.line = self.current_line;
                let idx = self.db.add_rule(rule);
                return Ok(Some(idx));
            }
        }

        let recipe: Vec<String> = inline_recipe.into_iter().collect();
        let recipe_lines = if recipe.is_empty() { Vec::new() } else { vec![self.current_line] };
        let rule = Rule {
            targets: targets.clone(),
            prereqs,
            order_only,
            static_pattern,
            recipe,
            recipe_lines,
            double_colon,
            grouped,
            is_pattern,
            builtin: self.parsing_builtin,
            file: self.current_file.clone(),
            line: self.current_line,
        };
        let idx = self.db.add_rule(rule);

        if !self.parsing_builtin
            && self.db.default_goal.is_none()
            && let Some(first) = targets.iter().find(|t| !t.starts_with('.') || t.contains('/'))
        {
            self.db.default_goal = Some(first.clone());
        }
        Ok(Some(idx))
    }

    fn handle_conditional(&mut self, kind: CondKind, line: &str, conds: &mut Vec<CondFrame>) -> Result<(), String> {
        let parent_active = conds.last().is_none_or(|f| f.active);
        match kind {
            CondKind::Ifeq | CondKind::Ifneq => {
                let rest = strip_directive(line, if kind == CondKind::Ifeq { "ifeq" } else { "ifneq" });
                let (a, b) = parse_conditional_args(rest).ok_or_else(|| self.fail("invalid syntax in conditional"))?;
                let a = self.expand_parse(&a)?;
                let b = self.expand_parse(&b)?;
                let equal = a == b;
                let truth = if kind == CondKind::Ifeq { equal } else { !equal };
                let active = parent_active && truth;
                conds.push(CondFrame {
                    parent_active,
                    active,
                    taken: active,
                    seen_else: false,
                });
            }
            CondKind::Ifdef | CondKind::Ifndef => {
                let rest = strip_directive(line, if kind == CondKind::Ifdef { "ifdef" } else { "ifndef" });
                let name = self.expand_parse(rest.trim())?;
                let scope = self.parser_scope();
                let defined = self.db.lookup(name.trim(), &scope).map(|v| !v.value.is_empty()).unwrap_or(false);
                let truth = if kind == CondKind::Ifdef { defined } else { !defined };
                let active = parent_active && truth;
                conds.push(CondFrame {
                    parent_active,
                    active,
                    taken: active,
                    seen_else: false,
                });
            }
            CondKind::Else => {
                let Some(frame) = conds.last_mut() else {
                    return Err(self.fail("extraneous `else'"));
                };
                if frame.seen_else {
                    return Err(self.fail("only one `else' per conditional"));
                }
                frame.seen_else = true;
                frame.active = frame.parent_active && !frame.taken;
                if frame.active {
                    frame.taken = true;
                }
            }
            CondKind::Endif => {
                if conds.pop().is_none() {
                    return Err(self.fail("extraneous `endif'"));
                }
            }
        }
        Ok(())
    }

    fn do_define(&mut self, header: &str, body: &str) -> Result<(), String> {
        let mut text = header.trim();
        let mut override_ = false;
        let mut export = None;
        loop {
            if let Some(after) = strip_keyword(text, "override") {
                override_ = true;
                text = after;
                continue;
            }
            if let Some(after) = strip_keyword(text, "export") {
                export = Some(Export::Yes);
                text = after;
                continue;
            }
            if let Some(after) = strip_keyword(text, "private") {
                text = after;
                continue;
            }
            break;
        }
        let text = text.trim_start();
        let text = text.strip_prefix("define").map(|s| s.trim_start()).unwrap_or(text);
        let (name, op) = if let Some((lhs, op, rhs)) = split_assignment(text) {
            let _ = rhs;
            (lhs.trim().to_string(), op)
        } else {
            (text.trim().to_string(), "=")
        };
        let name = self.expand_parse(&name)?;
        if name.trim().is_empty() {
            return Err(self.fail("empty variable name"));
        }
        let origin = if override_ { Origin::Override } else { Origin::File };
        let flavor = match op {
            ":=" | "::=" | ":::=" => Flavor::Simple,
            _ => Flavor::Recursive,
        };
        let value = if flavor == Flavor::Simple { self.expand_parse(body)? } else { body.to_string() };
        let mut var = Variable {
            value,
            flavor,
            origin,
            export: export.unwrap_or(Export::Default),
            file: String::new(),
            line: 0,
        };
        if let Some(export) = export {
            var.export = export;
        }
        var.file = self.current_file.clone();
        var.line = self.current_line;
        self.db.define(&name, var);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CondKind {
    Ifeq,
    Ifneq,
    Ifdef,
    Ifndef,
    Else,
    Endif,
}

fn conditional_kind(line: &str) -> Option<CondKind> {
    let word = line.split_whitespace().next()?;
    match word {
        "ifeq" => Some(CondKind::Ifeq),
        "ifneq" => Some(CondKind::Ifneq),
        "ifdef" => Some(CondKind::Ifdef),
        "ifndef" => Some(CondKind::Ifndef),
        "else" => Some(CondKind::Else),
        "endif" => Some(CondKind::Endif),
        _ => None,
    }
}

fn strip_directive<'a>(line: &'a str, directive: &str) -> &'a str {
    line.trim_start().strip_prefix(directive).unwrap_or(line).trim_start()
}

fn parse_conditional_args(text: &str) -> Option<(String, String)> {
    let text = text.trim();
    if let Some(inner) = text.strip_prefix('(') {
        let inner = inner.strip_suffix(')').unwrap_or(inner);
        let comma = find_arg_comma(inner)?;
        return Some((inner[..comma].trim().to_string(), inner[comma + 1..].trim().to_string()));
    }
    let (a, rest) = parse_quoted(text)?;
    let (b, _) = parse_quoted(rest.trim_start())?;
    Some((a, b))
}

fn find_arg_comma(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0;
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
            b',' if depth == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_quoted(text: &str) -> Option<(String, &str)> {
    let text = text.trim_start();
    let mut chars = text.chars();
    let quote = chars.next()?;
    if quote != '"' && quote != '\'' {
        // GNU make also accepts two bare words separated by whitespace.
        let end = text.find(char::is_whitespace).unwrap_or(text.len());
        return Some((text[..end].to_string(), &text[end..]));
    }
    let rest = &text[quote.len_utf8()..];
    let end = rest.find(quote)?;
    Some((rest[..end].to_string(), &rest[end + quote.len_utf8()..]))
}

fn definition_header(line: &str) -> Option<String> {
    let mut text = line;
    loop {
        let mut stripped = false;
        for prefix in ["override", "export", "private"] {
            if let Some(after) = strip_keyword(text, prefix) {
                text = after;
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    if text == "define" || text.starts_with("define ") || text.starts_with("define\t") {
        return Some(text.to_string());
    }
    None
}

fn collect_define(lines: &[&str], mut i: usize) -> (String, usize) {
    let mut depth = 1;
    let mut body = String::new();
    while i < lines.len() {
        let raw = lines[i];
        i += 1;
        let line = raw.strip_suffix('\n').unwrap_or(raw);
        let line = line.strip_suffix('\r').unwrap_or(line);
        let trimmed = line.trim_start();
        if definition_header(trimmed).is_some() {
            depth += 1;
        } else if trimmed == "endef" || trimmed.starts_with("endef ") {
            depth -= 1;
            if depth == 0 {
                break;
            }
        }
        if !body.is_empty() {
            body.push('\n');
        }
        body.push_str(line);
    }
    (body, i)
}

fn valid_variable_name(lhs: &str) -> bool {
    let name = lhs.trim();
    !name.is_empty() && !name.contains(char::is_whitespace) && !name.contains([';', '"', '\'', ':'])
}

fn colon_before_assignment(lhs: &str, line: &str) -> bool {
    match crate::options::find_rule_colon(line) {
        Some((pos, _, _)) => pos < lhs.trim_end().len(),
        None => false,
    }
}

fn suffix_rule(target: &str, suffixes: &mut Vec<String>) -> Option<Rule> {
    if !target.starts_with('.') || target == "." || target == ".." || target.contains('/') {
        return None;
    }
    let rest = &target[1..];
    let dot = rest.find('.')?;
    let src = &rest[..dot];
    let dst = &rest[dot + 1..];
    if src.is_empty() || dst.is_empty() || src.contains('.') || dst.contains('.') {
        return None;
    }
    let src_suffix = format!(".{src}");
    let dst_suffix = format!(".{dst}");
    if !suffixes.iter().any(|s| s == &src_suffix) {
        suffixes.push(src_suffix.clone());
    }
    if !suffixes.iter().any(|s| s == &dst_suffix) {
        suffixes.push(dst_suffix.clone());
    }
    Some(Rule {
        targets: vec![format!("%{dst_suffix}")],
        prereqs: vec![format!("%{src_suffix}")],
        is_pattern: true,
        ..Rule::default()
    })
}

fn ends_with_continuation(s: &str) -> bool {
    let count = s.chars().rev().take_while(|&c| c == '\\').count();
    count % 2 == 1
}

fn strip_keyword<'a>(s: &'a str, keyword: &str) -> Option<&'a str> {
    let s = s.trim_start();
    let rest = s.strip_prefix(keyword)?;
    if rest.is_empty() {
        return Some(rest);
    }
    if rest.starts_with(char::is_whitespace) { Some(rest.trim_start()) } else { None }
}

/// Remove a makefile comment, honoring `\#` escapes and `#` inside a
/// variable reference (which GNU make treats literally).
pub fn strip_comment(line: &str) -> String {
    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() && bytes[i + 1] == b'#' => {
                out.push('#');
                i += 2;
            }
            b'$' if i + 1 < bytes.len() && (bytes[i + 1] == b'(' || bytes[i + 1] == b'{') => {
                let open = bytes[i + 1];
                let close = if open == b'(' { b')' } else { b'}' };
                let start = i;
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
                out.push_str(&line[start..i]);
            }
            b'#' => break,
            other => {
                out.push(other as char);
                i += 1;
            }
        }
    }
    out
}

/// Expose pattern detection for the parser's static-pattern checks.
pub fn is_pattern_target(target: &str) -> bool {
    find_percent(target).is_some()
}
