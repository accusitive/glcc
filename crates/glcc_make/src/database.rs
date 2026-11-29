//! The makefile database: variables, explicit rules, pattern rules,
//! and the special features tracked by `.PHONY` and friends.

use std::collections::{HashMap, HashSet};

use crate::variable::{Export, Flavor, Origin, Scope, Variable};

#[derive(Debug, Clone, Default)]
pub struct Rule {
    pub targets: Vec<String>,
    pub prereqs: Vec<String>,
    pub order_only: Vec<String>,
    /// `Some(pattern)` marks a static pattern rule. `prereqs` then holds
    /// prerequisite *patterns* rather than concrete names.
    pub static_pattern: Option<String>,
    pub recipe: Vec<String>,
    /// Source line for each recipe entry, for diagnostics.
    pub recipe_lines: Vec<usize>,
    pub double_colon: bool,
    pub grouped: bool,
    pub is_pattern: bool,
    pub builtin: bool,
    pub file: String,
    pub line: usize,
}

impl Rule {
    pub fn is_special(&self) -> bool {
        self.targets.iter().any(|t| t.starts_with('.'))
    }
}

#[derive(Debug, Default)]
pub struct Database {
    pub vars: HashMap<String, Variable>,
    pub rules: Vec<Rule>,
    pub explicit_index: HashMap<String, Vec<usize>>,
    pub pattern_rules: Vec<usize>,
    pub target_vars: HashMap<String, HashMap<String, Variable>>,
    pub pattern_vars: Vec<(String, HashMap<String, Variable>)>,
    pub phony: HashSet<String>,
    pub silent_targets: HashSet<String>,
    pub ignore_targets: HashSet<String>,
    pub precious: HashSet<String>,
    pub intermediate: HashSet<String>,
    pub secondary: HashSet<String>,
    pub not_intermediate: HashSet<String>,
    pub suffixes: Vec<String>,
    pub vpaths: Vec<(String, Vec<String>)>,
    pub default_recipe: Option<Vec<String>>,
    pub delete_on_error: bool,
    pub one_shell: bool,
    pub export_all: bool,
    pub posix: bool,
    pub all_silent: bool,
    pub all_ignore: bool,
    pub default_goal: Option<String>,
    pub makefile_list: Vec<String>,
    pub includes: Vec<String>,
    pub loaded_makefiles: HashSet<String>,
    pub shell_status: Option<i32>,
}

impl Database {
    pub fn new() -> Self {
        Database::default()
    }

    pub fn define(&mut self, name: &str, var: Variable) {
        self.vars.insert(name.to_string(), var);
    }

    pub fn remove(&mut self, name: &str) {
        self.vars.remove(name);
    }

    pub fn lookup(&self, name: &str, scope: &Scope) -> Option<Variable> {
        if let Some(value) = scope.automatic.get(name) {
            return Some(Variable::simple(value.clone(), Origin::Automatic));
        }
        if let Some(var) = scope.locals.get(name) {
            return Some(var.clone());
        }
        if let Some(var) = scope.target_vars.get(name) {
            return Some(var.clone());
        }
        self.vars.get(name).cloned()
    }

    pub fn lookup_ref(&self, name: &str) -> Option<&Variable> {
        self.vars.get(name)
    }

    pub fn origin(&self, name: &str, scope: &Scope) -> Origin {
        if scope.automatic.contains_key(name) {
            return Origin::Automatic;
        }
        if let Some(var) = scope.locals.get(name) {
            return var.origin;
        }
        if let Some(var) = scope.target_vars.get(name) {
            return var.origin;
        }
        self.vars.get(name).map_or(Origin::Undefined, |v| v.origin)
    }

    pub fn flavor(&self, name: &str, scope: &Scope) -> Option<Flavor> {
        if scope.automatic.contains_key(name) {
            return Some(Flavor::Simple);
        }
        scope
            .locals
            .get(name)
            .or_else(|| scope.target_vars.get(name))
            .or_else(|| self.vars.get(name))
            .map(|v| v.flavor)
    }

    pub fn variable_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.vars.keys().cloned().collect();
        names.sort();
        names
    }

    pub fn add_rule(&mut self, rule: Rule) -> usize {
        let idx = self.rules.len();
        if rule.is_pattern {
            self.pattern_rules.push(idx);
        } else {
            for target in &rule.targets {
                self.explicit_index.entry(target.clone()).or_default().push(idx);
            }
        }
        self.rules.push(rule);
        idx
    }

    pub fn add_target_rule_index(&mut self, rule_idx: usize, target: &str) {
        self.explicit_index.entry(target.to_string()).or_default().push(rule_idx);
    }

    pub fn rules_for(&self, target: &str) -> Vec<&Rule> {
        self.explicit_index
            .get(target)
            .map(|indices| indices.iter().map(|&i| &self.rules[i]).collect())
            .unwrap_or_default()
    }

    pub fn pattern_rules(&self) -> Vec<&Rule> {
        self.pattern_rules.iter().map(|&i| &self.rules[i]).collect()
    }

    pub fn set_target_var(&mut self, target: &str, name: &str, var: Variable, is_pattern: bool) {
        if is_pattern {
            if let Some((_, map)) = self.pattern_vars.iter_mut().find(|(pattern, _)| pattern == target) {
                map.insert(name.to_string(), var);
            } else {
                let mut map = HashMap::new();
                map.insert(name.to_string(), var);
                self.pattern_vars.push((target.to_string(), map));
            }
        } else {
            self.target_vars.entry(target.to_string()).or_default().insert(name.to_string(), var);
        }
    }

    pub fn target_scope(&self, target: &str) -> Scope {
        let mut merged: HashMap<String, Variable> = HashMap::new();
        for (pattern, vars) in &self.pattern_vars {
            if let Some(stem) = crate::expand::pattern_match(pattern, target) {
                for (name, var) in vars {
                    let mut var = var.clone();
                    if var.flavor == Flavor::Recursive {
                        var.value = crate::expand::substitute_percent(&var.value, &stem);
                    }
                    merged.insert(name.clone(), var);
                }
            }
        }
        if let Some(vars) = self.target_vars.get(target) {
            for (name, var) in vars {
                merged.insert(name.clone(), var.clone());
            }
        }
        Scope::with_target(target, merged)
    }

    pub fn is_phony(&self, target: &str) -> bool {
        self.phony.contains(target)
    }

    pub fn mark_export(&mut self, name: &str, export: Export) {
        if let Some(var) = self.vars.get_mut(name) {
            var.export = export;
        } else if export == Export::Yes {
            self.vars.insert(
                name.to_string(),
                Variable {
                    value: String::new(),
                    flavor: Flavor::Recursive,
                    origin: Origin::File,
                    export,
                    file: String::new(),
                    line: 0,
                },
            );
        }
    }

    pub fn explicit_rule_count(&self, target: &str) -> usize {
        self.explicit_index.get(target).map_or(0, |v| v.len())
    }

    pub fn has_rule(&self, target: &str) -> bool {
        self.explicit_index.contains_key(target)
    }

    pub fn has_recipe(&self, target: &str) -> bool {
        self.rules_for(target).iter().any(|rule| !rule.recipe.is_empty()) || (self.rules_for(target).is_empty() && self.default_recipe.is_some())
    }
}
