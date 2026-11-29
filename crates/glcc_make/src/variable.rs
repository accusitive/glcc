//! Variables, their flavours, and their origins.
//!
//! GNU make distinguishes *recursive* variables (the value is expanded
//! at use time) from *simple* variables (the value is expanded once, at
//! assignment time), and tracks where a definition came from so that
//! command-line and environment assignments have the right precedence.

use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flavor {
    Recursive,
    Simple,
}

impl Flavor {
    pub fn as_str(self) -> &'static str {
        match self {
            Flavor::Recursive => "recursive",
            Flavor::Simple => "simple",
        }
    }
}

/// Where a variable definition came from. The ordering is also the
/// precedence order used when applying an assignment: a higher origin
/// wins over a lower one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Origin {
    Undefined = 0,
    Default = 1,
    Environment = 2,
    File = 3,
    EnvironmentOverride = 4,
    CommandLine = 5,
    Override = 6,
    Automatic = 7,
}

impl Origin {
    pub fn as_str(self) -> &'static str {
        match self {
            Origin::Undefined => "undefined",
            Origin::Default => "default",
            Origin::Environment => "environment",
            Origin::File => "file",
            Origin::EnvironmentOverride => "environment override",
            Origin::CommandLine => "command line",
            Origin::Override => "override",
            Origin::Automatic => "automatic",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Export {
    Default,
    Yes,
    No,
}

#[derive(Debug, Clone)]
pub struct Variable {
    pub value: String,
    pub flavor: Flavor,
    pub origin: Origin,
    pub export: Export,
    /// Where the definition came from, for diagnostics produced while
    /// expanding a recursive variable.
    pub file: String,
    pub line: usize,
}

impl Variable {
    pub fn recursive(value: impl Into<String>, origin: Origin) -> Self {
        Variable {
            value: value.into(),
            flavor: Flavor::Recursive,
            origin,
            export: Export::Default,
            file: String::new(),
            line: 0,
        }
    }

    pub fn simple(value: impl Into<String>, origin: Origin) -> Self {
        Variable {
            value: value.into(),
            flavor: Flavor::Simple,
            origin,
            export: Export::Default,
            file: String::new(),
            line: 0,
        }
    }

    pub fn is_exported_by_default(&self) -> bool {
        match self.export {
            Export::Yes => true,
            Export::No => false,
            Export::Default => !matches!(self.origin, Origin::Default | Origin::File),
        }
    }
}

/// An expansion context. Automatic variables and `call`/`foreach`
/// locals shadow target-specific and global variables, in that order.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub automatic: HashMap<String, String>,
    pub locals: HashMap<String, Variable>,
    pub target_vars: HashMap<String, Variable>,
    pub target: Option<String>,
}

impl Scope {
    pub fn with_target(target: impl Into<String>, vars: HashMap<String, Variable>) -> Self {
        Scope {
            automatic: HashMap::new(),
            locals: HashMap::new(),
            target_vars: vars,
            target: Some(target.into()),
        }
    }
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
