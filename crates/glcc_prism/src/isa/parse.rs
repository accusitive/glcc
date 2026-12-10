//! The `.isa` parser and lexer.

use std::format;
use std::string::String;
use std::vec::Vec;

use smallvec::SmallVec;

use crate::interface::{Interface, InterfaceLeaf, SamplerVar, UniformLeaf, UniformVar};
use crate::ir::{Alu, Body, CmpCode, Lod, Op, Program, RegTy, Setp, Src, Stage, Stmt, Swizzle, Tex, VReg};

use super::tables::{AluForm, alu_from_text, lane_from_char, ty_from_text};

/// Parse `.isa` text back into a program. The text must have been
/// produced by [`print`] (or match its grammar exactly); errors carry
/// the line number.
pub fn parse(text: &str) -> Result<Program, String> {
    let mut parser = Parser::new(text);
    parser.parse_program()
}

struct Parser {
    tokens: Vec<(Token, usize)>,
    pos: usize,
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Newline,
    Ident(String),
    /// `%<number>` — a virtual register or predicate.
    VReg(u32),
    /// `v<number>` — an input register.
    Input(u32),
    /// `c<number>` — a c-register.
    CReg(u32),
    /// `u<number>` — a uniform object.
    Uniform(u32),
    /// `s<number>` — a sampler.
    Sampler(u32),
    /// `o<number>` — an output slot.
    Output(u32),
    Float(f32),
    Int(i32),
    Symbol(char),
}

impl Parser {
    fn new(text: &str) -> Parser {
        let mut tokens = Vec::new();
        let mut line = 1usize;
        let mut chars = text.chars().peekable();
        while let Some(&ch) = chars.peek() {
            match ch {
                '\n' => {
                    tokens.push((Token::Newline, line));
                    line += 1;
                    chars.next();
                }
                ' ' | '\t' | '\r' => {
                    chars.next();
                }
                ';' => {
                    while let Some(&c) = chars.peek() {
                        if c == '\n' {
                            break;
                        }
                        chars.next();
                    }
                }
                _ => {
                    let token = lex_token(&mut chars);
                    tokens.push((token, line));
                }
            }
        }
        Parser { tokens, pos: 0 }
    }

    fn err(&self, message: &str) -> String {
        let line = self.tokens.get(self.pos).map(|(_, l)| *l).unwrap_or(0);
        format!("prism isa: line {line}: {message}")
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos).map(|(t, _)| t)
    }

    fn bump(&mut self) -> Option<Token> {
        let token = self.tokens.get(self.pos).map(|(t, _)| t.clone());
        if token.is_some() {
            self.pos += 1;
        }
        token
    }

    fn eat_newlines(&mut self) {
        while matches!(self.peek(), Some(Token::Newline)) {
            self.pos += 1;
        }
    }

    fn expect_symbol(&mut self, ch: char) -> Result<(), String> {
        match self.bump() {
            Some(Token::Symbol(c)) if c == ch => Ok(()),
            other => Err(self.err(&format!("expected '{ch}', got {other:?}"))),
        }
    }

    fn expect_keyword(&mut self, keyword: &str) -> Result<(), String> {
        match self.bump() {
            Some(Token::Ident(text)) if text == keyword => Ok(()),
            other => Err(self.err(&format!("expected '{keyword}', got {other:?}"))),
        }
    }

    fn peek_keyword(&self, keyword: &str) -> bool {
        matches!(self.peek(), Some(Token::Ident(text)) if text == keyword)
    }

    fn parse_program(&mut self) -> Result<Program, String> {
        self.eat_newlines();
        self.expect_keyword("shader")?;
        self.expect_symbol('@')?;
        let name = match self.bump() {
            Some(Token::Ident(name)) => name,
            other => return Err(self.err(&format!("expected the shader name, got {other:?}"))),
        };
        self.expect_symbol(':')?;
        let stage = match self.bump() {
            Some(Token::Ident(stage)) => match stage.as_str() {
                "vertex" => Stage::Vertex,
                "fragment" => Stage::Fragment,
                other => return Err(self.err(&format!("unknown stage '{other}'"))),
            },
            other => return Err(self.err(&format!("expected a stage, got {other:?}"))),
        };
        let mut interface = Interface {
            stage,
            entry: name.clone(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            uniforms: Vec::new(),
            samplers: Vec::new(),
        };
        loop {
            self.eat_newlines();
            if self.peek_keyword("dcl") {
                self.parse_dcl(&mut interface)?;
            } else {
                break;
            }
        }
        let mut program = Program {
            name,
            stage,
            interface,
            regs: Vec::new(),
            body: Body::new(),
        };
        program.body = self.parse_body(0, &mut program)?;
        Ok(program)
    }

    fn parse_dcl(&mut self, interface: &mut Interface) -> Result<(), String> {
        self.expect_keyword("dcl")?;
        // The printer spells `dcl.input`; accept the bare form too.
        if matches!(self.peek(), Some(Token::Symbol('.'))) {
            self.expect_symbol('.')?;
        }
        let kind = match self.bump() {
            Some(Token::Ident(kind)) => kind,
            other => return Err(self.err(&format!("expected a declaration kind, got {other:?}"))),
        };
        match kind.as_str() {
            "input" | "output" => {
                let class = if kind == "input" { TokenClass::Input } else { TokenClass::Output };
                let index = self.expect_reg(class)?;
                self.expect_symbol(':')?;
                let ty = self.parse_ty()?;
                let semantic = self.expect_semantic()?;
                let leaf = InterfaceLeaf { semantic, ty };
                let list = if kind == "input" { &mut interface.inputs } else { &mut interface.outputs };
                if index as usize != list.len() {
                    return Err(self.err(&format!("{kind} registers must be declared in order")));
                }
                list.push(leaf);
            }
            "uniform" => {
                let index = self.expect_reg(TokenClass::Uniform)?;
                self.expect_keyword("name")?;
                self.expect_symbol('(')?;
                let name = match self.bump() {
                    Some(Token::Ident(name)) => name,
                    other => return Err(self.err(&format!("expected the uniform name, got {other:?}"))),
                };
                self.expect_symbol(')')?;
                let mut leaves = Vec::new();
                while matches!(self.peek(), Some(Token::CReg(_))) {
                    let reg = match self.bump() {
                        Some(Token::CReg(reg)) => reg,
                        _ => unreachable!("peeked"),
                    };
                    let lane = if matches!(self.peek(), Some(Token::Symbol('.'))) {
                        self.expect_symbol('.')?;
                        self.expect_lane()?
                    } else {
                        0
                    };
                    self.expect_symbol('=')?;
                    let ty = self.parse_ty()?;
                    leaves.push(UniformLeaf {
                        path: Vec::new(),
                        ty,
                        creg: reg as u8,
                        lane,
                        std140_offset: 0,
                    });
                    if matches!(self.peek(), Some(Token::Symbol(','))) {
                        self.expect_symbol(',')?;
                    } else {
                        break;
                    }
                }
                if index as usize != interface.uniforms.len() {
                    return Err(self.err("uniforms must be declared in order"));
                }
                interface.uniforms.push(UniformVar {
                    name,
                    creg: leaves.first().map(|leaf| leaf.creg).unwrap_or(0),
                    leaves,
                    std140_size: 0,
                });
            }
            "sampler" => {
                let index = self.expect_reg(TokenClass::Sampler)?;
                self.expect_keyword("name")?;
                self.expect_symbol('(')?;
                let name = match self.bump() {
                    Some(Token::Ident(name)) => name,
                    other => return Err(self.err(&format!("expected the sampler name, got {other:?}"))),
                };
                self.expect_symbol(')')?;
                if index as usize != interface.samplers.len() {
                    return Err(self.err("samplers must be declared in order"));
                }
                interface.samplers.push(SamplerVar { name });
            }
            other => return Err(self.err(&format!("unknown declaration kind '{other}'"))),
        }
        Ok(())
    }

    fn expect_semantic(&mut self) -> Result<String, String> {
        self.expect_keyword("semantic")?;
        self.expect_symbol('(')?;
        let name = match self.bump() {
            Some(Token::Ident(name)) => name,
            other => return Err(self.err(&format!("expected a semantic name, got {other:?}"))),
        };
        self.expect_symbol(')')?;
        Ok(name)
    }

    fn expect_lane(&mut self) -> Result<u8, String> {
        match self.bump() {
            Some(Token::Ident(text)) if text.len() == 1 => match text.chars().next().and_then(lane_from_char) {
                Some(lane) => Ok(lane),
                None => Err(self.err(&format!("unknown lane '{text}'"))),
            },
            other => Err(self.err(&format!("expected a lane, got {other:?}"))),
        }
    }

    fn expect_reg(&mut self, class: TokenClass) -> Result<u32, String> {
        match self.bump() {
            Some(token) if class.matches(&token) => Ok(reg_number(&token).expect("class matched")),
            other => Err(self.err(&format!("expected a {}, got {other:?}", class.name()))),
        }
    }

    fn parse_ty(&mut self) -> Result<RegTy, String> {
        match self.bump() {
            Some(Token::Ident(text)) => ty_from_text(&text).ok_or_else(|| self.err(&format!("unknown type '{text}'"))),
            other => Err(self.err(&format!("expected a type, got {other:?}"))),
        }
    }

    /// Statements until the closing brace at `depth` (or end of input
    /// at depth 0), consuming the brace. Regions nest (a loop body
    /// holds ifs, a loop nest holds loops), so pending regions form a
    /// stack; region joins ride `phi` statements: an `if`'s follow it
    /// (then/else labels), a loop's carried phis lead its body
    /// (entry/continue labels) and its exit phis follow its closing
    /// brace (break labels).
    fn parse_body(&mut self, depth: usize, program: &mut Program) -> Result<Body, String> {
        enum Region {
            /// An `if` awaiting its declared join phis.
            If {
                pred: u32,
                then: Body,
                els: Body,
                joins: Vec<u32>,
                results: Vec<(VReg, VReg, VReg)>,
            },
            /// A `loop`: body statements until its `}`, then its
            /// declared exit phis (`collected` gathers them).
            Loop {
                carried: Vec<(VReg, VReg)>,
                body: Body,
                closed: bool,
                exits: Vec<u32>,
                collected: Vec<VReg>,
            },
        }
        let mut body = Body::new();
        let mut stack: Vec<Region> = Vec::new();
        // Build a pending region's statement (its phis collected).
        fn region_stmt(region: Region) -> Result<Stmt, String> {
            Ok(match region {
                Region::If { pred, then, els, joins, results } => {
                    if results.len() != joins.len() {
                        return Err(format!("an if is missing its declared join phis ({} of {})", results.len(), joins.len()));
                    }
                    Stmt::If {
                        pred: VReg(pred),
                        then,
                        els,
                        results,
                    }
                }
                Region::Loop {
                    carried,
                    body,
                    closed: _,
                    exits,
                    collected,
                } => Stmt::Loop {
                    carried,
                    body,
                    results: if collected.is_empty() { exits.into_iter().map(VReg).collect() } else { collected },
                },
            })
        }
        // Route a statement: into the innermost open loop's body, or —
        // after flushing whatever is pending — into the enclosing
        // body.
        macro_rules! route {
            ($stmt:expr) => {{
                let stmt = $stmt;
                let lands_in_loop = matches!(stack.last(), Some(Region::Loop { closed: false, .. }));
                if !lands_in_loop {
                    while let Some(top) = stack.last() {
                        if matches!(top, Region::Loop { closed: false, .. }) {
                            break;
                        }
                        let region = stack.pop().expect("checked");
                        let stmt = region_stmt(region)?;
                        match stack.last_mut() {
                            Some(Region::Loop { body: inner, closed: false, .. }) => inner.stmts.push(stmt),
                            _ => body.stmts.push(stmt),
                        }
                    }
                }
                match stack.last_mut() {
                    Some(Region::Loop { body: inner, closed: false, .. }) => inner.stmts.push(stmt),
                    _ => body.stmts.push(stmt),
                }
            }};
        }
        loop {
            self.eat_newlines();
            let peeked = self.peek().cloned();
            match peeked {
                None => {
                    if depth > 0 && !stack.is_empty() {
                        return Err(self.err("unexpected end of input inside a region"));
                    }
                    // Flush any pending regions into the body.
                    while let Some(region) = stack.pop() {
                        let stmt = region_stmt(region)?;
                        match stack.last_mut() {
                            Some(Region::Loop { body: inner, closed: false, .. }) => inner.stmts.push(stmt),
                            _ => body.stmts.push(stmt),
                        }
                    }
                    return Ok(body);
                }
                Some(Token::Symbol('}')) => {
                    if stack.is_empty() {
                        if depth == 0 {
                            return Err(self.err("unexpected '}'"));
                        }
                        // The enclosing arm's closing brace.
                        self.pos += 1;
                        return Ok(body);
                    }
                    self.pos += 1;
                    // Braces close loops; an `if` owns no brace of its
                    // own (its arms were parsed recursively), so a `}`
                    // under a pending if first flushes the if, then
                    // closes the loop it sits in.
                    match stack.last_mut() {
                        Some(Region::Loop { closed, .. }) if !*closed => {
                            *closed = true;
                            continue;
                        }
                        _ => {}
                    }
                    if stack.is_empty() {
                        return Ok(body);
                    }
                    // Flush the pending region into its parent, then
                    // close the loop this brace belongs to.
                    let region = stack.pop().expect("checked");
                    let stmt = region_stmt(region)?;
                    match stack.last_mut() {
                        Some(Region::Loop { body: inner, closed: false, .. }) => inner.stmts.push(stmt),
                        _ => body.stmts.push(stmt),
                    }
                    match stack.last_mut() {
                        Some(Region::Loop { closed, .. }) if !*closed => *closed = true,
                        _ => return Ok(body),
                    }
                }
                Some(Token::Ident(word)) if word == "if" => {
                    self.pos += 1;
                    let pred = self.expect_reg(TokenClass::VReg)?;
                    program.set_reg_ty(VReg(pred), RegTy::Pred)?;
                    // The if declares its join registers up front, so
                    // each following phi has an unambiguous owner.
                    let mut joins = Vec::new();
                    if matches!(self.peek(), Some(Token::Symbol('-'))) {
                        self.expect_symbol('-')?;
                        self.expect_symbol('>')?;
                        while matches!(self.peek(), Some(Token::VReg(_))) {
                            let join = self.expect_reg(TokenClass::VReg)?;
                            let ty = if matches!(self.peek(), Some(Token::Symbol(':'))) {
                                self.expect_symbol(':')?;
                                Some(self.parse_ty()?)
                            } else {
                                None
                            };
                            if let Some(ty) = ty {
                                program.set_reg_ty(VReg(join), ty)?;
                            }
                            joins.push(join);
                            if matches!(self.peek(), Some(Token::Symbol(','))) {
                                self.expect_symbol(',')?;
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect_symbol('{')?;
                    let then = self.parse_body(depth + 1, program)?;
                    let els = if self.peek_keyword("else") {
                        self.pos += 1;
                        self.expect_symbol('{')?;
                        self.parse_body(depth + 1, program)?
                    } else {
                        Body::new()
                    };
                    stack.push(Region::If {
                        pred,
                        then,
                        els,
                        joins,
                        results: Vec::new(),
                    });
                }
                Some(Token::Ident(word)) if word == "loop" => {
                    self.pos += 1;
                    // The loop declares its exit registers up front.
                    let mut exits = Vec::new();
                    if matches!(self.peek(), Some(Token::Symbol('-'))) {
                        self.expect_symbol('-')?;
                        self.expect_symbol('>')?;
                        while matches!(self.peek(), Some(Token::VReg(_))) {
                            let exit = self.expect_reg(TokenClass::VReg)?;
                            if matches!(self.peek(), Some(Token::Symbol(':'))) {
                                self.expect_symbol(':')?;
                                let ty = self.parse_ty()?;
                                program.set_reg_ty(VReg(exit), ty)?;
                            }
                            exits.push(exit);
                            if matches!(self.peek(), Some(Token::Symbol(','))) {
                                self.expect_symbol(',')?;
                            } else {
                                break;
                            }
                        }
                    }
                    self.expect_symbol('{')?;
                    stack.push(Region::Loop {
                        carried: Vec::new(),
                        body: Body::new(),
                        closed: false,
                        exits,
                        collected: Vec::new(),
                    });
                }
                Some(Token::VReg(_)) => {
                    // A definition: an operation — or a phi joining a
                    // region.
                    let dst = self.expect_reg(TokenClass::VReg)?;
                    self.expect_symbol(':')?;
                    let ty = self.parse_ty()?;
                    program.set_reg_ty(VReg(dst), ty)?;
                    self.expect_symbol('=')?;
                    let keyword = match self.bump() {
                        Some(Token::Ident(word)) => word,
                        other => return Err(self.err(&format!("expected an operation, got {other:?}"))),
                    };
                    if keyword == "phi" {
                        let incomings = self.parse_incomings()?;
                        let labels = incomings.iter().map(|(label, _)| *label).collect::<Vec<_>>();
                        // Attach to the topmost region still wanting
                        // its declared phis (inner regions that declared
                        // none are skipped).
                        let wants = |region: &Region| match region {
                            Region::If { joins, results, .. } => results.len() < joins.len(),
                            // An open loop always takes carried phis; a
                            // closed one takes its declared exit phis.
                            Region::Loop { closed, exits, collected, .. } => {
                                if *closed {
                                    collected.len() < exits.len()
                                } else {
                                    true
                                }
                            }
                        };
                        let target = stack.iter_mut().rev().find(|region| wants(region));
                        match target {
                            Some(Region::If { results, .. }) => {
                                if labels.as_slice() != ["then", "else"] {
                                    return Err(self.err("an if join takes exactly two incomings (then, else)"));
                                }
                                results.push((VReg(dst), VReg(incomings[0].1), VReg(incomings[1].1)));
                            }
                            Some(Region::Loop { carried, closed, collected, .. }) => {
                                if !*closed {
                                    if labels.first() != Some(&"entry") {
                                        return Err(self.err("a carried phi leads with its entry incoming"));
                                    }
                                    if labels.iter().skip(1).any(|label| *label != "continue") {
                                        return Err(self.err("carried phi incomings after entry must be continues"));
                                    }
                                    carried.push((VReg(dst), VReg(incomings[0].1)));
                                } else {
                                    if labels.iter().any(|label| *label != "break") {
                                        return Err(self.err("loop exit phi labels must be breaks"));
                                    }
                                    collected.push(VReg(dst));
                                }
                            }
                            None => return Err(self.err("a phi with no region to join")),
                        }
                        continue;
                    }
                    let stmt = self.parse_defined(dst, &keyword)?;
                    route!(stmt);
                }
                Some(Token::Ident(word)) if word == "phi" => {
                    return Err(self.err("a phi definition starts with its register"));
                }
                Some(Token::Ident(word)) if matches!(word.as_str(), "break" | "continue" | "ret") => {
                    self.pos += 1;
                    let mut args = SmallVec::new();
                    while matches!(self.peek(), Some(Token::VReg(_))) {
                        args.push(VReg(self.expect_reg(TokenClass::VReg)?));
                        if matches!(self.peek(), Some(Token::Symbol(','))) {
                            self.expect_symbol(',')?;
                        } else {
                            break;
                        }
                    }
                    let stmt = match word.as_str() {
                        "break" => Stmt::Break(args),
                        "continue" => Stmt::Continue(args),
                        _ => Stmt::Exit(args.into_iter().collect()),
                    };
                    route!(stmt);
                }
                Some(_) => {
                    return Err(self.err("expected a statement"));
                }
            }
        }
    }

    /// The incoming list of a phi: `[%v, label], [%v, label.K], ...`
    fn parse_incomings(&mut self) -> Result<Vec<(&'static str, u32)>, String> {
        let mut incomings = Vec::new();
        loop {
            self.expect_symbol('[')?;
            if self.eat_negate()? {
                return Err(self.err("phi incoming values are registers"));
            }
            let value = self.expect_reg(TokenClass::VReg)?;
            self.expect_symbol(',')?;
            let label = match self.bump() {
                Some(Token::Ident(label)) => match label.as_str() {
                    "then" | "else" | "entry" | "continue" | "break" => label,
                    other => return Err(self.err(&format!("unknown phi label '{other}'"))),
                },
                other => return Err(self.err(&format!("expected a phi label, got {other:?}"))),
            };
            if matches!(self.peek(), Some(Token::Symbol('.'))) {
                self.expect_symbol('.')?;
                match self.bump() {
                    Some(Token::Int(_)) => {}
                    other => return Err(self.err(&format!("expected a label index, got {other:?}"))),
                }
            }
            let owned: &'static str = match label.as_str() {
                "then" => "then",
                "else" => "else",
                "entry" => "entry",
                "continue" => "continue",
                _ => "break",
            };
            self.expect_symbol(']')?;
            incomings.push((owned, value));
            if matches!(self.peek(), Some(Token::Symbol(','))) {
                self.expect_symbol(',')?;
            } else {
                break;
            }
        }
        Ok(incomings)
    }

    fn eat_negate(&mut self) -> Result<bool, String> {
        if matches!(self.peek(), Some(Token::Symbol('-'))) {
            self.pos += 1;
            return Ok(true);
        }
        Ok(false)
    }

    /// The tail of an operation statement after `%dst : ty =`:
    /// `sample`, `setp.<code>`, or an ALU mnemonic.
    fn parse_defined(&mut self, dst: u32, keyword: &str) -> Result<Stmt, String> {
        match keyword {
            "sample" => {
                let sampler = self.expect_reg(TokenClass::Sampler)?;
                self.expect_symbol(',')?;
                let coord = self.parse_src()?;
                let lod = if matches!(self.peek(), Some(Token::Symbol(','))) {
                    self.expect_symbol(',')?;
                    self.expect_keyword("lod")?;
                    self.expect_symbol('(')?;
                    let level = match self.bump() {
                        Some(Token::Float(f)) => f,
                        other => return Err(self.err(&format!("expected a lod level, got {other:?}"))),
                    };
                    self.expect_symbol(')')?;
                    Lod::Explicit(level)
                } else {
                    Lod::Implicit
                };
                Ok(Stmt::Tex(Tex {
                    dst: VReg(dst),
                    sampler,
                    coord,
                    lod,
                }))
            }
            "setp" => {
                self.expect_symbol('.')?;
                let code = self.parse_cmp_code()?;
                let a = self.parse_src()?;
                self.expect_symbol(',')?;
                let b = self.parse_src()?;
                Ok(Stmt::Setp(Setp { dst: VReg(dst), code, a, b }))
            }
            "cmp" => {
                self.expect_symbol('.')?;
                let code = self.parse_cmp_code()?;
                let mut srcs = SmallVec::new();
                loop {
                    srcs.push(self.parse_src()?);
                    if matches!(self.peek(), Some(Token::Symbol(','))) {
                        self.expect_symbol(',')?;
                    } else {
                        break;
                    }
                }
                Ok(Stmt::Op(Op {
                    dst: VReg(dst),
                    kind: Alu::Cmp(code),
                    srcs,
                }))
            }
            word => {
                let kind = alu_from_text(word).ok_or_else(|| self.err(&format!("unknown operation '{word}'")))?;
                let mut srcs = SmallVec::new();
                loop {
                    srcs.push(self.parse_src()?);
                    if matches!(self.peek(), Some(Token::Symbol(','))) {
                        self.expect_symbol(',')?;
                    } else {
                        break;
                    }
                }
                let kind = match kind {
                    AluForm::Fixed(kind) => kind,
                    AluForm::Shuffle => {
                        self.expect_symbol('[')?;
                        let mut lanes = SmallVec::new();
                        loop {
                            match self.bump() {
                                Some(Token::Int(lane)) => lanes.push(lane as u8),
                                other => return Err(self.err(&format!("expected a lane index, got {other:?}"))),
                            }
                            if matches!(self.peek(), Some(Token::Symbol(','))) {
                                self.expect_symbol(',')?;
                            } else {
                                break;
                            }
                        }
                        self.expect_symbol(']')?;
                        Alu::Shuffle { lanes }
                    }
                };
                Ok(Stmt::Op(Op { dst: VReg(dst), kind, srcs }))
            }
        }
    }

    fn parse_cmp_code(&mut self) -> Result<CmpCode, String> {
        match self.bump() {
            Some(Token::Ident(text)) => CmpCode::from_mnemonic(&text).ok_or_else(|| self.err(&format!("unknown comparison '{text}'"))),
            other => Err(self.err(&format!("expected a comparison, got {other:?}"))),
        }
    }

    fn parse_src(&mut self) -> Result<Src, String> {
        let negate = self.eat_negate()?;
        let mut src = match self.bump() {
            Some(Token::VReg(v)) => Src::VReg {
                v: VReg(v),
                swizzle: self.maybe_swizzle()?,
                negate: false,
            },
            Some(Token::Input(v)) => Src::Input {
                input: v,
                swizzle: self.maybe_swizzle()?,
                negate: false,
            },
            Some(Token::Uniform(object)) => {
                self.expect_symbol('.')?;
                let reg = self.expect_reg(TokenClass::CReg)?;
                let rel = if matches!(self.peek(), Some(Token::Symbol('['))) {
                    self.expect_symbol('[')?;
                    let index = self.expect_reg(TokenClass::CReg)?;
                    self.expect_symbol(']')?;
                    Some(VReg(index))
                } else {
                    None
                };
                Src::Uniform {
                    object,
                    reg: reg as u8,
                    swizzle: self.maybe_swizzle()?,
                    negate: false,
                    rel,
                }
            }
            Some(Token::Float(f)) => Src::ConstF32(f),
            Some(Token::Int(i)) => Src::ConstI32(i),
            Some(Token::Ident(word)) if word == "undef" => Src::Undef,
            other => return Err(self.err(&format!("expected a source operand, got {other:?}"))),
        };
        if negate {
            src = negate_src(src);
        }
        Ok(src)
    }

    fn maybe_swizzle(&mut self) -> Result<Option<Swizzle>, String> {
        if !matches!(self.peek(), Some(Token::Symbol('.'))) {
            return Ok(None);
        }
        // A `.` may start a swizzle or a label index (`continue.0` is
        // lexed as its own tokens, so this is safe here).
        self.expect_symbol('.')?;
        let mut lanes = Swizzle::new();
        // The lexer folds `.xyzw` into one identifier; 1-4 lane
        // characters form the swizzle.
        if let Some(Token::Ident(text)) = self.peek().cloned()
            && (1..=4).contains(&text.len())
            && text.chars().all(|c| lane_from_char(c).is_some())
        {
            for c in text.chars() {
                lanes.push(lane_from_char(c).expect("checked a lane character"));
            }
            self.pos += 1;
        }
        if lanes.is_empty() {
            return Err(self.err("expected a swizzle after '.'"));
        }
        Ok(Some(lanes))
    }
}
fn negate_src(src: Src) -> Src {
    match src {
        Src::VReg { v, swizzle, negate } => Src::VReg { v, swizzle, negate: !negate },
        Src::Input { input, swizzle, negate } => Src::Input { input, swizzle, negate: !negate },
        Src::Uniform {
            object,
            reg,
            swizzle,
            negate,
            rel,
        } => Src::Uniform {
            object,
            reg,
            swizzle,
            negate: !negate,
            rel,
        },
        Src::ConstF32(value) => Src::ConstF32(-value),
        Src::ConstI32(value) => Src::ConstI32(-value),
        Src::Undef => Src::Undef,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenClass {
    VReg,
    Input,
    CReg,
    Uniform,
    Sampler,
    Output,
}

impl TokenClass {
    fn name(&self) -> &'static str {
        match self {
            TokenClass::VReg => "register",
            TokenClass::Input => "input register",
            TokenClass::CReg => "c-register",
            TokenClass::Uniform => "uniform object",
            TokenClass::Sampler => "sampler",
            TokenClass::Output => "output slot",
        }
    }

    fn matches(&self, token: &Token) -> bool {
        matches!(
            (self, token),
            (TokenClass::VReg, Token::VReg(_))
                | (TokenClass::Input, Token::Input(_))
                | (TokenClass::CReg, Token::CReg(_))
                | (TokenClass::Uniform, Token::Uniform(_))
                | (TokenClass::Sampler, Token::Sampler(_))
                | (TokenClass::Output, Token::Output(_))
        )
    }
}

fn reg_number(token: &Token) -> Option<u32> {
    match token {
        Token::VReg(n) | Token::Input(n) | Token::CReg(n) | Token::Uniform(n) | Token::Sampler(n) | Token::Output(n) => Some(*n),
        _ => None,
    }
}
fn lex_token(chars: &mut core::iter::Peekable<core::str::Chars<'_>>) -> Token {
    let Some(first) = chars.peek().copied() else { return Token::Newline };
    chars.next();
    match first {
        '%' => Token::VReg(lex_number(chars).unwrap_or(u32::MAX)),
        'v' if chars.peek().is_some_and(|c| c.is_ascii_digit()) => Token::Input(lex_number(chars).unwrap_or(u32::MAX)),
        'c' if chars.peek().is_some_and(|c| c.is_ascii_digit()) => Token::CReg(lex_number(chars).unwrap_or(u32::MAX)),
        'u' if chars.peek().is_some_and(|c| c.is_ascii_digit()) => Token::Uniform(lex_number(chars).unwrap_or(u32::MAX)),
        's' if chars.peek().is_some_and(|c| c.is_ascii_digit()) => Token::Sampler(lex_number(chars).unwrap_or(u32::MAX)),
        'o' if chars.peek().is_some_and(|c| c.is_ascii_digit()) => Token::Output(lex_number(chars).unwrap_or(u32::MAX)),
        '0'..='9' => {
            let mut text = String::new();
            text.push(first);
            while let Some(&c) = chars.peek() {
                if c.is_ascii_alphanumeric() || c == '.' || c == '_' || ((c == '+' || c == '-') && (text.ends_with('e') || text.ends_with('E'))) {
                    text.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
            if text.contains('.') || text.contains('e') || text.contains('E') {
                Token::Float(text.parse::<f32>().unwrap_or(f32::NAN))
            } else {
                Token::Int(text.parse::<i32>().unwrap_or(i32::MAX))
            }
        }
        '-' => Token::Symbol('-'),
        ch if ch.is_ascii_alphabetic() || ch == '_' => {
            let mut text = String::new();
            text.push(ch);
            while let Some(&c) = chars.peek() {
                if c.is_ascii_alphanumeric() || c == '_' {
                    text.push(c);
                    chars.next();
                } else {
                    break;
                }
            }
            Token::Ident(text)
        }
        ch => Token::Symbol(ch),
    }
}

fn lex_number(chars: &mut core::iter::Peekable<core::str::Chars<'_>>) -> Option<u32> {
    let mut text = String::new();
    while let Some(&c) = chars.peek() {
        if c.is_ascii_digit() {
            text.push(c);
            chars.next();
        } else {
            break;
        }
    }
    text.parse().ok()
}
