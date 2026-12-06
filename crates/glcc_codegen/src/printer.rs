//! Assembly text printer for debugging (the `-emit-asm` style dump of
//! the native backend). Not a GAS frontend — output is human-readable,
//! with post-allocation registers spelled out.

use crate::isa::TargetIsa;
use crate::machine::{MFunction, Operand, Reg};

pub struct Printer {
    out: String,
}

impl Printer {
    pub fn new() -> Self {
        Printer { out: String::new() }
    }

    pub fn finish(self) -> String {
        self.out
    }

    pub fn function(&mut self, f: &MFunction, isa: &'static dyn TargetIsa) {
        self.out.push_str(&format!("{}{}:\n", if f.local { "" } else { ".globl placeholder " }, f.name));
        let reginfo = isa.reginfo();
        for (bi, block) in f.blocks.iter().enumerate() {
            let params = block.params.iter().map(|v| format!("v{}", v.0)).collect::<Vec<_>>().join(", ");
            self.out.push_str(&format!(".L{}_{bi}{}:\n", f.name, if params.is_empty() { String::new() } else { format!("({params})") }));
            for inst in &block.insts {
                let name = if inst.op.is_pseudo() {
                    match inst.op {
                        crate::machine::OpId::MOVE => "mov",
                        crate::machine::OpId::NOP => "nop",
                        crate::machine::OpId::RET => "ret",
                        crate::machine::OpId::JMP => "jmp",
                        crate::machine::OpId::ASM => {
                            let ops: Vec<String> = inst.ops.iter().map(|o| operand_text(o, reginfo)).collect();
                            match &inst.asm {
                                Some(blob) => {
                                    let clobbers = blob.clobbers.iter().map(|p| reginfo.info(*p).name).collect::<Vec<_>>().join(",");
                                    self.out.push_str(&format!(
                                        "    asm {:?} {}  ; clobbers {clobbers}, goto {}\n",
                                        blob.template,
                                        ops.join(", "),
                                        blob.is_goto
                                    ));
                                }
                                None => self.out.push_str("    asm\n"),
                            }
                            continue;
                        }
                        _ => "pseudo",
                    }
                    .to_string()
                } else {
                    isa.opcodes().spec(inst.op).name.to_string()
                };
                let ops: Vec<String> = inst.ops.iter().map(|o| operand_text(o, reginfo)).collect();
                let ops_text = if ops.is_empty() { String::new() } else { format!(" {}", ops.join(", ")) };
                let mut branch_text = inst
                    .branch
                    .as_ref()
                    .map(|br| {
                        let edges = br
                            .targets
                            .iter()
                            .zip(&br.args)
                            .map(|(t, args)| {
                                let args = args.iter().map(|v| format!("v{}", v.0)).collect::<Vec<_>>().join(", ");
                                format!(".L{t}({args})")
                            })
                            .collect::<Vec<_>>();
                        format!("   ; -> {edges:?}")
                    })
                    .unwrap_or_default();
                if let Some(table) = &inst.jump_table {
                    branch_text.push_str(&format!(
                        " table {:?}",
                        table.entries.iter().map(|t| format!(".L{t}")).collect::<Vec<_>>()
                    ));
                }
                self.out.push_str(&format!("    {name}{ops_text}{branch_text}\n"));
            }
        }
        self.out.push('\n');
    }
}

fn operand_text(o: &Operand, reginfo: &crate::isa::RegInfo) -> String {
    match o {
        Operand::Reg(Reg::P(p)) | Operand::FixedReg(Reg::P(p), _) => reginfo.info(*p).name.to_string(),
        Operand::FixedReg(Reg::V(v), preg) => format!("?v{}>{}", v.0, reginfo.info(*preg).name),
        Operand::Reg(Reg::V(v)) => format!("?v{}", v.0),
        Operand::Reg(_) | Operand::FixedReg(_, _) => "?vreg".into(),
        Operand::Imm(i) => format!("${i}"),
        Operand::FrameIndex(i) => format!("%slot{i}"),
        Operand::Mem(m) => {
            let base = m.base.map(reg_text).unwrap_or_else(|| "rip".into());
            let index = m
                .index
                .map(|r| match m.scale {
                    0 => format!("+{}", reg_text(r)),
                    scale => format!("+{}*{}", reg_text(r), 1u32 << scale),
                })
                .unwrap_or_default();
            format!("{}({}{index})", m.disp, base)
        }
        Operand::Sym(s) => format!("{}{:?}", if s.addend < 0 { "-" } else { "" }, s.target),
    }
}

fn reg_text(r: Reg) -> String {
    match r {
        Reg::P(p) => format!("%{}", p.hw),
        Reg::V(v) => format!("%v{}", v.0),
        Reg::FI(i) => format!("%slot{i}"),
        Reg::Spill(i) => format!("%spill{i}"),
    }
}
