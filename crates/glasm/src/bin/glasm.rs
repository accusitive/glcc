//! glasm CLI, modeled on nasm's: `glasm [-f elf64] [-o out.o] in.asm`.

use std::process::ExitCode;

fn usage() -> ! {
    eprintln!("usage: glasm [-f elf64] [-a arch] [--gas] [--defsym name=value] [-o outfile] infile");
    std::process::exit(2);
}

fn parse_defsym(arg: &str) -> (String, i64) {
    let Some((name, value)) = arg.split_once('=') else {
        return (arg.to_string(), 1);
    };
    let v = value.trim();
    let (sign, digits) = match v.strip_prefix('-') {
        Some(rest) => (-1i64, rest),
        None => (1, v.strip_prefix('+').unwrap_or(v)),
    };
    let n = if let Some(hex) = digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).unwrap_or(0)
    } else {
        digits.parse::<i64>().unwrap_or(0)
    };
    (name.to_string(), sign * n)
}

fn main() -> ExitCode {
    let mut format = String::from("elf64");
    let mut arch = glasm::Arch::X86_64;
    let mut gas_frontend = false;
    let mut defsyms: Vec<(String, i64)> = Vec::new();
    let mut output: Option<String> = None;
    let mut input: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-f" => {
                format = args.next().unwrap_or_else(|| usage());
            }
            "-a" | "--arch" => {
                let name = args.next().unwrap_or_else(|| usage());
                match glasm::Arch::from_name(&name) {
                    Some(a) => arch = a,
                    None => {
                        eprintln!("glasm: unknown architecture `{name}'");
                        usage();
                    }
                }
            }
            "-g" | "--gas" => gas_frontend = true,
            "--defsym" => {
                let v = args.next().unwrap_or_else(|| usage());
                defsyms.push(parse_defsym(&v));
            }
            a if a.starts_with("--defsym=") => {
                defsyms.push(parse_defsym(&a["--defsym=".len()..]));
            }
            "-o" => {
                output = Some(args.next().unwrap_or_else(|| usage()));
            }
            "-h" | "--help" => {
                println!("usage: glasm [-f elf64] [-a arch] [--gas] [-o outfile] infile");
                println!("arch: x86_64 (default) | riscv32 | riscv64 | aarch64 | ppc64 | ppc64ps3");
                println!("--gas: parse GAS/AT&T syntax (also selects it for x86_64)");
                println!("--defsym name=value: predefined symbol for GAS conditionals");
                return ExitCode::SUCCESS;
            }
            a if a.starts_with('-') => {
                eprintln!("glasm: unknown option `{a}'");
                usage();
            }
            a => input = Some(a.to_string()),
        }
    }
    if format != "elf64" {
        eprintln!("glasm: unsupported output format `{format}'");
        return ExitCode::FAILURE;
    }
    let Some(input) = input else { usage() };
    let output = output.unwrap_or_else(|| {
        let p = std::path::Path::new(&input);
        p.with_extension("o").to_string_lossy().into_owned()
    });

    let src = match std::fs::read_to_string(&input) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("glasm: cannot read `{input}': {e}");
            return ExitCode::FAILURE;
        }
    };
    // Intel syntax is x86-only; the GAS frontend covers every arch.
    let result = if gas_frontend {
        glasm::gas::assemble_to_elf_with_defs(&src, arch, &defsyms)
    } else if arch == glasm::Arch::X86_64 {
        glasm::assemble_to_elf64(&src)
    } else {
        glasm::gas::assemble_to_elf_with_defs(&src, arch, &defsyms)
    };
    match result {
        Ok(bytes) => {
            if let Err(e) = std::fs::write(&output, bytes) {
                eprintln!("glasm: cannot write `{output}': {e}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Err(errors) => {
            for e in &errors {
                eprintln!("{input}:{e}");
            }
            ExitCode::FAILURE
        }
    }
}
