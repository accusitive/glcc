// Smoke-test the wasm compiler module outside a browser:
//   node crates/glcc_explorer/wasm-smoke.mjs [module.wasm]
//
// Compiles a tiny program for every target, checks MIR + object bytes,
// then feeds it a syntax error and a warning and checks that both come
// back through the JSON diagnostics used by the editor.
import { readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { createRequire } from 'node:module';

const path = process.argv[2] ?? new URL('glcc-explorer.wasm', import.meta.url);
const bytes = await readFile(path);
const { instance } = await WebAssembly.instantiate(bytes, {});
let ex = instance.exports;
const enc = new TextEncoder();
const dec = new TextDecoder();

function compile(source, opt, target, flags = 0) {
  const src = enc.encode(source);
  const ptr = ex.glcc_alloc(src.length);
  new Uint8Array(ex.memory.buffer, ptr, src.length).set(src);
  try {
    const jsonLen = ex.glcc_compile(ptr, src.length, opt, target, flags);
    const json = JSON.parse(dec.decode(new Uint8Array(ex.memory.buffer, ex.glcc_result_ptr(), jsonLen)));
    const object = new Uint8Array(ex.memory.buffer, ex.glcc_object_ptr(), ex.glcc_object_len()).slice();
    return { json, object };
  } finally {
    ex.glcc_free(ptr, src.length);
  }
}

let failures = 0;
const check = (label, ok, detail) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? `: ${detail}` : ''}`);
  if (!ok) failures++;
};

for (const [target, name] of [[0, 'x86_64'], [1, 'aarch64'], [2, 'riscv64']]) {
  const { json, object } = compile('int add(int a, int b) { return a + b; }', 0, target);
  check(`${name} compile succeeds`, json.success, JSON.stringify(json.errors));
  check(`${name} emits MIR`, json.mir.includes('func @add'));
  check(`${name} emits object bytes`, object.length === json.object_len && object.length > 0, `${object.length} bytes`);
}

// Bit 4 of flags selects the native backend (0 = Cranelift). Every
// target code the wasm API exposes is native-supported now
// (riscv64 included), so there is no unsupported pairing to check.
for (const [target, name] of [[0, 'x86_64'], [1, 'aarch64'], [2, 'riscv64'], [3, 'ppc64']]) {
  const { json, object } = compile('int add(int a, int b) { return a + b; }', 0, target, 1 << 4);
  check(`native ${name} compile succeeds`, json.success, JSON.stringify(json.errors));
  check(`native ${name} emits object bytes`, object.length === json.object_len && object.length > 0, `${object.length} bytes`);
}
// The wasm backend (flags bit 5, target 4): the object is a
// WebAssembly module; compile it with WebAssembly.compile,
// instantiate with env stubs, and call the exports — the same
// thing the page's run bar does.
{
  const { json, object } = compile('int add(int a, int b) { return a + b; }\nint main(void) { return add(19, 23); }', 0, 4, 1 << 5);
  check('wasm backend compile succeeds', json.success, JSON.stringify(json.errors));
  check('wasm backend emits a module', object[0] === 0 && String.fromCharCode(...object.slice(1, 4)) === 'asm' && object[4] === 1, `${object.length} bytes`);
  try {
    const mod = await WebAssembly.compile(object);
    const imports = {};
    for (const imp of WebAssembly.Module.imports(mod)) {
      (imports[imp.module] ??= {})[imp.name] = () => 0;
    }
    // instantiate(module) resolves to the Instance itself (the
    // bytes form resolves to {module, instance}); accept both.
    const inst = await WebAssembly.instantiate(mod, imports);
    const instance = inst.instance ?? inst;
    check('wasm module instantiates and main() runs', instance.exports.main() === 42, `main() = ${instance.exports.main()}`);
    check('wasm module add(20, 22) runs', instance.exports.add(20, 22) === 42, `add = ${instance.exports.add(20, 22)}`);
    const names = WebAssembly.Module.exports(mod).filter((e) => e.kind === 'function').map((e) => e.name);
    check('wasm module exports add+main', names.includes('add') && names.includes('main'), names.join(','));
    const { disassembleWasm } = createRequire(import.meta.url)('./src/disasm.js');
    const wat = disassembleWasm(object);
    check('wasm module disassembles to wat', wat.startsWith('(module') && wat.includes('(func $main') && wat.includes('call $add'), wat.slice(0, 200));
  } catch (e) {
    check('wasm module instantiates and runs', false, String(e));
  }
}

// Cranelift has no ppc64: the page disables that pairing, and the
// compiler still reports it cleanly when asked directly.
const { json: craneliftPpcJson } = compile('int add(int a, int b) { return a + b; }', 0, 3);
check('cranelift ppc64 reports an unsupported target', !craneliftPpcJson.success && craneliftPpcJson.errors.some((e) => e.includes('does not support')), JSON.stringify(craneliftPpcJson.errors));

const { json: optJson } = compile('int add(int a, int b) { return a + b; }', 1, 0);
check('optimized compile succeeds', optJson.success, JSON.stringify(optJson.errors));
check('o1 optimized MIR differs from raw', optJson.mir !== optJson.mir_raw);

const { json: o0Json } = compile('int add(int a, int b) { return a + b; }', 0, 0);
check('o0 optimized MIR equals raw', o0Json.mir === o0Json.mir_raw, JSON.stringify(o0Json.errors));

const { json: commentJson } = compile('// leading\nint add(int a, int b) {\n  /* sum */ return a + b; // tail\n}', 0, 0);
check('comments compile', commentJson.success, JSON.stringify(commentJson.errors));

// System headers come from glcc_pp's embedded set: there is no
// filesystem in wasm to find /usr/include/stdio.h in.
const STDIO_SRC = '#include <stdio.h>\n#include <string.h>\nint f(void) { return printf("x") + (int)strlen("y"); }';
const { json: stdioJson } = compile(STDIO_SRC, 0, 0);
check('stdio.h includes compile in wasm', stdioJson.success, JSON.stringify(stdioJson.errors));

// `-fglcc-async` (flags bit 0): the async function is split into a
// start/resume pair on the way to the optimized MIR, while the raw MIR
// still carries the await. Without the flag the attribute is ignored.
const ASYNC_SRC = `_Future(int) add1(int x);
__attribute__((async)) int twice(int x) {
    int r = __builtin_await(add1(x));
    return r * 2;
}`;
const { json: asyncJson, object: asyncObject } = compile(ASYNC_SRC, 0, 0, 1);
check('async compile succeeds', asyncJson.success, JSON.stringify(asyncJson.errors));
check('async raw MIR keeps the await', asyncJson.mir_raw.includes('await'));
check('async MIR splits into $resume', asyncJson.mir.includes('$resume'));
check('async emits object bytes', asyncObject.length > 0, `${asyncObject.length} bytes`);

const { json: offJson } = compile('__attribute__((async)) int one(void) { return 1; }', 0, 0, 0);
check('async flag off ignores the attribute', offJson.success && !offJson.mir.includes('$resume'), JSON.stringify(offJson.errors));

// `-std=` rides bits 1..3 of flags (0 = default, 1 = c89, ... 5 = c23):
// C89 rejects `_Static_assert`, C23 accepts it.
const STATIC_ASSERT_SRC = '_Static_assert(1, "ok");\nint x;';
const { json: c89Json } = compile(STATIC_ASSERT_SRC, 0, 0, 1 << 1);
check('std=c89 rejects _Static_assert', !c89Json.success, JSON.stringify(c89Json.errors));
const { json: c23Json } = compile(STATIC_ASSERT_SRC, 0, 0, 5 << 1);
check('std=c23 accepts _Static_assert', c23Json.success, JSON.stringify(c23Json.errors));

// The standard also reaches `__STDC_VERSION__` through the bundled
// predefines (clang is not available inside wasm).
const versionSrc = '#if __STDC_VERSION__ >= 202311L\nint f(void) { return 1; }\n#else\nint f(void) { return 2; }\n#endif';
const { json: c23PpJson } = compile(versionSrc, 0, 0, 5 << 1);
check('std=c23 defines __STDC_VERSION__ 202311L', c23PpJson.success && c23PpJson.mir.includes('i32(1)'), JSON.stringify(c23PpJson.errors));
const { json: defaultPpJson } = compile(versionSrc, 0, 0, 0);
check('default keeps the C17 __STDC_VERSION__', defaultPpJson.success && defaultPpJson.mir.includes('i32(2)'), JSON.stringify(defaultPpJson.errors));

// Frontend errors are recoverable: they come back as JSON diagnostics
// (not a trap), and the same instance keeps compiling.
const { json: badJson } = compile('int x = ;', 0, 0);
check('syntax error fails without trapping', !badJson.success, JSON.stringify(badJson.errors));
const badDiagnostics = (badJson.diagnostics && badJson.diagnostics.diagnostics) || [];
check('syntax error carries JSON diagnostics', badDiagnostics.length > 0, JSON.stringify(badJson.diagnostics));
const firstError = badDiagnostics.find((d) => d.severity === 'error');
check('error diagnostic has a 1-based position', !!firstError && firstError.primary.line === 1 && firstError.primary.column > 0, JSON.stringify(firstError));

const { json: warningJson } = compile('int x = sizeof(void);', 0, 0);
const warnings = ((warningJson.diagnostics && warningJson.diagnostics.diagnostics) || []).filter((d) => d.severity === 'warning');
check('warnings share the diagnostics payload', warnings.length > 0, JSON.stringify(warningJson.diagnostics));

const { json: recoveredJson } = compile('int ok(void) { return 1; }', 0, 0);
check('instance keeps compiling after a recovered error', recoveredJson.success, JSON.stringify(recoveredJson.errors));

// Disassembly runs in Capstone's separate wasm module. Skip this locally when
// tools/fetch-capstone.sh has not staged it; CI stages it before this script.
const capstonePath = new URL('vendor/capstone.js', import.meta.url);
if (existsSync(capstonePath)) {
  const require = createRequire(import.meta.url);
  const MCapstone = require('./vendor/capstone.js');
  const { disassembleObject } = require('./src/disasm.js');
  const capstone = await MCapstone();
  const DISASM_SRC = 'extern int ext(int);\nint twice(int x) { return ext(x) * 2; }';
  // FLAGS is the backend bit (ppc64 is native-only); RETURN is each
  // Capstone spelling of a function return (`blr` on ppc64).
  for (const [target, name, format, flags, ret] of [
    [0, 'x86_64', 'elf64-x86-64', 0, 'ret'],
    [1, 'aarch64', 'elf64-littleaarch64', 0, 'ret'],
    [2, 'riscv64', 'elf64-littleriscv', 0, 'ret'],
    [3, 'ppc64', 'elf64-powerpc', 1 << 4, 'blr'],
  ]) {
    const { json, object } = compile(DISASM_SRC, 0, target, flags);
    check(`${name} disasm compile succeeds`, json.success, JSON.stringify(json.errors));
    let text = '';
    try {
      text = disassembleObject(object, capstone);
    } catch (e) {
      text = 'ERROR: ' + e;
    }
    const disassembled = text.includes('file format ' + format) && text.includes(ret);
    check(`${name} disassembles in wasm`, disassembled, disassembled ? undefined : text.slice(0, 400));
    const resolved = text.includes('ext');
    check(`${name} resolves the external call`, resolved, resolved ? undefined : text.slice(0, 400));
  }
} else {
  console.log('skip disassembly checks: run ./tools/fetch-capstone.sh first');
}

process.exit(failures ? 1 : 0);
