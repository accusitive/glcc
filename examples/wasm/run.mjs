// Instantiate build/main.wasm and call its exports:
//   node run.mjs [build/main.wasm]
// Imported `env.*` functions are stubbed with zero-returning
// functions (the demo program imports nothing).
import { readFile } from 'node:fs/promises';

const path = process.argv[2] ?? new URL('build/main.wasm', import.meta.url);
const bytes = await readFile(path);
const mod = await WebAssembly.compile(bytes);
const imports = {};
for (const imp of WebAssembly.Module.imports(mod)) {
  (imports[imp.module] ??= {})[imp.name] = () => 0;
}
const inst = await WebAssembly.instantiate(mod, imports);
const instance = inst.instance ?? inst;
const ex = instance.exports;
console.log(`fib(10)      = ${ex.fib(10)}`);
console.log(`avg3(3, 6, 9) = ${ex.avg3(3, 6, 9)}`);
console.log(`main()        = ${ex.main()}`);
