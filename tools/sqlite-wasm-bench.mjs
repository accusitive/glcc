// SQLite wasm benchmark runner: instantiate a glcc-built module
// (env.* imports stubbed over its linear memory) or a clang
// wasm32-wasi reactor module (WASI imports), verify bench_run()
// checksums match across runs, and time it.
//
//   node tools/sqlite-wasm-bench.mjs <glcc.wasm> <clang.wasm>
//
// Prints both checksums, both median times, and the glcc/clang
// ratio. Exits non-zero on checksum mismatch/trap. The 20%
// performance criterion is reported, not enforced here (the
// .bash driver decides the exit code).
import { readFile } from 'node:fs/promises';
import { WASI } from 'node:wasi';

const [glccPath, clangPath] = process.argv.slice(2);
if (!glccPath || !clangPath) {
  console.error('usage: node tools/sqlite-wasm-bench.mjs <glcc.wasm> <clang.wasm>');
  process.exit(2);
}

function makeEnv(state) {
  const env = { env: {} };
  const set = (name, fn) => { env.env[name] = fn; };
  const mem = () => new Uint8Array(state.memory.buffer);
  const bytesOf = (ptr) => {
    const m = mem();
    let end = ptr;
    while (m[end] !== 0) end++;
    return new TextDecoder().decode(m.subarray(ptr, end));
  };
  const putStr = (ptr, s) => {
    const m = mem();
    const enc = new TextEncoder().encode(s);
    m.set(enc, ptr);
    m[ptr + enc.length] = 0;
  };
  // String functions implemented over wasm memory.
  set('strchr', (ptr, ch) => {
    const m = mem();
    for (let p = ptr; ; p++) {
      if (m[p] === ch || m[p] === 0) return m[p] === 0 && ch !== 0 ? 0 : p;
    }
  });
  set('strrchr', (ptr, ch) => {
    const m = mem();
    let found = 0;
    for (let p = ptr; ; p++) {
      if (m[p] === ch) found = p;
      if (m[p] === 0) break;
    }
    return found;
  });
  set('strspn', (ptr, accept) => {
    const m = mem();
    const acc = new Set([...bytesOf(accept)].map((c) => c.charCodeAt(0)));
    let n = 0;
    while (acc.has(m[ptr + n])) n++;
    return n;
  });
  set('strcspn', (ptr, reject) => {
    const m = mem();
    const rej = new Set([...bytesOf(reject)].map((c) => c.charCodeAt(0)));
    let n = 0;
    while (m[ptr + n] !== 0 && !rej.has(m[ptr + n])) n++;
    return n;
  });
  set('strerror', () => { putStr(512, 'Unknown error'); return 512; });
  set('getenv', () => 0);
  set('time', (ptr) => {
    if (ptr) new DataView(state.memory.buffer).setUint32(ptr, 1700000000, true);
    return 1700000000;
  });
  set('gettimeofday', (ptr) => {
    const v = new DataView(state.memory.buffer);
    v.setUint32(ptr, 1700000000, true);
    v.setUint32(ptr + 4, 0, true);
    return 0;
  });
  set('localtime', (ptr) => {
    mem().fill(0, ptr, ptr + 72);
    return ptr;
  });
  set('nanosleep', () => 0);
  set('getcwd', (buf) => { putStr(buf, '/'); return buf; });
  set('sysconf', () => 4096);
  set('fcntl', () => 0);
  // File/OS surface: report failure; :memory: databases need none of it.
  for (const name of ['stat', 'fstat', 'lstat']) {
    set(name, (p, buf) => { mem().fill(0, buf, buf + 256); return -1; });
  }
  for (const name of ['mkdir', 'access', 'unlink', 'rmdir', 'open', 'close', 'fsync', 'ftruncate', 'utimes', 'readlink']) {
    set(name, () => -1);
  }
  for (const name of ['lseek', 'read', 'write', '__wasilibc_tell']) {
    set(name, () => -1n);
  }
  return env;
}

async function instantiateGlcc(mod) {
  const state = { memory: null };
  const env = makeEnv(state);
  for (const imp of WebAssembly.Module.imports(mod)) {
    (env[imp.module] ??= {});
    if (!env[imp.module][imp.name]) {
      env[imp.module][imp.name] = () => { throw new Error('unstubbed import ' + imp.module + '.' + imp.name); };
    }
  }
  const res = await WebAssembly.instantiate(mod, env);
  const instance = res.instance ?? res;
  state.memory = instance.exports.memory;
  return instance;
}

async function instantiateClang(mod) {
  const wasi = new WASI({ version: 'preview1' });
  const res = await WebAssembly.instantiate(mod, wasi.getImportObject());
  const instance = res.instance ?? res;
  // Reactor init must go through node WASI (marks the instance
  // started for wasilibc environ init); calling the exported
  // _initialize directly leaves getenv() broken.
  if (wasi.initialize) wasi.initialize(instance);
  else if (instance.exports._initialize) instance.exports._initialize();
  return instance;
}

async function bench(mod, instantiate, label) {
  const first = await instantiate(mod);
  const checksum = first.exports.bench_run();
  const runs = [];
  const iters = 5;
  for (let i = 0; i < iters; i++) {
    const inst = await instantiate(mod);
    const t0 = performance.now();
    const r = inst.exports.bench_run();
    runs.push(performance.now() - t0);
    if (String(r) !== String(checksum)) {
      throw new Error(`${label}: checksum mismatch run ${i}: ${r} vs ${checksum}`);
    }
  }
  runs.sort((a, b) => a - b);
  return { checksum: String(checksum), median: runs[Math.floor(iters / 2)] };
}

const glccMod = await WebAssembly.compile(await readFile(glccPath));
const clangMod = await WebAssembly.compile(await readFile(clangPath));

const glcc = await bench(glccMod, instantiateGlcc, 'glcc');
console.log(`glcc  checksum=${glcc.checksum} median=${glcc.median.toFixed(1)}ms`);
const clang = await bench(clangMod, instantiateClang, 'clang');
console.log(`clang checksum=${clang.checksum} median=${clang.median.toFixed(1)}ms`);

if (glcc.checksum !== clang.checksum) {
  console.error(`CHECKSUM MISMATCH glcc=${glcc.checksum} clang=${clang.checksum}`);
  process.exit(1);
}
const ratio = glcc.median / clang.median;
console.log(`checksums equal; glcc/clang = ${ratio.toFixed(3)} (${ratio <= 1.2 ? 'WITHIN 20%' : 'OVER 20%'})`);
