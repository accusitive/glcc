#!/usr/bin/env python3
# Checks of the nesting limits of bto-c and the recursion guards in bto_parse.c. Every form in
# FORMS is compiled at the limit, one past it, and far past it. Forms at the limit must compile.
# Past it, compiling must fail with the error for that limit alone. --stack=KIB sets the stack
# size of every run. With --lsp=PATH, the language server opens every form and has to exit cleanly.
import json
import pathlib
import re
import subprocess
import sys

FUNCTION = 'fn f(x: f32) -> f32 {\n\treturn %s;\n}\n'


STACK = 'stack overflow'
DEEP = 'this type is nested more than 64 levels deep'
NESTED = 'this is nested more than 1024 levels deep'
BODY = 'fn f(x: f32, c: b32) -> f32 {\n\t%s\n\treturn x;\n}\n'


def chain(n):
	return ' + '.join(['x'] * n)


def program(*parts):
	return '\n'.join(parts) + '\n'


def aliases(n):
	return program('type A0 = u32;', *['type A%d = [array; 1]A%d;' % (i + 1, i) for i in range(n)],
		'fn f() -> u32 { let x: A%d; return 0; }' % n)


# Write a chain of definitions, each made from the next one, and a use of the first.
def chained(line, last, use):
	return lambda n: program(*[line % (i, i + 1) for i in range(n)], last % n, use)


def instances(n, step):
	return program(*['fn g%d[T: Any](x: T) -> T { %s return x; }' % (i, step(i + 1)) for i in range(n)],
		'fn g%d[T: Any](x: T) -> T { return x; }' % n, 'fn main() -> u32 { return g0(1 as u32); }')


FORMS = {
	'sum': (1019, 30000, STACK, lambda n: FUNCTION % chain(n)),
	'right': (507, 30000, STACK, lambda n: FUNCTION % ('x + (%s) + %s' % (chain(n), chain(n)))),
	'cast': (1018, 30000, STACK, lambda n: FUNCTION % ('x' + ' as f32' * n)),
	'swizzle': (1017, 30000, STACK, lambda n:
		'fn f(v: f32x4) -> f32 {\n\treturn v%s.x;\n}\n' % ('.wzyx' * n)),
	'else': (1019, 30000, STACK, lambda n:
		'fn f(b: b32) {\n\t%s\n}\n' % ' else '.join(['if b {}'] * n)),
	'array': (63, 1000, DEEP, lambda n:
		'fn f() -> u32 {\n\tlet x: %su32;\n\treturn 0;\n}\n' % ('[array; 1]' * n)),
	'alias': (63, 30000, DEEP, aliases),
	'instance': (62, 30000, 'an instance nests this type more than 64 levels deep', lambda n:
		instances(n, lambda i: 'let y = g%d([array; 1]T { x });' % i)),
	'fan': (11, 64, 'generic functions are instantiated too many times here', lambda n:
		instances(n, lambda i: 'let a = g%d([array; 1]T { x }); let b = g%d([array; 2]T { x, x });' % (i, i))),
	'block': (509, 30000, STACK, lambda n: BODY % ('{ ' * n + 'x += 1.0;' + ' }' * n)),
	'if': (509, 30000, STACK, lambda n: BODY % ('if c { ' * n + 'x += 1.0;' + ' }' * n)),
	'const-if': (509, 30000, STACK, lambda n: BODY % ('const if true { ' * n + 'x += 1.0;' + ' }' * n)),
	'index': (203, 30000, STACK, lambda n:
		'fn f(a: [array; 4]u32) -> u32 {\n\treturn %s;\n}\n' % ('a[' * n + '0' + ' & 3]' * n)),
	'ternary': (1018, 30000, STACK, lambda n:
		'fn f(c: b32, x: f32) -> f32 {\n\treturn %s;\n}\n' % ('c ? x : ' * n + 'x')),
	'call': (254, 30000, STACK, lambda n:
		'fn g(x: f32) -> f32 { return x; }\n' + FUNCTION % ('g(' * n + 'x' + ')' * n)),
	'chained-const': (340, 30000, NESTED, chained('const C%d: u32 = C%d + 1;', 'const C%d: u32 = 1;',
		'fn f() -> u32 { return C0; }')),
	'chained-alias': (511, 30000, NESTED, chained('type T%d = T%d;', 'type T%d = u32;',
		'fn f() -> T0 { return 0; }')),
	'chained-struct': (61, 30000, (DEEP, NESTED), chained('struct S%d { a: S%d }',
		'struct S%d { a: u32 }', 'fn f(s: S0) -> u32 { return 0; }')),
}


def let_chain(n):
	lets = ''.join('\tlet x%d = x%d;\n' % (k, k - 1) for k in range(1, n + 1))
	return ('struct D {\n\t[[storage(0)]] out: [array; _]u32,\n\t[[storage(1)]] other: [array; _]u32,\n}\n'
		'fn pair(a: &storage [array; _]u32, b: &storage [array; _]u32) { a[0] = b[0]; }\n'
		'[[stage(.Compute), workgroup_size(1)]]\nfn main(cs: D) {\n\tlet x0 = &cs.out;\n%s'
		'\tpair(x%d, &cs.other);\n}\n' % (lets, n))


# Forms with no limit compile at any length on a 2 MiB stack.
CHAINS = {
	'let-chain': (60000, let_chain),
}

# Deeply nested syntax forms whose nesting cannot be validly typed at SKD_DEPTH, but must still
# hit the parser's stack overflow guard instead of overflowing the C stack.
SYNTAX = {
	'pattern-bracket': (30000, lambda n: 'fn f() {\n\tlet %sa%s = x;\n}\n' % ('[' * n, ']' * n)),
	'pattern-brace':   (30000, lambda n: 'fn f() {\n\tlet %sa%s = x;\n}\n' % ('{' * n, '}' * n)),
	'pack-lhs':        (30000, lambda n: 'fn f() {\n\tlet a = %sx : 1%s;\n}\n' % ('< ' * n, '>' * n)),
	'pack-rhs':        (30000, lambda n: 'fn f() {\n\tlet a = %s1%s;\n}\n' % ('< x : ' * n, '>' * n)),
}


def strip_c(text):
	out = []
	i, n = 0, len(text)
	while i < n:
		c = text[i]
		if c == '/' and i + 1 < n and text[i + 1] == '/':
			while i < n and text[i] != '\n':
				i += 1
		elif c == '/' and i + 1 < n and text[i + 1] == '*':
			i += 2
			while i + 1 < n and not (text[i] == '*' and text[i + 1] == '/'):
				if text[i] == '\n':
					out.append('\n')
				i += 1
			i += 2
		elif c in ('"', "'"):
			out.append(c)
			i += 1
			while i < n and text[i] != c:
				if text[i] == '\\' and i + 1 < n:
					i += 2
				else:
					if text[i] == '\n':
						out.append('\n')
					i += 1
			if i < n:
				out.append(c)
				i += 1
		else:
			out.append(c)
			i += 1
	return ''.join(out)


# Verify that every recursive cycle in bto_parse.c passes through bto_parse_descend (via
# BTO_PARSE_GUARDED) or bto_parse_link, and that every AST-wrapping loop calls one of them.
def check_parser_guards(path):
	clean = strip_c(path.read_text(encoding='utf-8'))
	macros = {}
	for m in re.finditer(
		r'^[ \t]*#[ \t]*define[ \t]+(\w+)(?:\([^)]*\))?[ \t]+((?:[^\n]*\\\n)*[^\n]*)',
		clean, re.M):
		name = m.group(1)
		macros[name] = set(re.findall(r'\b[a-zA-Z_]\w*\b', m.group(2))) - {name}
	no_pp = re.sub(r'^[ \t]*#(?:[^\n]*\\\n)*[^\n]*', '', clean, flags=re.M)

	bodies = {}
	guarded_entry = set()
	for m in re.finditer(r'\bBTO_PARSE_GUARDED\(\s*(\w+)\s*,', no_pp):
		fn = 'bto_parse_' + m.group(1)
		pos, depth = m.end(), 1
		while pos < len(no_pp) and depth > 0:
			depth += (no_pp[pos] == '(') - (no_pp[pos] == ')')
			pos += 1
		bodies[fn] = no_pp[m.end():pos - 1]
		guarded_entry.add(fn)

	fn_re = re.compile(
		r'^(?:static[ \t]+)?(?:SKD_\w+[ \t]+)*(?:const[ \t]+)?\w+[\w \t\*]*\b(\w+)\s*\(([^;{}()]*)\)\s*\{',
		re.M)
	for m in fn_re.finditer(no_pp):
		if 'BTOParser' not in m.group(2):
			continue
		fn = m.group(1)
		pos, depth = m.end(), 1
		while pos < len(no_pp) and depth > 0:
			depth += (no_pp[pos] == '{') - (no_pp[pos] == '}')
			pos += 1
		bodies[fn] = no_pp[m.end():pos - 1]

	defined = set(bodies)
	guards = {'bto_parse_descend', 'bto_parse_link'}
	wrappers = {'bto_parse_node', 'bto_parse_wrap', 'bto_parse_headed'}

	def resolve(name, seen=None):
		if name in defined:
			return {name}
		if name in macros:
			seen = seen or set()
			if name in seen:
				return set()
			seen.add(name)
			targets = set()
			for t in macros[name]:
				targets |= resolve(t, seen)
			return targets
		return set()

	unguarded = {fn: set() for fn in defined}
	bad_loops = []
	token_re = re.compile(r'[{}();]|\b[a-zA-Z_]\w*\b')
	for fn, body in bodies.items():
		if fn in guarded_entry:
			continue
		block_guarded = [False]
		loop_stack = []
		pending_loop = False
		paren = 0
		for m in token_re.finditer(body):
			tok = m.group(0)
			if tok == '(':
				paren += 1
			elif tok == ')':
				paren = max(0, paren - 1)
			elif tok in ('for', 'while', 'do') and paren == 0:
				pending_loop = True
			elif tok == ';' and paren == 0:
				pending_loop = False
			elif tok == '{':
				block_guarded.append(False)
				if pending_loop:
					loop_stack.append([len(block_guarded), False])
					pending_loop = False
			elif tok == '}':
				if loop_stack and loop_stack[-1][0] == len(block_guarded):
					loop_stack.pop()
				if len(block_guarded) > 1:
					block_guarded.pop()
			elif tok in guards:
				block_guarded[-1] = True
				for lp in loop_stack:
					if lp[0] == len(block_guarded):
						lp[1] = True
			else:
				if tok in wrappers and loop_stack and not any(lp[1] for lp in loop_stack):
					bad_loops.append((fn, tok))
				if not any(block_guarded):
					for target in resolve(tok):
						if target not in guards:
							unguarded[fn].add(target)

	index, indices, lowlink, stack, on_stack, cycles = 0, {}, {}, [], set(), []

	def strongconnect(v):
		nonlocal index
		indices[v] = lowlink[v] = index
		index += 1
		stack.append(v)
		on_stack.add(v)
		for w in sorted(unguarded.get(v, ())):
			if w not in indices:
				strongconnect(w)
				lowlink[v] = min(lowlink[v], lowlink[w])
			elif w in on_stack:
				lowlink[v] = min(lowlink[v], indices[w])
		if lowlink[v] == indices[v]:
			scc = []
			while True:
				w = stack.pop()
				on_stack.remove(w)
				scc.append(w)
				if w == v:
					break
			if len(scc) > 1 or v in unguarded.get(v, ()):
				cycles.append(scc)

	for v in sorted(unguarded):
		if v not in indices:
			strongconnect(v)

	failed = False
	for scc in cycles:
		print('parser has unguarded recursion cycle:', ' -> '.join(reversed(scc)), file=sys.stderr)
		failed = True
	for fn, tok in bad_loops:
		print(f'parser loop in {fn} calls {tok} without bto_parse_link/bto_parse_descend',
			file=sys.stderr)
		failed = True
	return not failed


def limit(kib):
	def set():
		import resource
		resource.setrlimit(resource.RLIMIT_STACK, (kib << 10, resource.RLIM_INFINITY))
	return set if kib else None


def opened(path):
	uri = 'file://' + path
	frames = b''
	for message in (
		{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'capabilities': {}}},
		{'jsonrpc': '2.0', 'method': 'initialized', 'params': {}},
		{'jsonrpc': '2.0', 'method': 'textDocument/didOpen', 'params': {'textDocument':
			{'uri': uri, 'languageId': 'bento', 'version': 1, 'text': open(path).read()}}},
		{'jsonrpc': '2.0', 'id': 2, 'method': 'shutdown'},
		{'jsonrpc': '2.0', 'method': 'exit'}):
		body = json.dumps(message).encode()
		frames += b'Content-Length: %d\r\n\r\n' % len(body) + body
	return frames


def main(argv):
	options = dict(arg[2:].split('=', 1) for arg in argv[3:])
	compiler, scratch = argv[1], argv[2]
	stack = limit(int(options.get('stack', 0)))
	server = options.get('lsp')
	failed = not check_parser_guards(
		pathlib.Path(__file__).resolve().parent.parent / 'src' / 'lib' / 'bento' / 'bto_parse.c')
	for name, (cap, far, message, make) in FORMS.items():
		messages = message if isinstance(message, tuple) else (message,)
		for n, status in ((cap, 0), (cap + 1, 1), (far, 1)):
			with open(scratch, 'w') as f:
				f.write(make(n))
			run = subprocess.run([compiler, '-o', '/dev/null', scratch],
				capture_output=True, text=True, preexec_fn=stack)
			lines = [line for line in run.stderr.split('\n') if line]
			good = run.returncode == status and (status == 0) == (not lines) \
				and all(line.endswith(tuple('error: ' + m for m in messages)) for line in lines)
			if not good:
				print(f'{name} of {n}: status {run.returncode}', lines[:1],
					file=sys.stderr)
				failed = True
			served = server and subprocess.run([server], input=opened(scratch),
				capture_output=True, preexec_fn=stack)
			if served and served.returncode != 0:
				print(f'{name} of {n}: bto-lsp status {served.returncode}', file=sys.stderr)
				failed = True
	for name, (n, make) in SYNTAX.items():
		with open(scratch, 'w') as f:
			f.write(make(n))
		run = subprocess.run([compiler, '-o', '/dev/null', scratch],
			capture_output=True, text=True, preexec_fn=stack)
		lines = [line for line in run.stderr.split('\n') if line]
		if run.returncode != 1 or not any(line.endswith('error: ' + STACK) for line in lines):
			print(f'{name} of {n}: status {run.returncode}', lines[:1], file=sys.stderr)
			failed = True
		served = server and subprocess.run([server], input=opened(scratch),
			capture_output=True, preexec_fn=stack)
		if served and served.returncode != 0:
			print(f'{name} of {n}: bto-lsp status {served.returncode}', file=sys.stderr)
			failed = True
	for name, (n, make) in CHAINS.items():
		with open(scratch, 'w') as f:
			f.write(make(n))
		run = subprocess.run([compiler, '-o', '/dev/null', scratch], capture_output=True, text=True,
			preexec_fn=limit(2048))
		if run.returncode != 0 or run.stderr:
			print(f'{name} of {n}: status {run.returncode}', run.stderr.split('\n')[:1],
				file=sys.stderr)
			failed = True
	return 1 if failed else 0


if __name__ == '__main__':
	sys.exit(main(sys.argv))
