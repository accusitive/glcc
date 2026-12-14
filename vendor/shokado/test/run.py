#!/usr/bin/env python3
# Test suite for Shokado and Bento, one function per test. Tests of the 'test' group are checked
# with the tools of a build and need no GPU. Those of 'gpu', 'gpu-vk', 'gpu-gl', and 'gpu-dx' are
# run on the GPU APIs through bento-test. The 'fuzz' group is libFuzzer over every mode of the
# fuzzer. Names or patterns after the group restrict a run to the tests matching them.

import argparse
import fnmatch
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import namedtuple
from functools import cache, partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXE = '.exe' if os.name == 'nt' else ''
NULL = os.devnull

OUT = BIN = STD = WORK = None
RELEASE = False
FUZZ_SECONDS = 60
TESTS = {'test': [], 'gpu': [], 'gpu-vk': [], 'gpu-gl': [], 'gpu-dx': [], 'fuzz': []}
# Commands run by the running test, each seconds and arguments.
COMMANDS = []
BENTO_TEST_RESULT = re.compile(r'^(ok|FAIL) +(.*) ([0-9]+)ms$')
# Progress and colors are left out when the output isn't a terminal.
TERMINAL = sys.stdout.isatty()
COLOR = TERMINAL and 'NO_COLOR' not in os.environ


class Failed(Exception):
	pass


def fail(message):
	raise Failed(message)


def register(group, fn, name=None):
	TESTS[group].append((name or fn.__name__, fn))
	return fn


test = partial(register, 'test')


def gpu(api):
	return register('gpu', api) if callable(api) else partial(register, 'gpu-' + api)


# Running tools

class Result(namedtuple('Result', 'code out err seconds')):
	@property
	def text(self):
		return self.out.decode('utf-8', 'replace')


def run(args, stdin=None, fails=False):
	args = [str(arg) for arg in args]
	start = time.perf_counter()
	done = subprocess.run(args, input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
	result = Result(done.returncode, done.stdout, done.stderr.decode('utf-8', 'replace'),
		time.perf_counter() - start)
	COMMANDS.append((result.seconds, args))
	if fails is not None and (done.returncode != 0) != fails:
		what = 'succeeded' if fails else 'failed with status %d' % done.returncode
		output = (result.text + result.err).strip()
		fail('%s %s%s' % (' '.join(args), what, '\n' + output if output else ''))
	return result


def tool(name):
	return BIN / (name + EXE)


def bto_c(*args, stdin=None, fails=False):
	return run([tool('bto-c'), '-i', OUT, *args], stdin, fails)


def skd(name, *args, stdin=None, fails=False):
	return run([tool('skd-' + name), *args], stdin, fails)


skd_llc, skd_opt, skd_dis, skd_link = (partial(skd, name) for name in ('llc', 'opt', 'dis', 'link'))


def bento_test(*args, fails=False):
	return run([HERE / ('bento-test' + EXE), *args], fails=fails)


# The result bento-test printed for each test, whether it passed, its milliseconds, and the lines
# printed for it after.
def bento_results(text):
	results = {}
	lines = []
	for printed in text.splitlines():
		match = BENTO_TEST_RESULT.match(printed)
		if match:
			lines = []
			results[match[2]] = (match[1] == 'ok', int(match[3]), lines)
		elif printed.startswith('  '):
			lines.append(printed.strip())
	return results


# A part for each of 'names', all run by one bento-test in 'mode'. Each part is given the time
# bento-test printed for it.
def bento_tests(mode, names):
	ran = cache(lambda: bento_test(mode, *names, fails=None))

	def check(name):
		result = ran()
		passed, took, lines = bento_results(result.text).get(name, (False, 0, None))
		if lines is None:
			error = result.err.strip()
			fail('bento-test exited with status %d before it%s' % (result.code, error and '\n' + error))
		elif not passed:
			fail('\n'.join(lines))
		return took, [('bento-test', True, took)]

	for name in map(str, names):
		yield name, partial(check, name)


def parts(check, listed, prefix=''):
	return ((prefix + case + ':' + entry, partial(check, case, entry)) for case, entry in listed)


def found(name):
	return shutil.which(name) is not None


def spirv(out, env, *args, valid=None, checks=()):
	skd_llc('--target=spirv', '--env=' + env, *args, '-o', out)
	if found('spirv-val'):
		run(['spirv-val', '--target-env', valid or env, *checks, out])
	return out


def spirv_dis(path):
	return run(['spirv-dis', path]).text


def glslang(paths):
	if found('glslangValidator') and paths:
		run(['glslangValidator', *paths])


@cache
def dxc_tool(name):
	local = ROOT / '.dxc' / 'bin' / (name + EXE)
	return os.environ.get(name.upper()) or (local if local.exists() else shutil.which(name))


def dxil(out, *args):
	skd_llc('--target=dxil', *args, '-o', out)
	if dxc_tool('dxv'):
		run([dxc_tool('dxv'), out])
	return out


def dxc_dump(path):
	return run([dxc_tool('dxc'), '-dumpbin', path]).out if dxc_tool('dxc') else None


def llvm():
	return found('llvm-dis') and found('llvm-as')


def llvm_check(module):
	run(['llvm-dis', '-o', module.with_suffix('.ll'), module.with_suffix('.bc')])
	run(['llvm-as', '-o', NULL, module.with_suffix('.ll')])


def metallib(*args):
	return run([sys.executable, ROOT / 'tools' / 'metallib.py', *args]).text


def air_module(out, entry, *args):
	skd_llc('--target=air', '--entry=' + entry, *args, '-o', out)
	metallib('extract', out, out.with_suffix(''))
	return run(['llvm-dis', '-o', '-', out.with_suffix('') / (entry + '.bc')]).text


# Files and expectations

def source(case):
	return WORK / 'sweep.bento' if case == 'sweep' else 'cases/%s.bento' % case


def work(name):
	return WORK / name


def write(name, data):
	path = work(name)
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_bytes(data if isinstance(data, bytes) else data.encode())
	return path


# Measure a size and four times that size, and fail when the time grows by more than twice the size
# does, as it would for work that grows with the square of the size.
def scales(name, size, measure):
	small = measure(size)
	large = measure(4 * size)
	if large > 8 * small:
		fail('%s took %d ms at %d and %d ms at %d' % (name, small * 1000, size, large * 1000, 4 * size))


def compiles(program, size, *flags, fails=False):
	def measure(n):
		path = write('%s.%d.bento' % (program.__name__, n), program(n))
		return bto_c(*flags, '-o', NULL, path, fails=fails).seconds
	scales(' '.join(map(str, [program.__name__, *flags])), size, measure)


# The symbols the language server gives for a document with 'text'.
def lsp_symbols(text):
	uri = 'file://' + str(work('symbols.bento'))
	opened = {'uri': uri, 'languageId': 'bento', 'version': 1, 'text': text}
	messages = [{'id': 1, 'method': 'initialize', 'params': {'capabilities': {}}},
		{'method': 'initialized', 'params': {}},
		{'method': 'textDocument/didOpen', 'params': {'textDocument': opened}},
		{'id': 2, 'method': 'textDocument/documentSymbol', 'params': {'textDocument': {'uri': uri}}},
		{'id': 3, 'method': 'shutdown'}, {'method': 'exit'}]
	bodies = [json.dumps({'jsonrpc': '2.0', **message}).encode() for message in messages]
	data = b''.join(b'Content-Length: %d\r\n\r\n' % len(body) + body for body in bodies)
	out = run([tool('bto-lsp')], stdin=data).out
	while out:
		header, _, out = out.partition(b'\r\n\r\n')
		length = int(header.split(b':')[1])
		reply = json.loads(out[:length])
		out = out[length:]
		if reply.get('id') == 2:
			return reply['result']
	fail('the language server gave no symbols')


def entries(text):
	return [tuple(item.split(':')) for item in text.split()]


def values(text):
	return text.split()


class expect:
	def __init__(self, text):
		if isinstance(text, Result):
			text = text.text + text.err
		elif isinstance(text, bytes):
			text = text.decode('utf-8', 'replace')
		self.lines = text.splitlines()

	def matching(self, pattern):
		return [line for line in self.lines if re.search(pattern, line)]

	def has(self, pattern):
		if not self.matching(pattern):
			fail("no line matches '%s'" % pattern)

	def lacks(self, pattern):
		lines = self.matching(pattern)
		if lines:
			fail("'%s' matches '%s'" % (pattern, lines[0].strip()))

	def count(self, pattern, n):
		have = len(self.matching(pattern))
		if have != n:
			fail("'%s' matches %d lines, not %d" % (pattern, have, n))

	@staticmethod
	def fails(fn, *args, error, **kwargs):
		expect(fn(*args, fails=True, **kwargs)).has(error)

	@staticmethod
	def says(fn, *args, error, **kwargs):
		expect(fn(*args, fails=None, **kwargs)).has(error)

	@staticmethod
	def same(a, b, what):
		if a != b:
			fail('%s differ' % what)

	@staticmethod
	def equal(have, want, what):
		if have != want:
			fail("%s is '%s', not '%s'" % (what, have, want))


def function(ir, name):
	lines = ir.splitlines()
	start = next(i for i, line in enumerate(lines) if line.startswith('fn @%s(' % name))
	end = next((i for i in range(start, len(lines)) if not lines[i]), len(lines))
	return '\n'.join(lines[start:end + 1])


# Building

RAW_AND_OPT = ((), ('--opt',))


def compile(case, *flags, name='test'):
	path = work(name + '.sbc')
	bto_c(*flags, '-o', path, source(case))
	return path


def opt_ir(case):
	return bto_c('--opt', '--ir', '-o', work(case + '.sbc'), source(case)).text


def glsl(case, entry, *flags):
	return bto_c('-o', work('test.sbc'), *flags, '--gen=GLSL', '--entry=' + entry,
		source(case)).out


def piped(case):
	return skd_opt('-', '-o', '-', stdin=bto_c('-o', '-', source(case)).out).out


def link(name, *modules):
	path = work(name + '.sbc')
	skd_link('-o', path, *modules, STD)
	return path


@cache
def sweep():
	run([sys.executable, ROOT / 'tools' / 'sweep.py', ROOT / 'std' / 'std.bento',
		work('sweep.bento')])


@cache
def modules():
	path = work('modules')
	path.mkdir(parents=True, exist_ok=True)
	for case in ('lib', 'shading', 'consts', 'chain'):
		bto_c('-i', path, '-o', path / (case + '.sbc'), source(case))
	return path


# Lists

SPIRV_ENVIRONMENTS = 'vulkan1.0 vulkan1.1 vulkan1.2 vulkan1.3 vulkan1.4 opengl4.5'.split()
VULKAN_ENVIRONMENTS = [env for env in SPIRV_ENVIRONMENTS if env.startswith('vulkan')]
ES_OPTIONS = ['--gl-shader-integer-functions2', '--gl-integer-dot-product']
GL_OPTIONS = ES_OPTIONS + ['--gl-shader-trinary-minmax']
VK_OPTIONS = ['--vk-shader-integer-functions2', '--vk-shader-trinary-minmax',
	'--vk-shader-integer-dot-product', '--vk-shader-mixed-float-dot-product', '--vk-maintenance9']
ATOMIC_OPTIONS = ['--vk-shader-atomic-float', '--vk-shader-atomic-float2',
	'--vk-shader-atomic-int64', '--vk-shader-subgroup-rotate']
GL_ATOMIC_OPTIONS = ['--gl-shader-atomic-float', '--gl-shader-atomic-float2',
	'--gl-shader-atomic-int64', '--gl-shader-subgroup-rotate']
AIR_ENVIRONMENTS = [item.split(':') for item in '''
	macos13:air64_v25-apple-macosx13.0.0:0x81 macos26:air64_v28-apple-macosx26.0.0:0x81
	ios16:air64_v25-apple-ios16.0.0:0x82 ios26-simulator:air64_v28-apple-ios26.0.0-simulator:0x87
	ios17-macabi:air64_v26-apple-ios17.0.0-macabi:0x86 tvos18:air64_v27-apple-tvos18.0.0:0x83
	xros2:air64_v27-apple-xros2.0.0:0x8b xros1-simulator:air64_v26-apple-xros1.0.0-simulator:0x8c
'''.split()]
CASTS = ('return $0 return $255 return $3000000000 return $1 return $16777216.0 '
	'return $16777217 return $-2 return $44 return $inf return $-9223372036854775808 '
	'return $0x1p64 iadd %r1, $128 iadd %r1, $-128')

TEST_ENTRIES = entries('''
	test:gather.comp test:project.vert build-bools:bools.comp build-logic:logic.comp
	dxil-bools:bools.comp test:tint.frag test:shade.frag raymarch:march.comp raymarch:cover.vert
	raymarch:paint.frag sweep:calls.frag glsl-names:shade.frag glsl-index:main.comp glsl-shifts:main.comp
	spirv-fragment:main.frag ir-constant:paint.frag ir-constant:fill.comp ir-indices:shade.frag
	ir-indices:inlined.frag ir-indices:fill.comp ir-indices:layered.frag ir-indices:samples.frag
	ir-indices:inferred.frag optmem-pure:main.comp optmem-pure:paint.frag optmem-paths:apart.comp
	optmem-paths:dynamic.comp optmem-paths:whole.comp optmem-paths:dead.comp
	optmem-paths:live.comp build-assign:main.comp optfold-fold:main.frag semadiag-dead:main.frag
	optinline-attributes:main.frag optinvert-loops:main.comp optfold-builtins:main.comp
	optbits-reads:reads.comp optsroa-structs:paint.frag optsroa-structs:pose.frag
	optsroa-structs:trace.frag optnarrow-loads:lit.frag optnarrow-loads:full.frag
	optnarrow-loads:carry.frag optnarrow-loads:advance.comp optifconv-ternary:paint.frag
	optifconv-ternary:main.comp glsl-sampled:paint.frag glsl-sampled:simple.frag
	glsl-sampled:layers.frag glsl-sampled:stack.comp glsl-sampled:resolve.frag
	glsl-sampled:single.frag glsl-sampled:copy.comp glsl-sampled:fetch.frag
	spirv-bindings:every.comp spirv-bindless:fetch.frag lower-idot:dots.comp
	lower-classify:tests.comp context-builtin:swap.comp context-builtin:shade.frag
	context-builtin:project.vert context-data:main.comp vertex-clip:cover.vert
	vertex-clip:paint.frag air-kernel:twice.comp air-kernel:ops.comp air-kernel:locals.comp
	air-kernel:loops.comp air-kernel:bare.comp air-kernel:mats.comp air-kernel:products.comp
	air-kernel:fast.comp build-methods:methods.comp build-generic-structs:generic.comp
	build-functions:functions.comp build-const-if:branches.comp build-function-values:values.comp
	build-value-generics:values.comp build-const-for:unrolled.comp build-spreads:spread.comp
	build-walks:walks.comp build-keyed:keyed.comp build-destructure:destructure.comp
	build-bits:bits.comp build-const-fn:computed.comp build-const-builtins:builtins.comp
	build-spaces:spaces.comp build-spaces:fixed.comp air-stage:project.vert air-stage:shade.frag
	sampling:paint.frag sampling:level.comp sampling:stored.frag lower-queries:forms.comp
	context-samples:shade.frag context-samples:fade.frag builtin-outputs:layered.vert
	builtin-outputs:deeper.frag builtin-outputs:shallower.frag interpolate-sampling:project.vert
	interpolate-sampling:shade.frag immediates:project.vert immediates:shade.frag immediates:fill.comp
	immediates:textured.frag
''')
ES_ENTRIES = entries('''
	test:project.vert test:tint.frag test:shade.frag glsl-names:shade.frag glsl-index:main.comp
	glsl-shifts:main.comp glsl-sampled:simple.frag glsl-sampled:single.frag glsl-sampled:fetch.frag
	context-builtin:shade.frag context-builtin:project.vert build-bools:bools.comp
	context-samples:shade.frag context-samples:fade.frag builtin-outputs:deeper.frag
	builtin-outputs:shallower.frag interpolate-sampling:project.vert interpolate-sampling:shade.frag
''')
AIR_ENTRIES = entries('''
	air-kernel:twice air-kernel:late air-kernel:ops air-kernel:locals air-kernel:loops
	air-kernel:bare air-kernel:mats air-kernel:products air-kernel:fast air-stage:project
	air-stage:shade lower-kill:paint lower-kill:tuples air-calls:calls air-calls:paint
	lower-idot:dots build-methods:methods build-generic-structs:generic build-const-if:branches
	build-function-values:values build-value-generics:values build-const-for:unrolled
	build-spreads:spread build-walks:walks build-keyed:keyed build-destructure:destructure
	build-bits:bits build-const-fn:computed build-const-builtins:builtins
	build-functions:functions build-spaces:spaces lower-reals:reals lower-integers:integers
	lower-classify:tests domain-tables:keyed global-constants:tables global-workgroup:scratch
	lower-ranges:ranges lower-floats:floats air-kernel:extremes air-kernel:quick
	air-kernel:transcendental simdgroup:lanes simdgroup-rotate:rotated
	simdgroup-lowered:lowered context-builtin:swap context-data:main dxil-bools:bools
	build-bools:bools dxil-constants:constants dxil-constants:wide spirv-copies:copy
	gradient:march build-spaces:fixed glsl-index:main optnarrow-loads:advance
	lower-sampling:sampling lower-sampling-shapes:shapes lower-sampling-implicit:paint
	lower-sampling-compare:compare lower-sampling-compare-implicit:paint lower-queries:forms
	lower-queries:sizes sampling:joined glsl-sampled:resolve ir-indices:layered
	air-matrices:project air-matrices:shade spirv-bindless:shade spirv-bindless:fetch
	spirv-bindless:join spirv-bindless:bound spirv-bindless:stamp sampling:stored
	context-samples:shade context-samples:fade builtin-outputs:layered builtin-outputs:deeper
	builtin-outputs:shallower interpolate-sampling:project interpolate-sampling:shade
	immediates:project immediates:shade immediates:fill immediates:textured immediates:stamp
	immediates-samplers:blit
''')
# Entry points using 8-bit buffers, tuples, struct values, references to structs, or math with no
# translation to DXIL yet.
DXIL_MISSING = {'mats', 'tuples', 'transcendental', 'generic', 'functions', 'spaces', 'walks',
	'unrolled', 'destructure', 'context-data:main', 'build-function-values:values',
	'build-bools:bools', 'spirv-copies:copy', 'air-matrices', 'spirv-bindless:bound'}
DXIL_IMAGE_ENTRIES = entries('''
	glsl-sampled:paint glsl-sampled:simple glsl-sampled:layers glsl-sampled:stack
	glsl-sampled:resolve glsl-sampled:single glsl-sampled:copy glsl-sampled:fetch
	spirv-texture:paint spirv-texture:copy spirv-bindless:shade spirv-bindless:fetch
	spirv-bindless:join bindless-heap:direct bindless-mixed:mixed bindless-whole:paint
	bindless-layered:layered sampling:paint sampling:level sampling:stored sampling:joined
	sampling:heaped lower-queries:forms ir-indices:shade ir-indices:inlined ir-indices:fill
	ir-indices:layered ir-indices:samples ir-indices:inferred
''')
LINKED_ENTRIES = entries('''
	lower-integers:integers lower-reals:reals lower-narrow:narrow lower-bytes:narrow
	lower-bitfields:wide lower-widths:wide lower-widths:narrow lower-widths:negate
''')
VULKAN_ENTRIES = entries('''
	spirv-texture:paint spirv-texture:copy spirv-bindings:joined sampling:joined
''')
ATOMIC_ENTRIES = entries('''
	atomics:counters atomics-float:floats atomics-float:extremes atomics-int64:wide
	simdgroup:lanes simdgroup-rotate:rotated
''')
DXIL_SIMD_ENTRIES = ATOMIC_ENTRIES + entries('simdgroup-lowered:lowered')


# Errors and warnings expected of a case are written at the end of the line they are reported on,
# as in '// error: MESSAGE', followed by any notes and helps in the same form. Compiling the case
# must report exactly those errors and warnings. Unexpected notes and helps are allowed.

DIRECTIVE = re.compile(r'// (error|warning): ')
NOTE = re.compile(r' // (note|help|error|warning): ')
REPORTED = re.compile(r'^(.*?):(\d+):\d+: (error|warning|note|help): (.*)$')


def annotations(path):
	wanted = []
	for line, text in enumerate(Path(path).read_text().split('\n'), 1):
		found = DIRECTIVE.search(text)
		if not found:
			continue
		kind, rest = found.group(1), text[found.end():]
		while True:
			note = NOTE.search(rest)
			wanted.append([kind, line, rest[:note.start()] if note else rest])
			if not note:
				break
			kind, rest = note.group(1), rest[note.end():]
	return wanted


def diagnostics(path):
	wanted = annotations(path)
	result = bto_c('-i', modules(), '-o', NULL, path, fails=None)
	failing = any(kind == 'error' for kind, _, _ in wanted)
	problems = []
	if (result.code != 0) != failing:
		problems.append('compiling %s' % ('succeeds' if failing else 'fails'))
	for text in result.err.splitlines():
		reported = REPORTED.match(text)
		have = [reported.group(3), int(reported.group(2)), reported.group(4)] if reported else None
		if reported and reported.group(1) == str(path) and have in wanted:
			wanted.remove(have)
		elif not reported or have[0] in ('error', 'warning'):
			problems.append(text)
	problems += ["%d: wanted '%s'" % (line, message) for _, line, message in wanted]
	if problems:
		fail('\n'.join(problems))


CASES = sorted(Path(HERE / 'cases').glob('*.bento')) + [HERE / 'overlay' / 'overlay.bento']
for case in CASES:
	register('test', partial(diagnostics, case.relative_to(HERE)), case.stem)


@test
def checked():
	compiling = [case.relative_to(HERE) for case in CASES if '// error:' not in case.read_text()]
	yield from bento_tests('--compile', compiling)


@test
def std():
	bento_test('--verify', STD)


@test
def native():
	yield from bento_tests('--execute', ['bitset', 'eval', 'except', 'literals', 'vm', 'oom', 'verify'])


# A constant array too long for one SPIR-V instruction is refused, not written as a corrupt module.
@test
def spirv_word_counts():
	sbc = compile('spirv-words', name='words')
	expect.fails(skd_llc, '--target=spirv', '--entry=main', sbc, '-o', NULL,
		error=r'SPIR-V instructions cannot be longer than 65535 words')


# Code from 'bto-c --gen' is the same as from skd-llc for every target, including those that go back
# to patch sizes and hashes.
@test
def generated_by_bto_c():
	sbc = compile('air-kernel', name='gen')
	for target in ('glsl', 'spirv', 'dxil', 'air'):
		direct = bto_c('-o', NULL, '--gen=' + target, '--entry=twice', source('air-kernel')).out
		expect.same(direct, skd_llc('--target=' + target, '--entry=twice', sbc, '-o', '-').out,
			'%s from bto-c and skd-llc' % target)


# A write that fails when the output is closed is reported and the tool fails, for generated code
# and for the profile.
@test
def full_disk():
	if not os.path.exists('/dev/full'):
		return
	sbc = compile('test', '--opt')
	expect.fails(skd_llc, '--entry=shade', sbc, '-o', '/dev/full', error=r'input or output error')
	expect.fails(bto_c, '--profile=/dev/full', '-o', NULL, source('test'),
		error=r'input or output error')


@test
def piped_ir():
	ir = skd_dis('-', '-o', '-', stdin=piped('test')).out
	expect.same(bto_c('-o', work('test.sbc'), '--ir', '--opt', source('test')).out, ir,
		'the piped and printed IR')


@test
def glsl_entries():
	shaders = []

	def check(case, entry):
		name = entry.split('.')[0]
		out = Path(source(case)).stem + '.' + entry
		code = glsl(case, name, '--opt')
		expect.same(code, glsl(case, name, '--opt', '--image'), 'GLSL through an image')
		expect.same(code, skd_llc('-', '--opt', '--entry=' + name, '-o', '-',
			stdin=piped(case)).out, 'GLSL through the tools')
		shaders.extend([write(out, code), write('raw.' + out, glsl(case, name))])

	def check_es(case, entry):
		sbc = compile(case, '--opt')
		out = work('es.%s.%s' % (case, entry))
		skd_llc('--es', '--entry=' + entry.split('.')[0], sbc, '-o', out)
		shaders.append(out)

	yield 'sweep', sweep
	yield from parts(check, TEST_ENTRIES)
	yield from parts(check_es, ES_ENTRIES, 'es ')
	yield 'glslangValidator', partial(glslang, shaders)


@test
def sroa_structs():
	for entry in ('paint', 'pose', 'trace'):
		expect(glsl('optsroa-structs', entry, '--opt')).lacks(
			r'^\s+(Surface|Material|Body|Limb|Joint|Ray) r[0-9]+ = r[0-9]+;')


@test
def narrow_loads():
	for entry in ('lit', 'full', 'carry', 'advance'):
		expect(glsl('optnarrow-loads', entry, '--opt')).lacks(
			r'^\s+(Scene|Light|Particle)(\[[0-9]+\])? r[0-9]+ = ')


@test
def ifconv_ternary():
	expect(glsl('optifconv-ternary', 'paint', '--opt')).lacks(r'^\s*if \(')
	expect(glsl('optifconv-ternary', 'main', '--opt')).count(r'^\s*if \(', 3)


# Sequences over SKD_VALUE_LIMIT (128 bytes) are built in memory with loops instead of large
# constructs or chains of inserts and extracts, regardless of element count.
@test
def large_initializers():
	sbc = work('build-large-init.sbc')
	ir = bto_c('-o', sbc, '--ir', source('build-large-init')).text
	skd('val', sbc)
	sections = {}
	for block in ir.split('\nfn @')[1:]:
		name = block.split('(', 1)[0]
		sections[name] = block
	for name in ('small_f32', 'small_mat'):
		fn = expect(sections[name])
		fn.has(r' = construct ')
		fn.lacks(r'loop\.dispatch')
	for name in ('large_f32', 'large_mat', 'huge'):
		fn = expect(sections[name])
		fn.has(r'loop\.dispatch')
		fn.lacks(r' = (construct|insert|extract) ')
	expect(sections['check_loops']).lacks(r' = (insert|extract) ')
	# 32*2 + 5 (= 69) + 1 + 5 + 2 + 3 + 9 + 2 + 7 = 98.0
	expect(sections['checked']).has(r'return \$98\.0$')


# Nested ternaries and nested ifs with local variables emit one PHI per level, not N*(N+1)/2 dead
# PHIs carrying out-of-scope slots. Loop-carried variables read only inside an if still merge.
@test
def nested_phis():
	n = 100
	chain = ' : '.join('x == %d ? d.v[%d]' % (i, i) for i in range(n)) + ' : d.v[%d]' % n
	ifs = []
	for i in range(n):
		ifs.append('\tif x == %d { let t%d = d.v[%d]; out = t%d + 1; } else {' % (i, i, i, i))
	ifs.append('\tout = d.v[%d];' % n)
	ifs.append('\t' + '}' * n)
	src = write('nested-phis.bento', '''
struct Data { [[storage(0)]] v: [array; _]u32, }

const fn carried(n: u32) -> u32 {
	let acc: u32 = 0;
	for let i: u32 = 0; i < n; i += 1 {
		if i %% 2 == 0 {
			acc = acc + i + 1;
		}
	}
	return acc;
}

const CARRIED = carried(6);

[[stage(.Compute), workgroup_size(1)]]
fn ternaries(d: Data) {
	let x = d.v[0];
	d.v[1] = %s;
	d.v[2] = CARRIED;
}

[[stage(.Compute), workgroup_size(1)]]
fn branches(d: Data) {
	let x = d.v[0];
	let out: u32 = 0;
%s
	d.v[1] = out;
}
''' % (chain, '\n'.join(ifs)))
	sbc = work('nested-phis.sbc')
	ir = bto_c('-o', sbc, '--ir', src).text
	skd('val', sbc)
	sections = {}
	for block in ir.split('\nfn @')[1:]:
		sections[block.split('(', 1)[0]] = block
	expect(sections['ternaries']).count(r' = phi ', n)
	# i = 0, 2, 4 -> (0+1) + (2+1) + (4+1) = 9
	expect(sections['ternaries']).has(r'store %r\d+, \$9\b')
	expect(sections['branches']).count(r' = phi ', n)


# Lines end at '\n', '\r\n', or a lone '\r', and characters are counted from the start of the line.
@test
def lsp_positions():
	text = 'const A: u32 = 1;\r\nconst B: u32 = 2;\rconst C: u32 = 3;\n\tconst D: u32 = 4;\n'
	starts = [(symbol['name'], symbol['selectionRange']['start']) for symbol in lsp_symbols(text)]
	want = [('A', 0, 6), ('B', 1, 6), ('C', 2, 6), ('D', 3, 7)]
	expect.equal(starts, [(name, {'line': line, 'character': at}) for name, line, at in want],
		'the symbol positions')


# The symbols of a document cost the size of the document once, not once per position.
@test
def lsp_symbols_scale():
	def measure(n):
		text = ''.join('const A%d: u32 = %d;\n' % (k, k) for k in range(n))
		start = time.perf_counter()
		lsp_symbols(text)
		return time.perf_counter() - start
	scales('symbols', 2000, measure)


# Linking many globals that share a name (such as local constants) stays linear.
@test
def link_shared_names():
	def measure(n):
		body = ''.join('\t{ const C = [array; 2]u32 { %d, 1 }; s += C[i & 1]; }\n' % k for k in range(n))
		src = write('shared-names-%d.bento' % n,
			'module m;\nexport fn f(i: u32) -> u32 {\n\tlet s: u32 = 0;\n%s\treturn s;\n}\n' % body)
		sbc = work('shared-names-%d.sbc' % n)
		bto_c('-o', sbc, src)
		return skd_link('-o', work('shared-names-%d.link.sbc' % n), sbc).seconds
	scales('link_shared_names', 1000, measure)


# Looping over a domain or enum steps through a shared constant run table instead of an R-deep
# select chain per loop, so N loops over N runs stay linear and const for handles sparse domains.
@test
def domain_run_loops():
	def loops(n):
		vals = ', '.join(str(3 * i) for i in range(n))
		body = ''.join('\tfor x in D { s += (x as u32) * %d; }\n' % i for i in range(n))
		return ('struct Data { [[storage(0)]] out: u32, }\n'
			'domain D : u32 { %s }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) {\n\tlet s: u32 = 0;\n%s\td.out = s;\n}\n' % (vals, body))
	compiles(loops, 400)
	sparse = ', '.join(str(3 * i) for i in range(600))
	src = write('domain-runs.bento', '''
struct Data { [[storage(0)]] out: [array; 9]u32, }

domain Sparse : u32 { %s }
domain Mixed : u32 { 1, 4, 9, 10, 20..=30 }
domain ByteTop : u8 { 2, 253..=255 }
domain Signed : i32 { -10..=-8, -1, 5..=7 }
domain OneFloat : f32 { 2.5 }
domain MultiFloat : f32 { 1.0, 2.5, 4.0 }
enum Gaps : u32 { A = 0, B = 3, C = 4, D = 10 }

const fn sum_sparse() -> u32 {
	let s: u32 = 0;
	const for x in Sparse { s += x as u32; }
	return s;
}

const fn sum_mixed() -> u32 {
	let a: u32 = 0;
	for x in Mixed { a += x as u32; }
	let b: u32 = 0;
	const for x in Mixed { b += x as u32; }
	return a * 1000 + b;
}

const fn ctrl_mixed() -> u32 {
	let s: u32 = 0;
	for x in Mixed {
		let v = x as u32;
		if v == 4 || v == 10 { continue; }
		if v == 25 { break; }
		s += v;
	}
	return s;
}

const fn early_const() -> u32 {
	let s: u32 = 0;
	const for x in Mixed {
		const if (x as u32) == 22 { return s; }
		s += x as u32;
	}
	return 9999;
}

const fn byte_top() -> u32 {
	let a: u32 = 0;
	for x in ByteTop { a += x as u32; }
	let b: u32 = 0;
	const for x in ByteTop { b += x as u32; }
	return a * 1000 + b;
}

const fn signed_sum() -> u32 {
	let a: i32 = 0;
	for x in Signed { a += x as i32; }
	let b: i32 = 0;
	const for x in Signed { b += x as i32; }
	return ((a + 100) as u32) * 1000 + ((b + 100) as u32);
}

const fn float_sum() -> u32 {
	let a: f32 = 0.0;
	for x in OneFloat { a += x as f32; }
	const for x in OneFloat { a += x as f32; }
	for x in MultiFloat { a += x as f32; }
	const for x in MultiFloat { a += x as f32; }
	return (a * 2.0) as u32;
}

const fn enum_sum() -> u32 {
	let a: u32 = 0;
	for x in Gaps { a += x as u32; }
	let b: u32 = 0;
	const for x in Gaps { b += x as u32; }
	return a * 100 + b;
}

const R0 = sum_sparse();
const R1 = sum_mixed();
const R2 = ctrl_mixed();
const R3 = early_const();
const R4 = byte_top();
const R5 = signed_sum();
const R6 = float_sum();
const R7 = enum_sum();

[[stage(.Compute), workgroup_size(1)]]
fn main(d: Data) {
	d.out[0] = R0;
	d.out[1] = R1;
	d.out[2] = R2;
	d.out[3] = R3;
	d.out[4] = R4;
	d.out[5] = R5;
	d.out[6] = R6;
	d.out[7] = R7;
	let s: u32 = 0;
	for x in Mixed { s += x as u32; }
	for x in Mixed { s += x as u32; }
	d.out[8] = s;
}
''' % sparse)
	sbc = work('domain-runs.sbc')
	ir = bto_c('-o', sbc, '--ir', src).text
	skd('val', sbc)
	# Six multi-run domains across 15 loops share one @runs table each (OneFloat needs none).
	expect(ir).count(r'^global @runs\b', 6)
	expect(ir).has(r'store %r\d+, \$539100\b')
	expect(ir).has(r'store %r\d+, \$299299\b')
	expect(ir).has(r'store %r\d+, \$120\b')
	expect(ir).has(r'store %r\d+, \$65\b')
	expect(ir).has(r'store %r\d+, \$764764\b')
	expect(ir).has(r'store %r\d+, \$90090\b')
	expect(ir).has(r'store %r\d+, \$40\b')
	expect(ir).has(r'store %r\d+, \$1717\b')


# Dynamic and constant 'for i in j..<k' / 'for i in j..=k' work for signed (including negative),
# unsigned, narrow, 64-bit, empty, and const-generic bounds without materializing range arrays.
@test
def dynamic_ranges():
	src = write('dynamic-ranges.bento', '''
struct Data { [[storage(0)]] out: [array; 14]u32, }

const fn sum_u32(a: u32, b: u32, inc: b32) -> u32 {
	let s: u32 = 0;
	if inc {
		for x in a..=b { s += x; }
	} else {
		for x in a..<b { s += x; }
	}
	return s;
}

const fn sum_i32(a: i32, b: i32, inc: b32) -> i32 {
	let s: i32 = 0;
	if inc {
		for x in a..=b { s += x; }
	} else {
		for x in a..<b { s += x; }
	}
	return s;
}

const fn sum_i64(a: i64, b: i64) -> i64 {
	let s: i64 = 0;
	for x in a..=b { s += x; }
	return s;
}

const fn sum_i8_full(a: i8, b: i8) -> i32 {
	let s: i32 = 0;
	for x in a..=b { s += x as i32; }
	return s;
}

const fn sum_u8_top(a: u8, b: u8) -> u32 {
	let s: u32 = 0;
	for x in a..=b { s += x as u32; }
	return s;
}

const fn sum_u64_top(a: u64, b: u64) -> u32 {
	let s: u32 = 0;
	for x in a..=b { s += (x & 0xff) as u32; }
	return s;
}

const fn ctrl(a: i32, b: i32) -> i32 {
	let s: i32 = 0;
	for x in a..=b {
		if x == -2 || x == 1 { continue; }
		if x == 3 { break; }
		s += x;
	}
	return s;
}

const fn unrolled(const a: i32, const b: i32) -> i32 {
	let s: i32 = 0;
	const for x in a..=b { s += x; }
	return s;
}

const R0 = sum_u32(2, 6, false);            // 2+3+4+5 = 14
const R1 = sum_u32(2, 6, true);             // 2+3+4+5+6 = 20
const R2 = sum_u32(0, 0, false);            // empty -> 0
const R3 = sum_u32(5, 3, true);             // inverted -> 0
const R4 = (sum_i32(-10, -8, true) + 100) as u32;   // -27 + 100 = 73
const R5 = (sum_i32(-5, 5, true) + 100) as u32;     // 0 + 100 = 100
const R6 = (sum_i32(-1, -5, false) + 100) as u32;   // empty -> 100
const R7 = (sum_i64(-5, -1) + 100) as u32;          // -15 + 100 = 85
const R8 = (sum_i8_full(-128, 127) + 200) as u32;   // -128 + 200 = 72
const R9 = sum_u8_top(253, 255);                    // 253+254+255 = 762
const R10 = sum_u64_top(0xfffffffffffffffe, 0xffffffffffffffff); // 254+255 = 509
const R11 = (ctrl(-4, 5) + 100) as u32;             // (-4)+(-3)+(-1)+0+2 = -6 -> 94
const R12 = (unrolled(-4, 2) + 100) as u32;         // -4-3-2-1+0+1+2 = -7 -> 93
const R13 = (unrolled(5, 3) + 100) as u32;          // empty -> 100

[[stage(.Compute), workgroup_size(1)]]
fn main(d: Data) {
	d.out[0] = R0;
	d.out[1] = R1;
	d.out[2] = R2;
	d.out[3] = R3;
	d.out[4] = R4;
	d.out[5] = R5;
	d.out[6] = R6;
	d.out[7] = R7;
	d.out[8] = R8;
	d.out[9] = R9;
	d.out[10] = R10;
	d.out[11] = R11;
	d.out[12] = R12;
	d.out[13] = R13;
}

[[stage(.Compute), workgroup_size(1)]]
fn runtime_loop(d: Data) {
	let lo = d.out[0] as i32;
	let hi = d.out[1] as i32;
	let s: i32 = 0;
	for x in lo..=hi { s += x; }
	for y in 0..<d.out[2] { s += y as i32; }
	let big = [array; ?]u32 { ...0..=100000 };
	d.out[3] = s as u32 + big[d.out[0]];
}
''')
	sbc = work('dynamic-ranges.sbc')
	ir = bto_c('-o', sbc, '--ir', src).text
	skd('val', sbc)
	# No constant global materialized for the 100,001-element runtime spread.
	expect(ir).lacks(r'^global @folded\b')
	for value in (14, 20, 0, 73, 100, 85, 72, 762, 509, 94, 93):
		expect(ir).has(r'store %%r\d+, \$%d\b' % value)
	for target in ('glsl', 'spirv', 'air', 'dxil'):
		skd('llc', '--target=' + target, '--entry=runtime_loop', sbc, '-o',
			work('dynamic-ranges.' + target))


# Saying 'using module' again for a module already brought in costs nothing more.
@test
def using_modules():
	def usings(n):
		text = 'module big;\n' + ''.join('export const B%d: u32 = %d;\n' % (i, i) for i in range(n))
		bto_c('-o', work('using') / 'big.sbc', write('using/big.bento', text))
		return ('import big;\n' + 'using module big;\n' * n +
			'struct Data { [[storage(0)]] v: [array; _]u32 }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) { d.v[0] = B7 + B%d; }\n' % (n - 1))
	compiles(usings, 500, '-i', work('using'))


# In DXIL, loading an array from a buffer grows with its length.
@test
def dxil_array_loads():
	def copied_array(n):
		return ('struct Data { [[storage(0)]] v: [array; _][array; %d]u32 }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) { d.v[1] = d.v[0]; }\n' % n)
	compiles(copied_array, 2500, '--gen=dxil', '--entry=main')


# SPIR-V and DXIL find non-uniform values in time that grows with the function, even when values
# pass it along a chain of loop PHIs.
@test
def nonuniform_chains():
	def rotated(n):
		lets = ''.join('\tlet a%d: u32 = %d;\n' % (i, i) for i in range(1, n + 1))
		moves = ''.join('\t\ta%d = a%d;\n' % (i, i + 1) for i in range(1, n))
		return ('struct Data { [[storage(0)]] v: [array; _]u32 }\n'
			'fn h(x: u32, n: u32) -> u32 {\n%s\tfor let i: u32 = 0; i < n; i += 1 {\n%s\t\ta%d = x;\n'
			'\t}\n\treturn a1;\n}\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) { d.v[0] = h(d.v[1], d.v[2]); }\n' % (lets, moves, n))
	for target in ('spirv', 'dxil'):
		compiles(rotated, 500, '--gen=' + target, '--entry=main')


# Constant buffer fields in DXIL are checked against their rows in time that grows with the type,
# however deep its arrays are nested.
@test
def dxil_nested_rows():
	def nested_rows(n):
		return ('[[layout(.Scalar)]]\nstruct Tight { data: %su32 }\n'
			'struct Data { [[storage(0)]] out: [array; _]u32, [[constant(1)]] tight: Tight }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) { d.out[0] = d.tight.data%s; }\n' % ('[array; 2]' * n, '[0]' * n))
	compiles(nested_rows, 7, '--gen=dxil', '--entry=main')


# The inputs each DXIL output depends on are found in time that grows with the entry point, even
# when an input moves along a chain of loop PHIs.
@test
def dxil_input_chains():
	def input_chain(n):
		lets = ''.join('\tlet a%d: f32 = 0.0;\n' % k for k in range(n + 1))
		moves = ''.join('\t\ta%d = a%d;\n' % (k, k - 1) for k in range(n, 0, -1))
		return ('struct Mesh { [[attribute(0)]] position: f32x4, [[attribute(1)]] count: u32 }\n'
			'struct Out { [[position]] at: f32x4 }\n'
			'[[stage(.Vertex)]]\n'
			'fn main(m: Mesh) -> Out {\n%s\tfor let i: u32 = 0; i < m.count; i += 1 {\n%s'
			'\t\ta0 = m.position.x;\n\t}\n'
			'\treturn Out { f32x4 { a%d, 0.0, 0.0, 1.0 } };\n}\n' % (lets, moves, n))
	compiles(input_chain, 2000, '--gen=dxil', '--entry=main')


# The handle kinds of a heap lowering are found in time that grows with the function, even when a
# heap texture moves along a chain of struct fields around a loop. The program is refused by both
# targets after lowering.
@test
def heap_handle_chains():
	def heap_chain(n):
		lets = ''.join('\tlet t%d = Holder { d.fallback };\n' % k for k in range(n + 1))
		moves = ''.join('\t\tt%d.t = t%d.t;\n' % (k, k - 1) for k in range(n, 0, -1))
		return ('struct Holder { t: [texture; 2]f32 }\n'
			'struct Textures { albedo: [array; 64][texture; 2]f32 }\n'
			'struct Pixel { [[color(0)]] color: f32x4 }\n'
			'struct Draw {\n\t[[constant(0), heap]] textures: Textures,\n'
			'\t[[texture(0)]] fallback: [texture; 2]f32,\n'
			'\t[[location(0), interpolate(.Flat)]] which: u32,\n}\n'
			'[[stage(.Fragment)]]\n'
			'fn main(d: Draw) -> Pixel {\n%s\tfor let i: u32 = 0; i < d.which; i += 1 {\n%s'
			'\t\tt0.t = d.textures.albedo[i %% 64];\n\t}\n'
			'\treturn { t%d.t[...i32x2 { 0, 0 }] };\n}\n' % (lets, moves, n))
	for target in ('spirv', 'dxil'):
		compiles(heap_chain, 1000, '--gen=' + target, '--entry=main', fails=True)


# Range keys of a table over a domain cost the ranges they cover, not every range of the domain.
@test
def domain_keys():
	def domain_table(n):
		values = ', '.join(str(2 * k) for k in range(n))
		keys = ', '.join('%d..=%d = %d' % (2 * k, 2 * k, k) for k in range(n))
		return ('domain D : u32 { %s }\nconst T = [table; D]u32 { %s };\n'
			'struct Data { [[storage(0)]] v: [array; _]u32 }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) { d.v[0] = T[d.v[1] as D]; }\n' % (values, keys))
	compiles(domain_table, 2000)


# CSE over sibling blocks that compute the same value grows with the number of blocks.
@test
def cse_siblings():
	def siblings(n):
		ifs = ['\tif d.v[%d] > %d { d.v[%d] = x * 3; }' % (i % 7, i, i % 11 + 20) for i in range(n)]
		return ('struct Data { [[storage(0)]] v: [array; _]u32 }\n'
			'[[stage(.Compute), workgroup_size(1)]]\n'
			'fn main(d: Data) {\n\tlet x = d.v[0];\n%s\n}\n' % '\n'.join(ifs))
	compiles(siblings, 2000, '--opt')


# Each body in a chain of const fns called at compile time, deepest last, is walked once.
@test
def const_fn_chain():
	def const_chain(n):
		fns = ['const fn c%d(x: u32) -> u32 { if x == 0 { return 0; } return c%d(x - 1) + 1; }'
			% (k, k - 1) for k in range(1, n + 1)]
		consts = ['const K%d = c%d(0);' % (k, k) for k in range(1, n + 1)]
		return '\n'.join(['const fn c0(x: u32) -> u32 { return x; }'] + fns + consts
			+ ['fn main() -> u32 { return K%d; }' % n]) + '\n'
	compiles(const_chain, 1000)


# The workgroup memory under many entry points with a limit, all calling one long chain, is summed
# in time that grows with the program.
@test
def workgroup_limits():
	def limited_entries(n):
		chain = ['fn h%d(i: u32) -> u32 with (group: std::WorkGroup) { '
			'let w: workgroup [array; 4]u32; w[i %% 4] = i; return w[0]; }' % n]
		chain += ['fn h%d(i: u32) -> u32 with (group: std::WorkGroup) { return h%d(i) + 1; }'
			% (k, k + 1) for k in range(n - 1, -1, -1)]
		entries = ['[[stage(.Compute), workgroup_size(1), workgroup_limit(1024)]] '
			'fn e%d(cs: D) with (group: std::WorkGroup) { cs.out[0] = h0(%d); }' % (e, e)
			for e in range(n)]
		return '\n'.join(['import std;', 'struct D { [[storage(0)]] out: [array; _]u32 }']
			+ chain + entries) + '\n'
	compiles(limited_entries, 2000)


# The bindings of a struct used by many entry points are checked and built once.
@test
def shared_interface():
	def shared_bindings(n):
		fields = ''.join('\t[[storage(%d)]] b%d: [array; _]u32,\n' % (k, k) for k in range(n))
		entries = ''.join('[[stage(.Compute), workgroup_size(1)]] fn e%d(cs: D) { cs.b%d[0] = %d; }\n'
			% (k, k, k) for k in range(n))
		return 'struct D {\n%s}\n%s' % (fields, entries)
	compiles(shared_bindings, 500)


@test
def algebra_numbers():
	ir = expect(opt_ir('optalgebra-numbers'))
	ir.count(r' = fgeq | = fgt ', 2)
	ir.count(r' = flt ', 1)


@test
def saturating_limits():
	code = expect(glsl('lower-saturating', 'main'))
	code.count(r'\^ int64_t\(9223372036854775807l\);', 2)
	code.lacks(r'9223372036854775807l - 1l')


@test
def fold_compares():
	ir = expect(opt_ir('optfold-compares'))
	ir.count(r'^\s+return \$-1$', 4)
	ir.lacks(r'^\s+return \$255$')


@test
def algebra_contradictions():
	expect(opt_ir('optalgebra-contradictions')).has(r'store %r[0-9]*, \$128$')


@test
def algebra_split():
	ir = expect(opt_ir('optalgebra-split'))
	ir.lacks(r' = (idiv|udiv|irem|urem) ')
	ir.count(r' = (imule|umule) ', 4)


@test
def algebra_splat_unary():
	sbc = work('optalgebra-splat.sbc')
	bto_c('--opt', '-o', sbc, source('optalgebra-splat'))
	skd('val', sbc)
	dxil(work('optalgebra-splat.dxil'), '--opt', '--entry=main', sbc)
	for target in ('glsl', 'spirv', 'air'):
		skd('llc', '--target=' + target, '--opt', '--entry=main', sbc, '-o',
			work('optalgebra-splat.' + target))


@test
def algebra_choose():
	ir = opt_ir('optalgebra-choose')
	wants = {'yes': r'^\treturn \$true$', 'no': r'^\treturn \$false$', 'choose': r'^\treturn %r1$'}
	names = re.findall(r'^fn @((yes|no|choose)_\w+)\(', ir, re.M)
	expect.equal(len(names), 209, 'the count of folded functions')
	for name, kind in names:
		body = expect(function(ir, name))
		body.count(r'^\t', 1)
		body.has(wants[kind])


@test
def algebra_canonical():
	expect(opt_ir('optalgebra-canonical')).count(r' = fcanonicalize ', 1)


@test
def algebra_templates():
	expect(opt_ir('optalgebra-templates')).has(r'store %r[0-9]*, \$0x1\.6a09e6p0$')


@test
def algebra_contract():
	ir = expect(opt_ir('optalgebra-contract'))
	ir.count(r' = fma ', 2)
	ir.count(r' = fneg ', 2)
	ir.lacks(r' = fsub ')
	ir.has(r' = fmul %r[0-9]*, \$-2\.0$')


@test
def memory_paths():
	ir = opt_ir('optmem-paths')
	for fn, loads, stored in (('apart', 0, '58'), ('dynamic', 2, ''), ('whole', 1, ''),
		('dead', 1, ''), ('live', 1, '1')):
		body = expect(function(ir, fn))
		body.count(r' = load ', loads)
		if stored:
			body.has(r'store %r[0-9]*, \$' + stored + r'\.0$')
	expect(function(ir, 'dead')).lacks(r'store %r[0-9]*, \$1\.0$')


@test
def fold_bitcast():
	ir = expect(opt_ir('optfold-bitcast'))
	ir.count(r' = bitcast ', 1)
	ir.has(r'construct \$0\.0, \$1\.0$')
	ir.has(r'return \$3221240832$')
	ir.has(r'return \$97279$')
	ir.has(r'return \$67141632$')
	ir.count(r'construct \$1\.0, \$-2\.0$', 2)


@test
def fold_nonans():
	ir = expect(opt_ir('optfold-nonans'))
	ir.count(r' = (ffloor|fsqrt|frem) ', 3)
	ir.has(r'construct \$0\.0, \$0\.0, \$0\.0, \$2\.0$')
	ir.has(r'return \$0$')


@test
def fold_builtins():
	ir = opt_ir('optfold-builtins')
	main = expect(ir[ir.index('\nfn @main') + 1:])
	main.lacks(r' = (fceil|fround|froundeven|ffract|isign|iabs|ilsb|imsb|umsb|isnan|isinf|isfinite) ')
	main.lacks(r' = (isnormal|fldexp|mtranspose|shuffle|bfi|ibfe|ubfe|fsign|fmin|bitcast) ')


# 64-bit bit fields with 32-bit offsets and counts are folded to their values.
@test
def fold_widths():
	main = expect(opt_ir('optfold-widths'))
	for value in ('255', '22136', '280375465082880', '-8'):
		main.has(r'store %r\d+, \$' + value + '$')


@test
def bits_reads():
	ir = expect(opt_ir('optbits-reads'))
	ir.lacks(r' = (bxor|bor|bfi|fneg|fabs) ')
	ir.count(r' = (ubfe|ibfe) ', 3)


@test
def invert_loops():
	sbc = compile('optinvert-loops', name='invert-loops')
	once = work('invert-loops.opt.sbc')
	expect(skd_opt(sbc, '-o', once)).has(r'^invert *7$')
	expect(skd_opt(once)).has(r'^invert *0$')


@test
def sroa_base():
	sbc = compile('optsroa-base', '--opt', name='sroa-base')
	expect(skd_dis(sbc, '-o', '-')).count(r'extract %r1, \$[01]', 3)


@test
def build_assign():
	sbc = compile('build-assign', name='build-assign')
	expect(skd_dis(sbc, '-o', '-')).count(r'call @next', 6)


# The inline hint of each function is written in every target with a place for it: the function
# control in SPIR-V and the noinline and alwaysinline attributes in DXIL and AIR. With --opt the
# only function left is the one never inlined.
@test
def inline_attributes():
	ir = expect(opt_ir('optinline-attributes'))
	ir.has(r'call @kept')
	ir.lacks(r'call @forced')
	ir.has(r'fast\(allowreassoc, nonans\):')
	ir.has(r'= fma ')
	want = (((), 'forced Inline,fused None,kept DontInline,sum None',
		'forced alwaysinline,fused,kept noinline,sum'), (('--opt',), 'kept DontInline', 'kept noinline'))
	for flags, spirv, llvm in want:
		sbc = compile('optinline-attributes', *flags, name='inline')
		skd_llc('--target=spirv', '--entry=main', sbc, '-o', work('inline.spv'))
		controls = re.findall(r'%(\w+) = OpFunction %float (\w+)', spirv_dis(work('inline.spv')))
		expect.equal(','.join(sorted('%s %s' % control for control in controls)), spirv,
			'the function controls')
		dxil(work('inline.dxil'), '--entry=main', sbc)
		if not found('llvm-dis'):
			continue
		module = air_module(work('inline.metallib'), 'main', sbc)
		groups = dict(re.findall(r'^attributes (#\d+) = \{ (.*) \}$', module, re.M))
		defined = re.findall(r'^define internal [^@]*@(\w+)\([^)]*\)(?: (#\d+))?', module, re.M)
		attributes = sorted(('%s %s' % (name, groups.get(group, ''))).rstrip() for name, group in defined)
		expect.equal(','.join(attributes), llvm, 'the function attributes')


@test
def const_casts():
	ir = bto_c('-o', work('const-casts.sbc'), '--ir', source('const-casts')).text
	folded = re.findall(r'iadd %r1, \$[^ \n]*|return \$[^ \n]*', ir)
	expect.equal(' '.join(folded), CASTS, 'the folded casts')


@test
def dag_structs():
	for opt in RAW_AND_OPT:
		expect.fails(bto_c, *opt, '-o', work('dag.sbc'), source('dag-structs'),
			error=r"type 'S29' is too large")


@test
def const_args():
	ir = expect(opt_ir('const-args'))
	ir.has(r'return \$17$')
	ir.has(r'return \$14$')
	ir.has(r'return \$6\.0$')
	ir.has(r'imul %r\d+, \$3$')


@test
def signed_ranges():
	expect(opt_ir('lower-ranges-signed')).has(r'return \$22$')


PARAMS = 222


@test
def parameter_limit():
	contexts = 'struct C0 { a: u32 }\nstruct C1 { b: u32 }\n'
	for n in (PARAMS - 2, PARAMS - 1):
		names = ', '.join('p%d: u32' % i for i in range(n))
		types = ', '.join(['u32'] * n)
		for decl in ('fn g(%s) with (c0: C0, c1: C1) {}' % names, 'type G = fn(%s) with (C0, C1);' % types):
			text = (contexts + decl + '\n').encode()
			if n == PARAMS - 2:
				bto_c('-o', NULL, '-', stdin=text)
			else:
				expect.fails(bto_c, '-o', NULL, '-', stdin=text,
					error='functions can have at most %d parameters' % PARAMS)


# Each input of an entry point is a parameter of it.
@test
def input_limit():
	for n in (PARAMS, PARAMS + 1):
		fields = ''.join('\t[[location(%d), interpolate(.Flat)]] v%d: u32,\n' % (i, i) for i in range(n))
		text = ('struct In {\n%s}\nstruct Out {\n\t[[color(0)]] c: f32x4,\n}\n[[stage(.Fragment)]]\n'
			'fn main(i: In) -> Out {\n\treturn { f32x4 { 0.0, 0.0, 0.0, 1.0 } };\n}\n' % fields).encode()
		if n == PARAMS:
			bto_c('-o', NULL, '-', stdin=text)
		else:
			expect.fails(bto_c, '-o', NULL, '-', stdin=text,
				error='entry points can have at most %d inputs, not %d' % (PARAMS, n))


@test
def compared_texels():
	sbc = compile('gen-compared-texels', name='texels')
	for target in (['--target=glsl'], ['--target=spirv', '--env=opengl4.5']):
		expect.says(skd_llc, *target, '--entry=main', sbc, '-o', work('texels.out'),
			error=r"can't read texels of the compared")
	skd_llc('--target=spirv', '--entry=main', sbc, '-o', work('texels.spv'))


@test
def rebuilt_in_c():
	cc = os.environ.get('CC') or next((c for c in ('cc', 'clang', 'gcc') if found(c)), None)

	def check(case):
		sbc = compile(case, '--opt', name='rebuild')
		skd_llc('--target=bto', sbc, '-o', work('rebuild.c'))
		if cc:
			includes = ['-I' + str(ROOT / 'src' / part) for part in ('bin', 'lib/shokado', 'lib/bento')]
			run([cc, '-std=c11', '-fsyntax-only', *includes, work('rebuild.c')])

	for case in ('test', 'raymarch', 'air-kernel', 'lower-columns'):
		yield case, partial(check, case)


# In OpenGL these entry points are generated as SPIR-V 1.3 for the simdgroup builtins in them and
# validated as plain spv1.3.
SPIRV_1_3 = {('test', 'gather.comp'), ('spirv-fragment', 'main.frag'),
	('context-builtin', 'swap.comp')}


@test
def spirv_entries():
	if not found('spirv-val'):
		return

	def check(case, entry):
		name = entry.split('.')[0]
		for opt in RAW_AND_OPT:
			sbc = compile(case, *opt)
			for env in SPIRV_ENVIRONMENTS:
				opengl = env == 'opengl4.5' and (case, entry) in SPIRV_1_3
				spirv(work(name + '.spv'), env, '--entry=' + name, sbc, valid='spv1.3' if opengl else None)

	yield 'sweep', sweep
	yield from parts(check, TEST_ENTRIES)


# Atomics, barriers, and simdgroup operations are generated raw and optimized for SPIR-V from 1.3,
# for OpenGL where supported, and for GLSL and GLSL ES. Atomics on floats and 64-bit integers
# require the device option for each. Simdgroup rotation is emulated with shuffles unless the device
# option for it is given.
@test
def atomics():
	shaders = []

	def check(case, name):
		wide = name in ('floats', 'extremes', 'wide')
		for raw, opt in (('raw', ()), ('opt', ('--opt',))):
			sbc = compile(case, *opt, name=raw)
			for env in ('vulkan1.1', 'vulkan1.2', 'vulkan1.3', 'vulkan1.4', 'opengl4.5'):
				opengl = env == 'opengl4.5'
				if opengl and wide:
					continue
				spirv(work(name + '.spv'), env, *([] if opengl else ATOMIC_OPTIONS), '--entry=' + name,
					sbc, valid='spv1.3' if opengl else None)
			out = 'atomic.%s.%s' % (raw, name)
			shaders.append(work(out + '.comp'))
			skd_llc(*GL_ATOMIC_OPTIONS, '--entry=' + name, sbc, '-o', shaders[-1])
			if not wide:
				shaders.extend([work(out + '.bare.comp'), work(out + '.es.comp')])
				skd_llc('--entry=' + name, sbc, '-o', shaders[-2])
				skd_llc('--es', '--entry=' + name, sbc, '-o', shaders[-1])

	yield from parts(check, ATOMIC_ENTRIES)
	yield 'glslangValidator', partial(glslang, shaders)


# DXIL is checked the same way, raw and optimized. Simdgroup operations lacking a DXIL instruction
# are lowered to other operations first. Since DXIL has no atomics on floats, those are refused.
@test
def atomics_dxil():
	def check(case, name):
		for opt in RAW_AND_OPT:
			sbc = compile(case, *opt, name='atomic')
			if name in ('floats', 'extremes'):
				expect.says(skd_llc, '--target=dxil', '--entry=' + name, sbc, '-o', NULL,
					error=r'the DXIL target does not have')
				continue
			dxil(work('atomic.%s.dxil' % name), '--entry=' + name, sbc)

	yield from parts(check, DXIL_SIMD_ENTRIES)


# Simdgroup ids and counts are DXIL operations from Shader Model 6.10 and are computed with a
# counter in workgroup memory before it.
@test
def dxil_simdgroup_ids():
	sbc = compile('simdgroup-ids', name='ids')
	for env, native in (('sm6.9', False), ('sm6.10', True)):
		dumped = dxc_dump(dxil(work('ids.%s.dxil' % env), '--env=' + env, '--entry=ids', sbc))
		if dumped:
			text = expect(dumped)
			(text.has if native else text.lacks)(r'dx\.op\.getGroupWaveIndex')
	expect.says(skd_llc, '--target=dxil', '--env=sm7', '--entry=ids', sbc, '-o', NULL,
		error=r'there is no DXIL environment by that name')
	expect.fails(skd_llc, '--target=glsl', '--env=sm6.10', '--entry=ids', sbc, '-o', NULL,
		error=r'--env is not an option for the glsl target')


# A workgroup limit is written as entry property 24 of DXIL from Shader Model 6.10. More than the
# default 32 KB of workgroup memory is then allowed. No limit is written before 6.10.
@test
def dxil_workgroup_limit():
	sbc = compile('workgroup-limit', name='limit')
	expect(skd_dis(sbc, '-o', '-')).has(r'^fn @large\(.* workgroup_limit 65536 ')
	dumped = dxc_dump(dxil(work('limit.large.dxil'), '--env=sm6.10', '--entry=large', sbc))
	if dumped:
		expect(dumped).has(r'i32 24, i32 65536\}')
	out = work('limit.large.sm6.9.dxil')
	skd_llc('--target=dxil', '--env=sm6.9', '--entry=large', sbc, '-o', out)
	dumped = dxc_dump(out)
	if dumped:
		expect(dumped).lacks(r'i32 24, i32')
	expect.says(skd_llc, '--target=dxil', '--env=sm6.10', '--entry=flags', sbc, '-o', NULL,
		error=r'workgroup memory is 256 bytes in the DXIL layout and larger than the limit of 64')


# AIR is checked the same way on Metal 3.2, the first release with fences to order atomics, and on
# Metal 4.0, where texture atomics require an offset. Where llvm-dis and llvm-as are found, every
# module is read back and verified with LLVM. Metal has atomics on floats only in device memory and
# atomics on 64-bit integers only as minimums and maximums that return nothing.
@test
def atomics_air():
	def check(case, name):
		for opt in RAW_AND_OPT:
			sbc = compile(case, *opt, name='atomic')
			for env in ('macos15', 'macos26'):
				if name in ('floats', 'extremes', 'wide'):
					expect.says(skd_llc, '--target=air', '--env=' + env, '--entry=' + name, sbc, '-o',
						NULL, error=r'the AIR target does not have')
					continue
				out = work('atomic.%s.%s.metallib' % (env, name))
				skd_llc('--target=air', '--env=' + env, '--entry=' + name, sbc, '-o', out)
				expect(metallib('dump', out)).lacks(r'WRONG')
				if llvm():
					metallib('extract', out, work('air') / env)
					llvm_check(work('air') / env / name)

	def refuse():
		sbc = compile('atomics', '--opt', name='atomic')
		expect.says(skd_llc, '--target=air', '--entry=counters', sbc, '-o', NULL,
			error=r'need Metal 3\.2')

	yield from parts(check, DXIL_SIMD_ENTRIES)
	yield 'atomics:counters', refuse


@test
def simdgroup_broadcast():
	ir = expect(opt_ir('simdgroup'))
	ir.has(r' = simdbroadcast %r[0-9]*, \$5$')
	ir.lacks(r' = simdshuffle %r[0-9]*, \$')
	expect.says(skd_llc, '--target=spirv', '--env=vulkan1.0', '--entry=lanes', work('simdgroup.sbc'),
		'-o', NULL, error=r'simdgroup operations need SPIR-V 1\.3')


@test
def atomic_float_options():
	sbc = compile('atomics-float', '--opt', name='opt')
	for entry in ('floats', 'extremes'):
		expect.says(skd_llc, '--target=spirv', '--env=vulkan1.3', '--entry=' + entry, sbc, '-o', NULL,
			error=r"needs the option 'vk_shader_atomic_float")
		expect.says(skd_llc, '--entry=' + entry, sbc, '-o', NULL,
			error=r"needs the option 'gl_shader_atomic_float")
		expect.says(skd_llc, '--es', *GL_ATOMIC_OPTIONS, '--entry=' + entry, sbc, '-o', NULL,
			error=r'GLSL ES has no atomics on floats')


@test
def simdgroup_rotate():
	sbc = compile('simdgroup-rotate', '--opt', name='opt')
	expect(skd_llc('--entry=rotated', sbc, '-o', '-')).lacks(r'subgroupRotate\(')
	expect(skd_llc('--gl-shader-subgroup-rotate', '--entry=rotated', sbc, '-o', '-')).has(
		r'subgroupRotate\(')


# Separate textures and samplers are generated for Vulkan alone. Piping the module through skd-opt
# into skd-llc must give the same SPIR-V as compiling it directly.
@test
def vulkan_entries():
	def check(case, name):
		sbcs = {'raw': compile(case, name='raw'), 'opt': compile(case, '--opt', name='opt')}
		through = skd_llc('-', '--target=spirv', '--entry=' + name, '-o', '-', stdin=piped(case)).out
		for raw, sbc in sbcs.items():
			for env in VULKAN_ENVIRONMENTS:
				spirv(work('%s.%s.%s.spv' % (raw, name, env)), env, '--entry=' + name, sbc)
		expect.same(work('opt.%s.vulkan1.0.spv' % name).read_bytes(), through,
			'SPIR-V through the tools')
		skd_llc('--entry=' + name, sbcs['opt'], '-o', NULL, fails=True)
		skd_llc('--target=spirv', '--env=opengl4.5', '--entry=' + name, sbcs['opt'], '-o', NULL,
			fails=True)

	yield from parts(check, VULKAN_ENTRIES)


def descriptor_sets(disassembly):
	sets = {}
	bindings = {}
	for line in disassembly.splitlines():
		fields = line.split()
		if 'DescriptorSet' in line and len(fields) > 3:
			sets[fields[1]] = fields[3]
		elif 'Binding' in line and len(fields) > 3:
			bindings[fields[1]] = fields[3]
	return ','.join(sorted('%s %s' % (sets[k], bindings.get(k, '')) for k in sets))


# Every kind of resource is numbered from 0 and then collapsed into the descriptor sets of buffers,
# textures, and samplers by offsetting with the counts of the module.
@test
def spirv_bindings():
	if not found('spirv-dis'):
		return
	sbc = compile('spirv-bindings', name='bindings')
	for name, want in (('every', '0 0,0 1,0 2,0 3,1 0,1 1,1 2'), ('joined', '0 2,1 0,2 0')):
		skd_llc('--target=spirv', '--entry=' + name, sbc, '-o', work(name + '.spv'))
		expect.equal(descriptor_sets(spirv_dis(work(name + '.spv'))), want, 'the sets of ' + name)


# Buffers, textures, and samplers are numbered the same way in Metal. The sampler of a bound sampled
# texture is numbered after the samplers of the module.
@test
def air_bindings():
	if not found('llvm-dis'):
		return
	sbc = compile('spirv-bindings', name='bindings')
	for name, want in (('every', 'buffer 0,buffer 1,buffer 2,buffer 3,sampler 1,texture 0,texture 1,'
		'texture 2'), ('joined', 'buffer 2,sampler 0,texture 0')):
		module = air_module(work(name + '.metallib'), name, sbc)
		slots = re.findall(r'"air\.(buffer|texture|sampler)"[^}]*"air\.location_index", i32 ([0-9]*)',
			module)
		expect.equal(','.join(sorted('%s %s' % slot for slot in slots)), want, 'the slots of ' + name)


# Copies between buffers are a load and a store. From SPIR-V 1.4, a struct passed to a function is
# converted between layouts with one OpCopyLogical each way.
@test
def spirv_copies():
	if not found('spirv-dis'):
		return
	sbc = compile('spirv-copies', name='copies')
	module = expect(spirv_dis(spirv(work('copies.spv'), 'vulkan1.3', '--opt', sbc)))
	module.count(r'OpCopyLogical', 2)
	module.count(r'OpCompositeConstruct', 0)


# Handles read through std::nuri and handles passed to a function are the only ones decorated
# NonUniform.
@test
def bindless_nuri():
	if not found('spirv-dis'):
		return
	sbc = compile('bindless-nuri', name='nuri')
	expect(spirv_dis(spirv(work('nuri.spv'), 'vulkan1.3', sbc))).count(r'OpDecorate.*NonUniform', 4)


@test
def helper_lanes():
	if not found('spirv-dis'):
		return
	sbc = compile('context-samples', name='samples')
	for name, env, helpers, volatiles in (('shade', 'vulkan1.1', 0, 0), ('fade', 'vulkan1.1', 1, 0),
		('fade', 'vulkan1.3', 0, 1)):
		module = expect(spirv_dis(spirv(work('samples.spv'), env, '--entry=' + name, sbc)))
		module.count(r'OpIsHelperInvocationEXT', helpers)
		module.count(r'Decorate.*Volatile', volatiles)


# Values are interpolated at the center of a pixel, at the centroid, or at each sample. Each sample
# is shaded apart when a value interpolated at each sample is read. SampleRateShading is required for
# that in SPIR-V, an extension in GLSL ES, and SampleFrequency in the pipeline state of DXIL.
@test
def interpolate_sampling():
	sbc = compile('interpolate-sampling', name='sampling')
	expect(skd_llc('--target=glsl', '--entry=shade', sbc, '-o', '-')).has(
		r'^layout\(location = 5\) noperspective sample in vec2')
	for entry in ('project', 'shade'):
		expect(skd_llc('--es', '--entry=' + entry, sbc, '-o', '-')).has(
			r'^#extension GL_OES_shader_multisample_interpolation : require')
	if found('spirv-dis'):
		module = expect(spirv_dis(spirv(work('sampling.spv'), 'vulkan1.0', '--entry=shade', sbc)))
		module.has(r'OpCapability SampleRateShading')
		module.count(r'OpDecorate %\w+ Sample$', 2)
		module.count(r'OpDecorate %\w+ Centroid$', 2)
	dumped = dxc_dump(dxil(work('sampling.dxil'), '--entry=shade', sbc))
	if dumped:
		expect(dumped).has(r'^; SampleFrequency=1')
		expect(dumped).has(r'^; TEXCOORD +5 +noperspective sample')
	if llvm():
		air = expect(air_module(work('sampling.metallib'), 'shade', sbc))
		air.has(r'"user\(locn5\)", !"air.sample", !"air.no_perspective"')
		air.has(r'"user\(locn6\)", !"air.flat", !"air.arg_type_name"')


# Immediates are one block for the module. Vulkan has them as push constants and leaves the
# constant buffers where they are. Elsewhere the block is constant buffer 0 and the others follow it.
# Samplers in immediates are a module of their own, as OpenGL refuses them. Images in immediates
# are checked as SPIR-V only, since glslang cannot construct an image from a bindless handle.
@test
def immediate_block():
	sbc = compile('immediates', name='immediates')
	if found('spirv-dis'):
		shade = expect(spirv_dis(spirv(work('immediates.spv'), 'vulkan1.0', '--entry=shade', sbc)))
		shade.has(r'OpVariable %\w+ PushConstant')
		shade.has(r'OpMemberDecorate %\w+ 3 Offset 96')
		for env, binding in (('vulkan1.0', 0), ('opengl4.5', 1)):
			project = spirv(work('immediates.spv'), env, '--entry=project', sbc)
			expect(spirv_dis(project)).has(r'OpDecorate %%\w+ Binding %d' % binding)
	shade = expect(skd_llc('--target=glsl', '--entry=shade', sbc, '-o', '-'))
	shade.has(r'^layout\(std140, binding = 0\) uniform Immediates \{')
	shade.has(r'^\tlayout\(offset = 80\) Light immediate_80;')
	expect(skd_llc('--target=glsl', '--entry=project', sbc, '-o', '-')).has(
		r'^layout\(std140, binding = 1\) uniform Constant_0')
	expect.fails(skd_llc, '--es', '--entry=shade', sbc, '-o', NULL,
		error=r'GLSL ES has no offsets in uniform blocks for immediates')
	dumped = dxc_dump(dxil(work('immediates.dxil'), '--entry=project', sbc))
	if dumped:
		expect(dumped).has(r'%Immediates\* undef, !"", i32 0, i32 0, i32 1, i32 136,')
		expect(dumped).has(r'%Constants0\* undef, !"", i32 0, i32 1, i32 1,')
	if llvm():
		air = expect(air_module(work('immediates.metallib'), 'project', sbc))
		air.has(r'"air.location_index", i32 0, i32 1, !"air.read", .*!"uchar", !"air.arg_name", '
			r'!"immediate0"')
		air.has(r'"air.location_index", i32 1, i32 1, .*!"air.arg_name", !"constant0"')
	for env in ('vulkan1.2', 'opengl4.5'):
		spirv(work('stamp.spv'), env, '--entry=stamp', sbc)
	samplers = compile('immediates-samplers', name='samplers')
	spirv(work('samplers.spv'), 'vulkan1.2', '--entry=blit', samplers)
	expect.fails(skd_llc, '--target=glsl', '--entry=blit', samplers, '-o', NULL,
		error=r'OpenGL has no separate samplers')


# bento.h shares a translation unit with whatever was included before it. It compiles after every
# standard header, and the Windows headers when MinGW is found, and every macro they define is still
# defined after it. macOS and the Windows CRT define the old SVID names in <math.h>, which glibc no
# longer does, so they are defined first as well.
STANDARD_HEADERS = '''
	assert complex ctype errno fenv float inttypes iso646 limits locale math setjmp signal stdalign
	stdarg stdatomic stdbool stddef stdint stdio stdlib stdnoreturn string tgmath threads time uchar
	wchar wctype dirent dlfcn fcntl pthread sched semaphore strings sys/mman sys/stat sys/time
	sys/types unistd
'''.split()
SVID_NAMES = ('DOMAIN', 'SING', 'OVERFLOW', 'UNDERFLOW', 'TLOSS', 'PLOSS')


@test
def host_headers():
	unified = work('unified') / 'bento.h'
	unified.parent.mkdir(parents=True, exist_ok=True)
	run([sys.executable, ROOT / 'tools' / 'unified.py', ROOT / 'src' / 'lib' / 'shokado',
		ROOT / 'src' / 'lib' / 'bento', unified])
	for compiler, extra in (('cc', []), ('x86_64-w64-mingw32-gcc', ['windows'])):
		if not found(compiler):
			continue
		line = '#if __has_include(<{0}.h>)\n#include <{0}.h>\n#endif\n'
		headers = ''.join(line.format(header) for header in STANDARD_HEADERS + extra)
		headers += ''.join('#ifndef %s\n#define %s 1\n#endif\n' % (name, name) for name in SVID_NAMES)
		flags = [compiler, '-std=gnu11', '-D_GNU_SOURCE', '-I', unified.parent, '-x', 'c', '-']
		listed = run(flags[:-3] + ['-dM', '-E', '-x', 'c', '-'], stdin=headers.encode()).text
		names = [entry.split()[1].split('(')[0] for entry in listed.splitlines()]
		checks = ''.join('#ifndef %s\n#error %s\n#endif\n' % (name, name) for name in names)
		source = headers + '#define BENTO_IMPLEMENTATION\n#include "bento.h"\n' + checks
		run(flags[:-3] + ['-fsyntax-only', '-Werror'] + flags[-3:], stdin=source.encode())


# Buffers use the layout of the struct type. OpenGL has std140 constant buffers and std140 or std430
# storage buffers. Vulkan requires a device feature for other layouts. In DXIL, constant buffers are
# read by 16-byte rows.
@test
def layouts():
	sbc = compile('gen-layouts', name='layouts')
	skd_llc('--target=glsl', '--entry=std140', sbc, '-o', work('layouts.comp'))
	for entry in ('std430', 'scalar', 'across', 'bare', 'stored'):
		for target in (['--target=glsl'], ['--target=spirv', '--env=opengl4.5'],
			['--target=spirv', '--env=vulkan1.0']):
			expect.fails(skd_llc, *target, '--entry=' + entry, sbc, '-o', NULL,
				error=r'has no .* buffer for')
	for entry in ('std140', 'std430', 'scalar', 'across', 'bare', 'stored'):
		spirv(work('layouts.spv'), 'vulkan1.0', '--vk-scalar-block-layout', '--entry=' + entry, sbc,
			checks=['--scalar-block-layout'])
		skd_llc('--target=air', '--entry=' + entry, sbc, '-o', work('layouts.air'))
	for entry in ('std140', 'std430', 'scalar', 'bare', 'stored'):
		dxil(work('layouts.dxil'), '--entry=' + entry, sbc)
	skd_llc('--target=spirv', '--env=vulkan1.0', '--vk-uniform-buffer-standard-layout',
		'--entry=std430', sbc, '-o', work('layouts.spv'))
	expect.fails(skd_llc, '--target=dxil', '--entry=across', sbc, '-o', NULL,
		error=r"DXIL has no constant buffer for 'Across' with a field across a 16-byte row")


# OpenGL has only implicit bindless and no heaps.
@test
def opengl_heaps():
	sbc = compile('bindless-whole', name='whole')
	for target in (['--target=glsl'], ['--target=spirv', '--env=opengl4.5']):
		expect.fails(skd_llc, *target, '--entry=paint', sbc, '-o', NULL,
			error=r"OpenGL has no heap for 'Groups'")


# Entry points with up to SKD_SPIRV_OUTPUT_LIMIT outputs, position included, are generated for
# SPIR-V.
@test
def spirv_outputs():
	sbc = compile('spirv-outputs', name='outputs')
	spirv(work('outputs.spv'), 'vulkan1.3', '--entry=fits', sbc)
	expect.fails(skd_llc, '--target=spirv', '--entry=over', sbc, '-o', NULL,
		error=r"'over' has too many outputs \(17\)\. SPIR-V only allows a maximum of 16")


# Stored handles are generated for SPIR-V in every environment and for GLSL. Handles bound to an
# entry point cannot be stored. Combined image samplers are for Vulkan alone. A sampled texture
# joined in the shader has no combined handle to store. Samplers stored alone are refused for
# OpenGL and bindless textures for GLSL ES.
@test
def stored_handles():
	sbcs = {'raw': compile('spirv-bindless', name='raw'),
		'opt': compile('spirv-bindless', '--opt', name='opt')}
	for raw, sbc in sbcs.items():
		for env in SPIRV_ENVIRONMENTS:
			spirv(work('bindless.%s.%s.spv' % (raw, env)), env, '--entry=shade', sbc)
		for mode in ((), ('--vk-combined-image-samplers',)):
			for entry in ('shade', 'fetch', 'join'):
				if mode and entry == 'join':
					continue
				spirv(work('bindless.%s.%s.spv' % (raw, entry)), 'vulkan1.2', *mode,
					'--entry=' + entry, sbc)
		skd_llc('--entry=shade', sbc, '-o', work('bindless.%s.frag' % raw))
		for target in ('glsl', 'spirv'):
			skd_llc('--target=' + target, '--entry=bound', sbc, '-o', NULL, fails=True)
	opt = sbcs['opt']
	skd_llc('--target=spirv', '--vk-combined-image-samplers', '--entry=join', opt, '-o', NULL,
		fails=True)
	skd_llc('--target=spirv', '--env=opengl4.5', '--vk-combined-image-samplers', '--entry=shade',
		opt, '-o', NULL, fails=True)
	skd_llc('--target=spirv', '--env=opengl4.5', '--entry=join', opt, '-o', NULL, fails=True)
	expect.fails(skd_llc, '--es', '--entry=fetch', opt, '-o', NULL,
		error=r'GLSL ES has no bindless textures')


# OpSRem is only written for Vulkan with maintenance8. For OpenGL, --vk-maintenance8 is refused.
@test
def signed_remainders():
	sbc = compile('lower-rem', '--opt', name='rem')
	skd_llc('--target=spirv', '--env=opengl4.5', '--vk-maintenance8', '--entry=rems', sbc, '-o', NULL,
		fails=True)
	if not found('spirv-dis'):
		return
	for env, flags, native in (('vulkan1.3', [], False), ('opengl4.5', [], False),
		('vulkan1.3', ['--vk-maintenance8'], True)):
		module = expect(spirv_dis(spirv(work('rem.spv'), env, *flags, '--entry=rems', sbc)))
		(module.has if native else module.lacks)(r'OpSRem')


# demote is emulated for OpenGL unless the driver is said to have it. Asking for it in Vulkan with
# --gl-demote-to-helper-invocation is an error.
@test
def demote():
	sbc = compile('lower-demote', '--opt', name='demote')
	skd_llc('--target=spirv', '--env=vulkan1.3', '--gl-demote-to-helper-invocation', '--entry=paint',
		sbc, '-o', NULL, fails=True)
	emulated = expect(skd_llc('--entry=paint', sbc, '-o', '-'))
	emulated.lacks(r'demote;')
	emulated.has(r'discard;')
	native = expect(skd_llc('--gl-demote-to-helper-invocation', '--entry=paint', sbc, '-o', '-'))
	native.has(r'demote;')
	native.has(r'GL_EXT_demote_to_helper_invocation')
	if not found('spirv-dis'):
		return
	for env, flags, wanted in (('opengl4.5', [], ()),
		('opengl4.5', ['--gl-demote-to-helper-invocation'], ('OpDemote',)),
		('vulkan1.3', [], ('OpDemote', 'OpTerminateInvocation'))):
		module = expect(spirv_dis(spirv(work('demote.spv'), env, *flags, '--entry=paint', sbc)))
		if not wanted:
			module.lacks(r'OpDemote')
		for name in wanted:
			module.has(name)


# With --vk-descriptor-heap from SPIR-V 1.2, heaps and stored handles are read straight from the
# descriptor heaps in Vulkan. Otherwise the descriptor arrays are indexed. Metal has no heaps yet.
@test
def heaps():
	def check(case):
		sbcs = {'raw': compile(case, name='raw'), 'opt': compile(case, '--opt', name='opt')}
		for raw, sbc in sbcs.items():
			for env in VULKAN_ENVIRONMENTS:
				for heap in ('', '--vk-descriptor-heap'):
					spirv(work('heap.%s.%s.%s%s.spv' % (case, raw, env, heap)), env,
						*([heap] if heap else []), sbc)
		if found('spirv-dis'):
			heap = 'heap.%s.opt.' % case
			expect(spirv_dis(work(heap + 'vulkan1.0--vk-descriptor-heap.spv'))).lacks('ResourceHeapEXT')
			expect(spirv_dis(work(heap + 'vulkan1.2.spv'))).lacks('ResourceHeapEXT')
			expect(spirv_dis(work(heap + 'vulkan1.2--vk-descriptor-heap.spv'))).has('ResourceHeapEXT')
		expect.fails(skd_llc, '--target=air', sbcs['opt'], '-o', NULL, error=r'Metal has no heap')

	for case in ('bindless-heap', 'bindless-mixed', 'bindless-whole', 'bindless-layered'):
		yield case, partial(check, case)


# Both heaps are read for a sampled texture joined from a heap texture and a heap sampler.
@test
def heap_samplers():
	sbc = compile('sampling', '--opt', name='opt')
	for env in VULKAN_ENVIRONMENTS:
		spirv(work('heaped.%s.spv' % env), env, '--vk-descriptor-heap', '--entry=heaped', sbc)
	if found('spirv-dis'):
		expect(spirv_dis(work('heaped.vulkan1.0.spv'))).lacks(r'SamplerHeapEXT')
		expect(spirv_dis(work('heaped.vulkan1.2.spv'))).has(r'SamplerHeapEXT')


# Promoting locals and splitting arguments leaves the allocas at the top of the body.
@test
def allocas_first():
	for opt in RAW_AND_OPT:
		skd_dis(compile('build-allocas', *opt, name='allocas'), '-o', NULL)


# Feature fields read through narrowed loads are still compile-time values.
@test
def narrowed_features():
	sbc = compile('optnarrow-features', '--opt', name='narrowed')
	both = expect(skd_llc('--target=glsl', '--feature=F.On=true', '--feature=F.Level=.High', sbc,
		'-o', '-'))
	both.has(r'\* 2\.0')
	both.has(r'\+ 1\.0')
	expect(skd_llc('--target=glsl', '--feature=F.On=false', '--feature=F.Level=.Mid', sbc, '-o',
		'-')).lacks(r'\* 2\.0|\+ 1\.0')


# Joins of textures and samplers that are bound, stored, or read from the heap pass the validators
# in every pairing. Vulkan is validated with descriptor indexing, combined image samplers, and
# descriptor heaps. The heap parts are left out for AIR. A join is never read as a combined image
# sampler.
@test
def joins():
	heaped = 'bound_heap stored_heap heap_bound heap_stored heap_heap'.split()

	def check(compiled, entry):
		sbc = compiled()
		for env in ('vulkan1.0', 'vulkan1.3'):
			for mode in ((), ('--vk-combined-image-samplers',), ('--vk-descriptor-heap',)):
				out = work('joins.%s.%s%s.spv' % (entry, env, ''.join(mode)))
				spirv(out, env, *mode, '--entry=' + entry, sbc)
				if mode == ('--vk-combined-image-samplers',) and found('spirv-dis'):
					expect(spirv_dis(out)).lacks(r'Binding 3')
		dxil(work('joins.%s.dxil' % entry), '--entry=' + entry, sbc)
		if entry not in heaped:
			out = work('joins.%s.metallib' % entry)
			skd_llc('--target=air', '--entry=' + entry, sbc, '-o', out)
			expect(metallib('dump', out)).lacks(r'WRONG')

	for opt in RAW_AND_OPT:
		compiled = cache(partial(compile, 'bindless-joins', *opt, name='joins'))
		for entry in 'bound_bound bound_stored stored_bound stored_stored'.split() + heaped:
			yield ('opt ' if opt else 'raw ') + entry, partial(check, compiled, entry)


# Integer dot products are native from SPIR-V 1.6 in Vulkan and lowered everywhere else.
@test
def integer_dots():
	sbc = compile('lower-idot', name='raw')
	for env in SPIRV_ENVIRONMENTS:
		spirv(work('idot.%s.spv' % env), env, sbc)
	if found('spirv-dis'):
		expect(spirv_dis(work('idot.vulkan1.3.spv'))).has(r'OpSDot')
		expect(spirv_dis(work('idot.vulkan1.2.spv'))).lacks(r'OpSDot')


# isfinite and isnormal are lowered to separate NaN and infinity tests. Tests ruled out by the math
# flags are removed by the optimizer.
@test
def classify():
	raw = expect(skd_llc('--entry=tests', compile('lower-classify', name='raw'), '-o', '-'))
	opt = expect(skd_llc('--entry=tests', compile('lower-classify', '--opt', name='opt'), '-o', '-'))
	raw.count(r'= isnan\(', 4)
	raw.count(r'= isinf\(', 8)
	opt.count(r'= isnan\(', 2)


@test
def es_base_vertex():
	sbc = compile('builtin-outputs', name='outputs')
	expect.says(skd_llc, '--es', '--entry=layered', sbc, '-o', NULL,
		error=r'GLSL ES has no base vertex or base instance')


# AIR libraries compiled directly and piped through the tools must be identical. Every hash is
# checked with metallib.py. When llvm-dis and llvm-as are installed, the raw and optimized modules
# are also read back and verified with LLVM.
@test
def air_entries():
	def check(case, name):
		raw = work('raw.%s.metallib' % name)
		opt = work('%s.metallib' % name)
		skd_llc('--target=air', '--entry=' + name, compile(case, name='raw'), '-o', raw)
		skd_llc('--target=air', '--entry=' + name, compile(case, '--opt', name='opt'), '-o', opt)
		through = skd_llc('-', '--target=air', '--entry=' + name, '-o', '-', stdin=piped(case)).out
		expect.same(opt.read_bytes(), through, 'AIR through the tools')
		expect(metallib('dump', opt)).lacks(r'WRONG')
		if llvm():
			metallib('extract', raw, work('air') / 'raw')
			metallib('extract', opt, work('air'))
			llvm_check(work('air') / 'raw' / name)
			llvm_check(work('air') / name)

	yield from parts(check, AIR_ENTRIES)


# Every AIR entry point outside DXIL_MISSING is generated as raw and optimized DXIL too and must
# pass dxv when it is found.
@test
def dxil_entries():
	def check(case, name):
		dxil(work('raw.%s.dxil' % name), '--entry=' + name, compile(case, name='raw'))
		dxil(work('%s.dxil' % name), '--entry=' + name, compile(case, '--opt', name='opt'))

	def refuse():
		sbc = compile('air-kernel', '--opt', name='kernel')
		skd_llc('--target=dxil', '--entry=mats', sbc, '-o', NULL, fails=True)

	generated = [item for item in AIR_ENTRIES if not {*item, ':'.join(item)} & DXIL_MISSING]
	yield from parts(check, generated)
	yield 'air-kernel:mats', refuse


# In DXIL, clip and cull distances are written in separate rows, raw and optimized. Metal has no
# cull distances.
@test
def clip_distances():
	for opt in RAW_AND_OPT:
		sbc = compile('vertex-clip', *opt, name='clip')
		for name in ('cover', 'paint'):
			dxil(work('clip.%s.dxil' % name), '--entry=' + name, sbc)
		skd_llc('--target=air', '--entry=paint', sbc, '-o', work('clip.metallib'))
		expect.says(skd_llc, '--target=air', '--entry=cover', sbc, '-o', NULL,
			error=r"Metal has no 'cull_distance'")


# In DXIL, locations with gaps between them list only the indices used, raw and optimized.
@test
def dxil_gaps():
	for opt in RAW_AND_OPT:
		sbc = compile('dxil-gaps', *opt, name='gaps')
		for name in ('spaced', 'colored', 'split'):
			dxil(work('gaps.%s.dxil' % name), '--entry=' + name, sbc)


# In DXIL, bools in storage buffers are integers of the same width, raw and optimized.
@test
def dxil_bools():
	for opt in RAW_AND_OPT:
		sbc = compile('dxil-bools', *opt, name='bools')
		dxil(work('bools.dxil'), '--entry=bools', sbc)


# Matrices, arrays, tables, bools, and 16-bit and 64-bit lanes in constant buffers are laid out by
# the std140 rules in DXIL, raw and optimized.
@test
def dxil_constants():
	for opt in RAW_AND_OPT:
		sbc = compile('dxil-constants', *opt, name='constants')
		for name in ('constants', 'wide'):
			dxil(work('constants.%s.dxil' % name), '--entry=' + name, sbc)


# Images, textures, and stored handles are generated as DXIL too, raw and optimized. Stored handles
# are read from descriptor tables and heap structs from descriptor heaps. Storing or converting a
# handle bound to an entry point is refused.
@test
def dxil_images():
	def check(case, name):
		for opt in RAW_AND_OPT:
			dxil(work('images.%s.dxil' % name), '--entry=' + name, compile(case, *opt, name='images'))

	def refuse():
		sbc = compile('spirv-bindless', '--opt', name='images')
		skd_llc('--target=dxil', '--entry=bound', sbc, '-o', NULL, fails=True)

	yield from parts(check, DXIL_IMAGE_ENTRIES)
	yield 'spirv-bindless:bound', refuse


# Float instructions are given the fast-math flags of the block they are in. Strict and integer
# instructions have none.
@test
def air_fast_math():
	if not found('llvm-dis'):
		return
	sbc = compile('air-kernel', '--opt', name='opt')
	module = expect(air_module(work('fast.metallib'), 'fast', sbc))
	module.has(r'fdiv nnan nsz contract float')
	module.has(r'fmul reassoc ninf float')
	module.has(r'fmul float %[0-9]*, 3\.0')
	module.has(r'call float @air\.fma\.f32')
	module.lacks(r'add [a-z ]+ i32')


# The operating system of each Metal environment is written in the header and the triple. Unknown
# environments are refused.
@test
def air_environments():
	compiled = cache(partial(compile, 'air-stage', '--opt', name='stage'))

	def check(env, triple, code):
		out = work(env + '.metallib')
		skd_llc('--target=air', '--env=' + env, '--entry=project', compiled(), '-o', out)
		expect(metallib('dump', out)).has('os %s ' % code)
		if found('llvm-dis'):
			metallib('extract', out, work('air'))
			module = run(['llvm-dis', '-o', '-', work('air') / 'project.bc'])
			expect(module).has(re.escape('triple = "%s"' % triple))

	def refuse():
		skd_llc('--target=air', '--env=macos12', '--entry=project', compiled(), '-o',
			work('old.metallib'), fails=True)

	for env, triple, code in AIR_ENVIRONMENTS:
		yield env, partial(check, env, triple, code)
	yield 'macos12', refuse


def linked():
	lib = compile('lib', name='lib')
	bto_c('-i', WORK, '-o', work('linked.sbc'), source('linked'))
	return work('linked.sbc'), lib


# A shader is linked with lib.bento and std. The import must resolve and the program must generate.
# Functions called by exported templates must survive optimizing lib.bento first.
@test
def linked_program():
	shader, lib = linked()
	program = link('program', shader, lib)
	skd_llc('--entry=main', program, '-o', work('program.frag'))
	spirv(work('program.spv'), 'vulkan1.0', '--entry=main', program)
	program = link('program', shader, compile('lib', '--opt', name='lib'))
	skd_llc('--entry=main', program, '-o', work('program.frag'))


# Features linked from the module exporting them become one global each and have no value until the
# IR is instantiated with them.
@test
def linked_features():
	shading = compile('shading', name='shading')
	bto_c('-i', WORK, '-o', work('features.sbc'), source('features'))
	program = link('program', work('features.sbc'), shading)
	expect(skd_dis(program, '-o', '-')).count(r'^global @shading::Lighting', 1)
	expect.fails(skd_llc, '--target=spirv', program, '-o', NULL,
		error=r"'Quality' has no value until the IR is instantiated with it")


# Compile-time reads of features in functions given resources are left in the clones of those
# functions until values are given to skd-llc. The same optimized code is expected for each set of
# values as for the source with the values written in place of the reads.
FEATURE_VALUES = (
	({'Q.Fast': 'true', 'Q.Shade == .Toon': 'true', 'Q.Taps as u32': '(3 as u32)'},
	 ('--feature=Q.Fast=true', '--feature=Q.Shade=.Toon', '--feature=Q.Taps=3')),
	({'Q.Fast': 'false', 'Q.Shade == .Toon': 'false', 'Q.Taps as u32': '(1 as u32)'},
	 ('--feature=Q.Fast=false', '--feature=Q.Shade=.Lambert', '--feature=Q.Taps=1')),
)


def renumbered(text):
	seen = {}
	return re.sub(rb'\br\d+\b', lambda m: seen.setdefault(m.group(0), b'r%d' % len(seen)), text)


@test
def feature_resources():
	sbc = compile('features-resources', name='resources')
	expect(skd_dis(sbc, '-o', '-')).has(r'if\.const')
	text = (HERE / source('features-resources')).read_text()
	for n, (written, given) in enumerate(FEATURE_VALUES):
		baked = text
		for read in sorted(written, key=len, reverse=True):
			baked = baked.replace(read, written[read])
		baked_sbc = work('resources.%d.sbc' % n)
		bto_c('-o', baked_sbc, write('resources.%d.bento' % n, baked))
		for entry, target in (('main', 'glsl'), ('main', 'spirv'), ('filtered', 'spirv')):
			flags = ('--target=' + target, '--opt', '--entry=' + entry)
			have = skd_llc(*flags, *given, sbc, '-o', '-').out
			want = skd_llc(*flags, baked_sbc, '-o', '-').out
			expect.same(renumbered(have), renumbered(want), '%s of %s for set %d' % (target, entry, n))
		for flags in RAW_AND_OPT:
			for entry in ('main', 'filtered'):
				dxil(work('resources.%d.%s.dxil' % (n, entry)), '--entry=' + entry, *flags, *given, sbc)
				skd_llc('--target=air', '--entry=' + entry, *flags, *given, sbc, '-o',
					work('resources.%d.%s.air' % (n, entry)))


# Compile-time reads of features stay in the module until values are given to skd-llc with
# --feature.
@test
def feature_values():
	sbc = compile('features-const', '--opt', name='features-const')
	expect(skd_dis(sbc, '-o', '-')).count(r'if\.const|loop\.const', 8)
	expect(skd_llc('--target=glsl', '--opt', '--feature=Lighting.Shadows=true',
		'--feature=Lighting.Passes=3', sbc, '-o', '-')).has(r'= 215\.5')
	expect(skd_llc('--target=glsl', '--opt', '--feature=Lighting.Shadows=false',
		'--feature=Lighting.Passes=1', sbc, '-o', '-')).has(r'= 2\.5')
	expect.fails(skd_llc, '--feature=Lighting.Shadows=true', '--feature=Lighting.Passes=9', sbc,
		'-o', NULL, error=r"expected a value of 'PassCount' for 'Lighting.Passes' but found 9")
	expect.fails(skd_llc, '--feature=Lighting.Shadows=true', '--feature=Lighting.Passes=abc', sbc,
		'-o', NULL, error=r"expected a value of 'PassCount' for 'Lighting.Passes' but found 'abc'")
	for steps in ('abc', '0x', '12z', '_', '0x_'):
		bto_c('--steps=' + steps, source('features-const'), '-o', NULL, fails=True)
	# Step budget is shared across const fn calls and charged for block copies.
	bto_c('--steps=5000', source('eval-steps'), '-o', NULL)
	expect.fails(bto_c, '--steps=500', source('eval-steps'), '-o', NULL,
		error=r'step limit reached')
	bto_c('--steps=5000', source('eval-churn'), '-o', NULL)
	expect.fails(bto_c, '--steps=500', source('eval-churn'), '-o', NULL,
		error=r'step limit reached')
	expect.fails(skd_llc, '--feature=Lighting.Shadows=true', sbc, '-o', NULL,
		error=r"'Lighting.Passes' is not given")
	expect.fails(skd_llc, '--feature=Lighting.Shadowz=true', '--feature=Lighting.Passes=3', sbc,
		'-o', NULL, error=r"'Lighting' has no field 'Shadowz'")
	expect.fails(skd_llc, '--feature=Lighting.Passes=3', '--feature=Lighting.Passes=1', sbc,
		'-o', NULL, error=r"'Lighting.Passes' already supplied a value")
	expect.fails(skd_llc, '--feature=Shading.Toon=true', sbc, '-o', NULL,
		error=r"undeclared feature 'Shading'")


# Calls of const fns compiled against an older module must be compile errors, never misreads.
@test
def stale_const_fn():
	compile('consts', name='consts')
	bto_c('-i', WORK, '-o', work('chain.sbc'), source('chain'))
	older = Path(source('consts')).read_text()
	older = older.replace('doubled(n: u32) -> u32', 'doubled(n: i32) -> i32')
	older = older.replace('high: u32,', 'top: u32,')
	bto_c('-o', work('consts.sbc'), write('consts.bento', older))
	stale = expect(bto_c('-i', WORK, '-o', NULL, source('semacheck-const-import'), fails=True))
	stale.has(r"error: 'consts' doesn't export 'doubled' as")
	stale.has(r"error: 'consts' doesn't export 'spread' as")
	stale.has(r"error: 'consts::Pair' is defined differently by two modules")


# Linking must fail for a struct defined differently by an importer and by the module exporting it.
@test
def stale_struct():
	shader, _ = linked()
	lib = Path(source('lib')).read_text().replace('direction', 'towards')
	bto_c('-o', work('stale.sbc'), write('lib.bento', lib))
	expect.fails(skd_link, '-o', NULL, shader, work('stale.sbc'), STD,
		error=r"'lib::Light' is defined differently by two modules")


@test
def refused_targets():
	sbc = compile('test', '--opt')
	skd_llc('--es', '--entry=gather', sbc, '-o', NULL, fails=True)
	skd_llc('--spirv=1.3', '--entry=tint', sbc, '-o', NULL, fails=True)
	skd_llc('--es', '--target=spirv', '--entry=tint', sbc, '-o', NULL, fails=True)
	for result, pattern in (
		(skd_llc('--math-flags=nosignedzeros', sbc, '-o', NULL, fails=True),
			r"^--math-flags: unknown flag 'nosignedzeros' \(.*nosignedzero.*\)$"),
		(bto_c('--math-flags=nonans,nosignedzeros', '-o', NULL, source('test'), fails=True),
			r"^--math-flags: unknown flag 'nosignedzeros' \(.*nosignedzero.*\)$"),
		(skd_llc('--target=bogus', sbc, '-o', NULL, fails=True),
			r"^--target: unknown value 'bogus' \(glsl, bto, spirv, air, dxil, null\)$"),
		(bto_c('--gen=bogus', '-o', NULL, source('test'), fails=True),
			r"^--gen: unknown value 'bogus' \(glsl, bto, spirv, air, dxil, null\)$"),
		(skd_llc('--spirv=1.9', '--target=spirv', sbc, '-o', NULL, fails=True),
			r"^--spirv: unknown value '1\.9' \(1\.0, 1\.1, 1\.2, 1\.3, 1\.4, 1\.5, 1\.6\)$"),
		(skd_llc('--feature=bad', sbc, '-o', NULL, fails=True),
			r"^--feature: expected NAME\.FIELD=VALUE, not 'bad'$"),
		(bto_c('--steps=0', '-o', NULL, source('test'), fails=True),
			r"^--steps: invalid value '0'$"),
		(bto_c('--memory=abc', '-o', NULL, source('test'), fails=True),
			r"^--memory: invalid value 'abc'$"),
		(skd_llc('--bogus', sbc, '-o', NULL, fails=True),
			r"^--bogus: unknown option$"),
		(skd_llc('--opt=1', sbc, '-o', NULL, fails=True),
			r"^--opt: does not take a value$"),
		(skd_llc('--target', sbc, '-o', NULL, fails=True),
			r"^--target: missing value$"),
		(skd_llc('--profile=', sbc, '-o', NULL, fails=True),
			r"^--profile: empty value$"),
	):
		bad = expect(result)
		bad.has(pattern)
		bad.lacks(r'^usage:')


# Builtins written as functions in std are generated for every target with std linked in.
@test
def linked_builtins():
	def check(case, name):
		for opt in RAW_AND_OPT:
			program = link('linked', compile(case, *opt, name='one'))
			shaders = [work(name + '.comp'), work('ext.%s.comp' % name)]
			skd_llc('--entry=' + name, program, '-o', shaders[0])
			skd_llc(*GL_OPTIONS, '--entry=' + name, program, '-o', shaders[1])
			if name != 'wide':
				shaders += [work('es.%s.comp' % name), work('es.ext.%s.comp' % name)]
				skd_llc('--es', '--entry=' + name, program, '-o', shaders[2])
				skd_llc('--es', *ES_OPTIONS, '--entry=' + name, program, '-o', shaders[3])
			glslang(shaders)
			for env in SPIRV_ENVIRONMENTS:
				options = GL_OPTIONS if env == 'opengl4.5' else VK_OPTIONS
				for extra in ([], options):
					spirv(work(name + '.spv'), env, *extra, '--entry=' + name, program,
						checks=['--allow-vulkan-32-bit-bitwise'] if extra else [])
			for env in ('macos13', 'macos14', 'macos26'):
				skd_llc('--target=air', '--env=' + env, '--entry=' + name, program, '-o',
					work(name + '.metallib'))
			skd_llc('--target=dxil', '--entry=' + name, program, '-o', work(name + '.dxil'))

	yield from parts(check, LINKED_ENTRIES)


@test
def es_reals():
	program = link('linked', compile('lower-reals', '--opt', name='one'))
	es = expect(skd_llc('--es', '--entry=reals', program, '-o', '-'))
	es.has(r'^#extension GL_OES_gpu_shader5 : require')
	es.has(r'precise ')


@test
def width_extensions():
	wide = compile('lower-widths', name='wide')
	narrow = compile('lower-narrow', name='narrow')
	shaders = []
	for name, sbc, entry, flags, want in (
		('int64.comp', wide, 'wide', ('--gl-arb-gpu-shader-int64',),
			r'^#extension GL_ARB_gpu_shader_int64 : require'),
		('nv5.comp', wide, 'narrow', ('--gl-nv-gpu-shader5',),
			r'^#extension GL_NV_gpu_shader5 : require'),
		('amd16.comp', narrow, 'narrow',
			('--gl-amd-gpu-shader-int16', '--gl-amd-gpu-shader-half-float',
				'--gl-shader-trinary-minmax'),
			r'^#extension GL_AMD_gpu_shader_int16 : require'),
	):
		out = work(name)
		skd_llc('--target=glsl', '--entry=' + entry, *flags, sbc, '-o', out)
		text = expect(Path(out).read_text())
		text.has(want)
		text.lacks(r'GL_EXT_shader_explicit_arithmetic_types')
		if name == 'amd16.comp':
			text.has(r'^#extension GL_AMD_gpu_shader_half_float : require')
			text.has(r'\bmin3\(')
		shaders.append(out)
	glslang(shaders)
	if found('spirv-val') and found('spirv-dis'):
		for entry in ('wide', 'narrow'):
			out = spirv(work(entry + '.fn2.spv'), 'vulkan1.3', '--vk-shader-integer-functions2',
				'--entry=' + entry, wide)
			dis = expect(spirv_dis(out))
			dis.has(r'OpUCountLeadingZerosINTEL')
			dis.has(r'OpUCountTrailingZerosINTEL')
			dis.lacks(r'Find[ISU][ML]sb')


@test
def spirv_replicated():
	if not found('spirv-val') or not found('spirv-dis'):
		return
	sbc = compile('spirv-replicated', '--opt', name='rep')
	out = spirv(work('replicated.spv'), 'vulkan1.3', '--vk-shader-replicated-composites',
		'--entry=main', sbc)
	dis = expect(spirv_dis(out))
	dis.has(r'OpCapability ReplicatedCompositesEXT')
	dis.has(r'OpExtension "SPV_EXT_replicated_composites"')
	dis.has(r'OpConstantNull %_arr_float_uint_70000')
	dis.has(r'OpConstantCompositeReplicateEXT %_arr_float_uint_70000')
	dis.has(r'OpCompositeConstructReplicateEXT')
	plain = spirv(work('nulls.spv'), 'vulkan1.3', '--entry=nulls', sbc)
	plain_dis = expect(spirv_dis(plain))
	plain_dis.has(r'OpConstantNull %_arr_float_uint_70000')
	plain_dis.lacks(r'ReplicatedCompositesEXT')
	packed = spirv(work('packed.spv'), 'vulkan1.3', '--vk-shader-constant-data',
		'--entry=packed', sbc)
	packed_dis = expect(spirv_dis(packed))
	packed_dis.has(r'OpCapability ConstantDataKHR')
	packed_dis.has(r'OpExtension "SPV_KHR_constant_data"')
	packed_dis.count(r'OpConstantDataKHR ', 4)
	packed_dis.lacks(r'OpConstantComposite ')


@test
def invariant():
	for opt in RAW_AND_OPT:
		sbc = compile('invariant', *opt, name='opt' if opt else 'raw')
		ir = expect(skd_dis(sbc, '-o', '-'))
		ir.has(r'builtin position invariant')
		ir.has(r'builtin clip_distance invariant')
		ir.has(r'location 0 invariant')
		ir.has(r'location 1 Flat invariant')
		ir.lacks(r'location 2 .*invariant')

		glsl = expect(skd_llc('--target=glsl', '--entry=project', sbc, '-o', '-'))
		glsl.has(r'^invariant gl_Position;$')
		glsl.has(r'^invariant out float gl_ClipDistance\[2\];$')
		glsl.has(r'^layout\(location = 0\) invariant out vec2 out_0;$')
		glsl.has(r'^layout\(location = 1\) invariant flat out int out_1;$')
		glsl.has(r'^layout\(location = 2\) out vec2 out_2;$')
		glsl.has(r'\bprecise ')
		path = work('invariant.vert')
		skd_llc('--target=glsl', '--entry=project', sbc, '-o', path)
		glslang([path])

		for env in ('vulkan1.0', 'vulkan1.3', 'opengl4.5'):
			spv = spirv(work('invariant.%s.spv' % env), env, '--entry=project', sbc)
			if found('spirv-dis'):
				dis = expect(run(['spirv-dis', spv]))
				dis.has(r'OpMemberDecorate %\S+ 0 Invariant')
				dis.has(r'OpMemberDecorate %\S+ 1 Invariant')
				dis.count(r'OpDecorate %\S+ Invariant', 2)

		if found('llvm-dis'):
			air = expect(air_module(work('invariant.metallib'), 'project', sbc))
			air.has(r'!"air\.position", !"air\.invariant"')
			air.lacks(r'!"air\.vertex_output", [^}]*!"air\.invariant"')
			air.has(r'fmul <4 x float>')
			air.has(r'fmul <2 x float>')
			if opt:
				air.has(r'call <2 x float> @air\.fma\.v2f32')
			else:
				air.has(r'fmul reassoc arcp contract <2 x float>')

		dx = dxil(work('invariant.dxil'), '--entry=project', sbc)
		dumped = dxc_dump(dx)
		if dumped:
			dx_ir = expect(dumped)
			dx_ir.has(r'fmul <4 x float>')
			dx_ir.has(r'fmul <2 x float>')
			if opt:
				dx_ir.has(r'dx\.op\.tertiary\.f32\(i32 46,')
			else:
				dx_ir.has(r'fmul arcp <2 x float>')


@test
def image_formats():
	sbc = compile('image-formats', '--opt', name='image-formats')
	ir = expect(skd_dis(sbc, '-o', '-'))
	ir.has(r'bound image 0 rgba16f')
	ir.has(r'bound image 3 r11f_g11f_b10f')
	ir.has(r'bound image 4 rgb10_a2\b')
	ir.has(r'bound image 5 rgb10_a2ui')

	shaders = []
	core_glsl = skd_llc('--target=glsl', '--entry=core', sbc, '-o', '-').text
	expect(core_glsl).lacks(r'GL_EXT_shader_image_load_formatted')
	expect(core_glsl).has(r'layout\(binding = 0, rgba16f\) uniform readonly image2D image_0;')
	expect(core_glsl).has(r'layout\(binding = 1, rgba8\) uniform writeonly image2D image_1;')
	expect(core_glsl).has(r'layout\(binding = 5, r32f\) uniform image2D image_5;')
	expect(core_glsl).has(r'layout\(binding = 6, r32ui\) uniform uimage2D image_6;')
	shaders.append(write('image-formats.core.comp', core_glsl))

	core_es = skd_llc('--target=glsl', '--es', '--entry=core', sbc, '-o', '-').text
	expect(core_es).has(r'layout\(binding = 0, rgba16f\) uniform readonly highp image2D image_0;')
	expect(core_es).has(r'layout\(binding = 5, r32f\) uniform highp image2D image_5;')
	shaders.append(write('image-formats.core.es.comp', core_es))

	ext_glsl = skd_llc('--target=glsl', '--entry=extended', sbc, '-o', '-').text
	expect(ext_glsl).lacks(r'GL_EXT_shader_image_load_formatted')
	expect(ext_glsl).has(r'layout\(binding = 0, rg16f\)')
	expect(ext_glsl).has(r'layout\(binding = 1, r16\)')
	expect(ext_glsl).has(r'layout\(binding = 2, rgba16_snorm\)')
	expect(ext_glsl).has(r'layout\(binding = 3, r11f_g11f_b10f\)')
	expect(ext_glsl).has(r'layout\(binding = 4, rgb10_a2\)')
	expect(ext_glsl).has(r'layout\(binding = 5, rgb10_a2ui\)')
	expect(ext_glsl).has(r'layout\(binding = 6, rg16i\)')
	expect(ext_glsl).has(r'layout\(binding = 7, r8ui\)')
	shaders.append(write('image-formats.ext.comp', ext_glsl))

	unfmt_glsl = skd_llc('--target=glsl', '--entry=unformatted', sbc, '-o', '-').text
	expect(unfmt_glsl).has(r'#extension GL_EXT_shader_image_load_formatted : require')
	expect(unfmt_glsl).has(r'layout\(binding = 0\) uniform readonly image2D image_0;')
	expect(unfmt_glsl).has(r'layout\(binding = 1\) uniform writeonly image2D image_1;')
	shaders.append(write('image-formats.unfmt.comp', unfmt_glsl))
	glslang(shaders)

	# GLSL ES refusals for extended formats, unformatted reads, and non-r32 read-write images.
	expect(skd_llc('--target=glsl', '--es', '--entry=extended', sbc, fails=True).err).has(
		r"GLSL ES does not support image format 'rg16f'")
	expect(skd_llc('--target=glsl', '--es', '--entry=unformatted', sbc, fails=True).err).has(
		r'GLSL ES cannot read an image that has no format')
	expect(skd_llc('--target=glsl', '--es', '--entry=rw_rgba', sbc, fails=True).err).has(
		r"GLSL ES cannot read and write an image of format 'rgba16f'")

	# SPIR-V capabilities and image formats across Vulkan and OpenGL environments.
	for env in ('vulkan1.0', 'vulkan1.3', 'opengl4.5'):
		spv_core = spirv(work('fmt-core.%s.spv' % env), env, '--entry=core', sbc)
		spv_ext = spirv(work('fmt-ext.%s.spv' % env), env, '--entry=extended', sbc)
		spv_unfmt = spirv(work('fmt-unfmt.%s.spv' % env), env, '--entry=unformatted', sbc)
		if found('spirv-dis'):
			dis = expect(run(['spirv-dis', spv_core]))
			dis.lacks(r'OpCapability StorageImage(ExtendedFormats|ReadWithoutFormat|WriteWithoutFormat)')
			dis.has(r'OpTypeImage .* Rgba16f')
			dis.has(r'OpTypeImage .* R32ui')
			dis_ext = expect(run(['spirv-dis', spv_ext]))
			dis_ext.has(r'OpCapability StorageImageExtendedFormats')
			dis_ext.lacks(r'OpCapability StorageImage(Read|Write)WithoutFormat')
			dis_ext.has(r'OpTypeImage .* R11fG11fB10f')
			dis_ext.has(r'OpTypeImage .* Rgb10A2\b')
			dis_ext.has(r'OpTypeImage .* Rgb10a2ui')
			dis_unfmt = expect(run(['spirv-dis', spv_unfmt]))
			dis_unfmt.has(r'OpCapability StorageImageReadWithoutFormat')
			dis_unfmt.has(r'OpCapability StorageImageWriteWithoutFormat')
			dis_unfmt.lacks(r'OpCapability StorageImageExtendedFormats')

	# AIR and DXIL accept formatted and unformatted images, and all targets reject non-r32 atomics.
	for entry in ('core', 'extended', 'unformatted'):
		dxil(work('fmt-%s.dxil' % entry), '--entry=' + entry, sbc)
		skd_llc('--target=air', '--entry=' + entry, sbc, '-o', work('fmt-%s.metallib' % entry))
	for target in ('glsl', 'spirv', 'air', 'dxil'):
		expect(skd_llc('--target=' + target, '--entry=bad_atomic', sbc, fails=True).err).has(
			r"image atomics cannot use format 'rgba32ui'")


# Check every nesting limit in the compiler and the language server. Release builds run on the 2 MiB
# of stack SECURITY.md asks for.
@test
def depth():
	stack = ['--stack=2048'] if RELEASE else []
	run([sys.executable, ROOT / 'tools' / 'depth.py', tool('bto-c'), work('depth.bento'), *stack,
		'--lsp=%s' % tool('bto-lsp')])


# Running on the GPU. Values read back by each API are compared by bento-test.

def compute(case, *args, expect):
	bento_test('--compute', *args, source(case), '--expect', *[str(value) for value in expect])


def graphics(case, *args):
	bento_test('--graphics', *args, source(case))


def repeat(text, times):
	return values(text) * times


def atomic_value(lane):
	cell = lane % 16
	table = {0: 64, 13: 64, 1: 1, 2: lane, 3: 100 + lane, 4: 5, 5: 10, 6: 63, 15: 63, 7: 42, 8: 32,
		9: 65535, 10: 192, 11: 872, 12: (63 - lane) * 3, 14: 8}
	return table[cell]


def float_atomic_value(lane):
	table = {0: '32', 1: '%d.%d' % (lane * 3 // 2, lane % 2 * 5), 2: '2.5', 3: '16', 4: '128',
		5: '2016', 6: '5', 7: '0'}
	return table[lane % 8]


ATOMICS = [atomic_value(i % 64) for i in range(128)]
FLOAT_ATOMICS = [float_atomic_value(i % 64) for i in range(128)]
SIMDGROUP = repeat('1 1 1 4 1 7 1 1 255 1 1 1 30 20 1 1', 8)
IDS = repeat('1', 64)
ROTATE = repeat('1 1 1 7', 32)
DATA = [3 * i + 1 for i in range(64)] + [3 * i for i in range(64)] + [3] * 64
WIDE_ATOMICS = repeat('1 1 1 1', 16)
LOWERED = repeat('1 1 1 1 1 1 1 1 1 67 96 1 1 1 1 1', 8)
INTEGERS = values('''
	16777088 15 10033945 0 384 16776960 10033945 16776960 16776575 128 14657207 16776961 16776575 17 0
	16776961 16777088 128 128 128 16776960 16776960 16776960 16776960 16776575 16776976 14657207 2
	16776575 17 2120116 16776961 192 7 13405452 0 192 135 13405580 128 192 8 13405452 0 192 136
	13405580 128 255 200 16722261 16776960 255 71 12290808 0 255 199 989625 16776968 260 70 12225526
	128 16646399 16776975 9728515 16776960 16646399 16777215 9728701 16777215 16646394 16776976
	9663259 16777088 16646394 16777184 9663393 16777087 16646394 16777104 9663261 16777088 16646394
	16777104 9663261 16777088 23 2 12 32 1 31 20 1 16777214 9 8797554 16776960 4194304 16776961
	6110054 128 1 0 8 0 22 1 0 31 8 4 1 0 32 12 12 32 16776959 72 96350 16776960 16384 16777024
	7232819 1 5 144 14465638 128 5 16777088 12345678 1 16777087 16777088 16711935 1 16777087
	16776960 14465638 16776960 512 16776960 12345678 16776960 512 144 16711935 128 327680 16777215
	16750744 257 327680 16777184 16750844 510 393215 65330 16711785 506 360447 16744270 8355917
	8388992 3952 4186 937 4202 1392 1370 681 1386 3 16760976 16699481 16777088 515 20335 5976 127
	16677 6635 4023543 22392 384 143 10033945 128 16776575 17 14657079 16776961 16646144 16777031
	7035732 0 16646144 16777160 3143929 16776960 16719999 65392 12364174 16711904 16776967 0 16777205
	16776960 504 0 266 511 9 0 3 0 30 30 23 16776960 2 31 23 31 16777087 16777103 12345678 1
''')
REALS = values('''
	0.3100000023841858 0 1 0.7300000190734863 10401901 12582720 4194239 3858806 1 1 129 1
	0.3100000023841858 -1.5 -0.125 -2 1.100000023841858 2 8 0.8600000143051147 0.5600000023841858
	0.44999998807907104 3 0.7300000190734863 8 10 11 9 1610 1221 2471 1869 3631 100000 750 7244 827
	1000 0 750 562 0 -1000 -661 404 158 -364 -839 531 909 -125 758 847 -416 992 652 1635770 15727746
	2097996 901739 8681693 7863872 10420646 10935564 7274 4064 51231 1751 6145371 3997644 15138867
	61202 34213 146080 73343 116246 48454 -117926 -109980 109002 54608 93825 323 98571 148 1785 552
	869 13558 48640 16896 14807 0.00157928466796875 0.09478759765625 6.109476089477539e-05 1.875
	935745 425959 6746137 15166779 1871747 786380 13369395 56182 11413481 16744574 32527 1334558
	6049747 16711935 65535 2669117 74016 -58898 -109921 99764 36863 181490 55255 89804 11022 -16168
	-30000 29727 5511 31917 15000 24864 8074446 48704 17072 14760429 6 95 0 7125 1194 300 3178 1792
	1065 2214 -42 867 -1065 -2214 42 -867 1571 1571 -1571 1571 305 -1195 1818 677 1373 916 2887 1763
	93 -485 1472 223
''')
NARROW = values('''
	65535 65535 65535 65535 64768 0 0 65534 65535 65535 65535 65535 64768 65519 22858 65534
	32896 32775 36339 32768 32896 32776 36339 32768 510 15 18156 0 515 14 18411 0
	5 65519 29519 65535 8 1 7 16 255 2048 29318 65535 6 0 0 15
	0 0 0 16 65280 8 20065 65535 5 16 255 0 65280 65535 47768 65535
	512 65535 24910 1 256 15 7142 0 -768 17 32767 -2 -32768 -17 -32768 -1
	768 17 42678 2 128 7 3571 0 128 8 3571 0 -2 -1 -6754 -1
	3 -2 -6499 -1 5 -17 29519 -1 8 1 7 16 255 2048 29318 -1
	6 0 0 15 0 0 0 16 -256 8 20065 -1 -256 -1 -17768 -1
	512 16 24910 1 5 -1 255 0 9 -12 269 -3
''')
LOGIC = repeat('6 14', 2) + repeat('4 11', 30)
COLUMNS = values('''
	2819.25 2729.875 3116.5 3979.125 5317.75 7132.375 9423 12189.625 15432.25 19150.875 23345.5
	28016.125 33162.75 38785.375 44884 51458.625 58509.25 66035.875 74038.5 82517.125 91471.75
	100902.375 110809 121191.625 132050.25 143384.875 155195.5 167482.125 180244.75 193483.375
	207198 221388.625 236055.25 251197.875 266816.5 282911.125 299481.75 316528.375 334051
	352049.625 370524.25 389474.875 408901.5 428804.125 449182.75 470037.375 491368 513174.625
	535457.25 558215.875 581450.5 605161.125 629347.75 654010.375 679149 704763.625 730854.25
	757420.875 784463.5 811982.125 839976.75 868447.375 897394 926816.625
''')
DXIL_BOOLS = repeat('96 69 8 49 2 3 162 131', 8)
BOOLS = repeat('40 14 40 30 98 71 114 71', 8)
BITFIELDS = values('188 84 61455 22136 242 92 120 0 1 376 85')
WIDTHS = values('''
	-1 0 32 63 -1 0 32 63 -1 -1 0 62 3164 633264 643200 15 7 7 3 3 3 15 7 7
''')
BYTES = values('''
	0 255 230 255 0 0 0 254 5 255 255 255 0 239 74 254
	0 135 115 128 0 136 115 128 0 15 46 0 5 14 45 0
	5 239 79 255 0 1 4 8 0 8 114 255 8 0 0 7
	0 0 0 8 0 8 78 255 0 16 78 0 5 255 255 255
	0 255 152 1 0 15 -26 0 0 17 127 -2 5 -17 -128 -1
	0 17 182 2 0 7 -13 0 0 8 -13 0 0 -1 -32 -1
	5 -2 -33 -1 5 -17 79 -1 0 1 4 8 0 8 114 -1
	8 0 0 7 0 0 0 8 0 8 78 -1 0 -1 -104 -1
	5 16 78 1 0 -1 -1 0 9 -12 269 -3
''')


@gpu
def gradient():
	graphics('gradient')


@gpu
def raymarch():
	graphics('raymarch')


@gpu
def sampling_implicit():
	graphics('lower-sampling-implicit')


@gpu
def compare_implicit():
	graphics('lower-sampling-compare-implicit')


@gpu
def vertex_bases():
	graphics('vertex-bases', '--first', '4')


@gpu
def vertex_clip():
	graphics('vertex-clip')


@gpu
def context_data():
	compute('context-data', expect=DATA)


@gpu
def queries():
	compute('lower-queries', expect=values('''
		8 8 4 4 1 1 4 8 8 2 2 4 8 8 3 4 4 3 8 8 2 2 4 4 8 8 4 4 4 4 8 8 2 1 1 2 8 8 4 4
	'''))


@gpu
def kernel():
	compute('air-kernel', expect=range(0, 20, 2))


@gpu
def calls():
	compute('dxil-calls', expect=range(122, 3153, 202))


@gpu
def sampling():
	compute('lower-sampling', expect=values('''
		0 0 0 1 0 0 1 1 0 0 3 1 0 1 1 0 1 1 0 0 1 1 0 1 0 0 1 1 0 1 1 1 0 0 2 1 2 2 1 1 0 1 0 2 1 2 1 2
		2 1 0 1 1 0 1 1 0 0 3 1 2 3 3 2 2 2 1 1 3 2 0 1 1 0 1 1 1 1 1 1 0 0 2 1 3 3 2 2 1 2 1 3 4 2 1 3
		4 2 0 1 2 1 1 1 0 0 3 1 4 5 5 4 3 3 2 2 5 3 0 1 2 1 1 1 2 2 1 1 1 0 2 1 4 4 3 3 2 3 2 4 7 2 1 4
		6 3 0 1 3 1 1 1 0 0 3 1 6 7 7 6 4 4 3 3 7 4 0 1 3 1 1 1 3 2 1 1 1 0 2 1 5 5 4 4 3 4 3 5 10 2 1 5
	'''))


@gpu
def sampling_shapes():
	compute('lower-sampling-shapes', expect=values('''
		3 5 0 1 1 2 1 1 3 5 0 7 2 3 3 2 0 5 0 1 6 6 5 5
		1 2 0 2 0 1 1 2 1 2 0 8 1 2 2 1 1 5 0 2 6 6 5 5
		5 1 0 3 2 0 1 3 5 1 0 9 4 5 5 4 2 5 0 3 6 6 5 5
		1 2 0 4 0 1 1 4 1 2 0 10 0 1 1 0 3 5 0 4 6 6 5 5
		5 1 0 5 2 0 1 5 5 1 0 11 4 5 5 4 4 5 0 1 6 6 5 5
		4 6 0 6 2 3 1 6 4 6 0 12 4 5 5 4 5 5 0 2 6 6 5 5
	'''))


@gpu
def sampling_compare():
	compute('lower-sampling-compare', expect=values('''
		56 49 42 35 28 21 14 7 88 88 81 81 74 74 67 67 49 42 35 28 21 14 7 7 136 136 136 136 129 129
		129 129 56 48 41 34 27 20 13 6 56 57 50 43 36 29 22 15 58 59 52 45 38 31 23 15 40 32 25 18
		11 4 5 6 43 529 1037 1553 2061 2612 13 2586 42 529 1036 1544 2060 2612 12 2577 56 561 1066
		1571 28 533 1038 1543 3153 3656 4162 4680 5186 5722 3138 5705 57 570 1075 1580 37 542 1047
		1551 56 49 42 35 28 21 14 7
	'''))


@gpu
def methods():
	compute('build-methods', expect=[6 * i + 2.5 for i in range(16)])


@gpu
def generic_structs():
	compute('build-generic-structs', expect=values('18 6 4.5 13'))


@gpu
def const_if():
	compute('build-const-if', expect=values('10 4 4 9 6 2'))


@gpu
def function_values():
	compute('build-function-values', expect=values('16 16 3 14 12 16 11 9.5 14 40 35 24 10 10'))


@gpu
def value_generics():
	compute('build-value-generics', expect=values('5 3 1 -3 18 6.5 16 14 6 14 32 -12'))


@gpu
def spreads():
	compute('build-spreads', expect=repeat('13.5 114.5 215.5 316.5', 2))


@gpu
def walks():
	compute('build-walks', expect=values('12 3 34 -1 4.5 4 10 112 36 6 26 -1 12 3 104 2'))


@gpu
def keyed():
	compute('build-keyed', expect=values('0.6875 2.125 6 12 7.5 5 5 7 10 34 0 20'))


@gpu
def destructure():
	compute('build-destructure', expect=values('7.5 4 9 7 111 7 6 31 8.5 2 14 11 2 6'))


@gpu
def bits():
	compute('build-bits', expect=values('1540 -23 33 765 69381 13 260 196641 -55 17 50 932'))


@gpu
def const_for():
	compute('build-const-for', expect=values('6 18 4 36 2 11 210 31 6 26 17 18 1 120 20'))


@gpu
def const_fn():
	compute('build-const-fn', expect=values('''
		55 2.25 5.0625 13 2.5 5 32 7 9 1.5 0.27068216 0.036632847 21 21 84
	'''))


@gpu
def const_builtins():
	compute('build-const-builtins', expect=values('''
		32801 32801 21253256 21253256 -691266 -691266 70760 70760 151 151 8 -7 1 489 489 -68922 -68922
		3895961.5 3895961.5
	'''))


@gpu
def bit_reads():
	compute('optbits-reads', expect=values('''
		129 129 28670 28670 -35158 -35158 27245 27245 -49 -49 27 27 36 36 65502 65502 762 762 1680 1680
	'''))


@gpu
def buffer_layouts():
	compute('build-layouts', expect=values('''
		12 16 32 16 128 48 1 4 16 16 8 8 8 8 32 16 16 31 80 55 144 79 208 103 272 127 336 151 400 175
		464 199
	'''))


@gpu
def functions():
	compute('build-functions', expect=values('''
		20 5 20 14 19 12 12 100 11 12 3 18 42 49 39 78 37 76 40 25 28 57 20 43
	'''))


@gpu
def spaces():
	compute('build-spaces', expect=values('2 1004 4 6 3 16 18 7 10 1012 12 22 11 32 26 15'))


@gpu
def inverted_loops():
	compute('optinvert-loops', expect=values('''
		0 0 1 3 3 7 12 18 18 18 18 18 18 18 18 18
		0 0 1 7 2 5 8 16 3 19 6 14 9 9 17 17
		0 0 1 2 13 0 0 1 2 13 0 0 1 2 13 0
		0 2 4 6 8 10 12 14 16 18 99 99 99 99 99 99
		0 1 1 3 6 6 10 15 15 21 28 28 36 45 45 55
		5 5 3 4 5 6 7 8 9 10 11 12 13 14 15 16
	'''))


@gpu
def domain_tables():
	compute('domain-tables', expect=values('''
		112 233 444 1155 266 412 133 244 1455 166 212 433 144 1255 466 112
	'''))


@gpu
def global_constants():
	compute('global-constants', expect=values('''
		5.0625 16.0625 22.0625 16.0625 9.0625 17.0625 12.0625 22.0625
		16.0625 9.0625 13.0625 24.0625 10.0625 16.0625 17.0625 13.0625
	'''))


@gpu
def global_workgroup():
	compute('global-workgroup', expect=range(1, 62, 4))


@gpu
def ranges():
	compute('lower-ranges', expect=values('''
		4112 1048833 2170880 512 3289088 770 212995 1028 4476928 1280 352293 1648 421888 1793 491520
		2048 561152 2818 630787 3076 700544 0 5 0 0 1 0 0 0 2 3 4 0 0 5 0 0 1 0 0 0 2 3 4 0 0 5 0
		0 1 0 0 0 2 3 4 0 0 5 0 0 1 0 0
	'''))


@gpu
def floats():
	compute('lower-floats', expect=values('''
		0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
		160 0 0 0 5 0 0 0 144 0 0 0 128 4 112 0
		99 0 82 0 64 0 0 0 49 0 0 0 32 0 0 0
		16 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
	'''))


@gpu
def split_division():
	compute('optalgebra-split', expect=values('''
		-2 999 2000 3001 4002 1003 1994 2995 3994 2995 3996 4997 3992 4993 5994 4995
		5996 6997 5998 6993 7994 6995 7996 8997 7998 8999 9994 8995 9996 10997 9998 10999
		12000 11001 12002 13003 12004 13005 14006 13001 14002 15003 14004 15005 16006 15007 16002 17003
		16004 17005 18006 17007 18008 19003 18004 19005 20006 19007 20008 21009 20004 21005 22006 21007
	'''))


@gpu
def demotes():
	graphics('lower-demote', 'gl', 'vk')


@gpu
def kills():
	graphics('lower-kill')


@gpu
def remainders():
	compute('lower-rem', expect=values('''
		-4001 -1000 0 -4001 0 0 0 0 -3000.5 -2000 0 -1000.5 -6001 -1000 0 -2001
		-2000 0 0 -3000 -5000.5 -2000 0 -4000.5 -1001 -1000 0 -1 -4000 0 0 -1000
		-0.5 1000 0 3001 4000.5 2000 0 2000.5 1000 0 0 1000 5001 1000 0 1
		2000.5 2000 0 4000.5 6000 0 0 3000 3001 1000 0 2001 0.5 2000 0 1000.5
	'''))


@gpu
def folded_builtins():
	compute('optfold-builtins', 'gl', 'vk', expect=values('''
		2 2 -1 -1 3 3 -2 -2 2 2 4 4 -2 -2 0.75 0.75 0.75 0.75 -1 -1 2 2 -1 -1 -1 -1 2 2 8 8 0 0
		3 3 12 12 -0.75 -0.75 23 23 134 134 15 15 -1 -1 1280 1280 1065353216 1065353216 2 2
		-1073741824 -1073741824 1 1 0 0
	'''))


# Since IR is lowered for every API of a run, the native forms of Direct3D 12 and Vulkan are only
# left in place when each is run alone.
@gpu
def integers():
	for apis in ((), ('vk',), ('dx',)):
		compute('lower-integers', *apis, expect=INTEGERS)


@gpu
def reals():
	for apis in ((), ('dx',)):
		compute('lower-reals', *apis, expect=REALS)


@gpu
def narrow():
	compute('lower-narrow', 'vk', 'dx', expect=NARROW)
	compute('lower-narrow', 'dx', expect=NARROW)
	compute('lower-bytes', 'vk', expect=BYTES)
	compute('lower-narrow', 'vk', '--vk-maintenance9', expect=NARROW)
	compute('lower-bytes', 'vk', '--vk-maintenance9', expect=BYTES)


@gpu
def bitfields():
	compute('lower-bitfields', 'vk', 'dx', expect=BITFIELDS)
	compute('lower-bitfields', 'vk', '--vk-maintenance9', expect=BITFIELDS)


@gpu
def widths():
	compute('lower-widths', 'vk', 'dx', expect=WIDTHS)
	compute('lower-widths', 'vk', '--vk-maintenance9', expect=WIDTHS)


# Bools narrower than 32 bits are stored as bytes and shorts in buffers and run in Vulkan alone.
@gpu
def bools():
	compute('build-bools', 'vk', expect=BOOLS)
	compute('dxil-bools', 'vk', 'dx', expect=DXIL_BOOLS)
	compute('dxil-bools', 'dx', expect=DXIL_BOOLS)
	compute('build-logic', 'vk', 'dx', expect=LOGIC)
	compute('build-logic', 'dx', expect=LOGIC)


@gpu
def columns():
	compute('lower-columns', expect=COLUMNS)
	compute('lower-columns', 'dx', expect=COLUMNS)


# Atomics, barriers, and simdgroup operations in Vulkan. Expected values are right for any simdgroup
# of at least 8 lanes that divides 64.
@gpu('vk')
def vk_atomics():
	compute('atomics', 'vk', expect=ATOMICS)
	compute('atomics-float', 'vk', expect=FLOAT_ATOMICS)
	compute('atomics-int64', 'vk', expect=WIDE_ATOMICS)


@gpu('vk')
def vk_simdgroup():
	compute('simdgroup', 'vk', expect=SIMDGROUP)
	compute('simdgroup-rotate', 'vk', expect=ROTATE)
	compute('simdgroup-ids', 'vk', expect=IDS)


# The same in OpenGL for GLSL and SPIR-V. Simdgroup rotation is emulated with shuffles. Since SPIR-V
# in OpenGL has no atomics on floats or 64-bit integers, and NVIDIA's GLSL has neither
# GL_EXT_shader_atomic_float nor GL_EXT_shader_explicit_arithmetic_types, both are left out. Because
# NVIDIA's OpenGL driver crashes linking SPIR-V with an OpAtomicLoad of an image texel,
# atomics.bento is run as GLSL alone.
@gpu('gl')
def gl_atomics():
	compute('atomics', 'gl', 'glsl', expect=ATOMICS)


@gpu('gl')
def gl_simdgroup():
	compute('simdgroup', 'gl', expect=SIMDGROUP)
	compute('simdgroup-rotate', 'gl', expect=ROTATE)
	compute('simdgroup-ids', 'gl', expect=IDS)


# The same in Direct3D 12 through vkd3d-proton. Atomics on floats are left out since DXIL has none.
# Simdgroup operations lowered to other operations and loops for DXIL are run in
# simdgroup-lowered.bento.
@gpu('dx')
def dx_atomics():
	compute('atomics', 'dx', expect=ATOMICS)
	compute('atomics-int64', 'dx', expect=WIDE_ATOMICS)


@gpu('dx')
def dx_simdgroup():
	compute('simdgroup', 'dx', expect=SIMDGROUP)
	compute('simdgroup-rotate', 'dx', expect=ROTATE)
	compute('simdgroup-lowered', 'dx', expect=LOWERED)
	compute('simdgroup-ids', 'dx', expect=IDS)


# Fuzzing. The cases, std, and images of the compiling cases are the first corpora of every mode.

FUZZ = ROOT / '.build' / 'fuzz'


@cache
def seeds():
	sources = FUZZ / 'seeds' / 'source'
	images = FUZZ / 'seeds' / 'ir'
	sources.mkdir(parents=True, exist_ok=True)
	images.mkdir(parents=True, exist_ok=True)
	for case in CASES[:-1] + [ROOT / 'std' / 'std.bento']:
		shutil.copy(case, sources)
	shutil.copy(STD, images)
	compiling = [case for case in CASES if '// error:' not in case.read_text()]
	for case in sorted(compiling, key=lambda case: case.stem not in ('lib', 'shading', 'consts')):
		bto_c('--opt', '-i', images, '-o', images / (case.stem + '.sbc'), case.relative_to(HERE))
	for case in ('test', 'raymarch', 'lib', 'linked'):
		bto_c('-i', images, '-o', images / (case + '.sbc'), source(case))
		skd_opt(images / (case + '.sbc'), '-o', images / (case + '.opt.sbc'))
	skd_link('-o', images / 'program.sbc', images / 'linked.sbc', images / 'lib.sbc', STD)


def fuzz(mode):
	seeds()
	stage = mode.replace('-fail', '')
	corpus = FUZZ / 'corpus' / mode
	corpus.mkdir(parents=True, exist_ok=True)
	flags = ['--' + stage] + (['--fail'] if stage != mode else [])
	os.environ['UBSAN_OPTIONS'] = 'halt_on_error=1:print_stacktrace=1'
	run([FUZZ / 'bin' / ('fuzz' + EXE), *flags, '-max_total_time=%d' % FUZZ_SECONDS,
		'-artifact_prefix=%s/%s-' % (FUZZ, mode), corpus,
		FUZZ / 'seeds' / ('ir' if stage == 'ir' else 'source')])


for mode in ('lex', 'parse', 'sema', 'ir', 'sema-fail', 'ir-fail'):
	register('fuzz', partial(fuzz, mode), mode)


def milliseconds(start):
	return round((time.perf_counter() - start) * 1000)


# Our tools are the ones built here: bto-c, the skd tools, bento-test, and the fuzzers.
def built_here(args):
	return Path(args[0]).parent in (BIN, HERE, FUZZ / 'bin')


# The milliseconds in each tool of 'commands', ours first and then the slowest first.
def tool_times(commands):
	times = {}
	for seconds, args in commands:
		name = Path(args[1] if args[0] == sys.executable else args[0]).name.removesuffix(EXE)
		times[name] = (times.get(name, (0.0, False))[0] + seconds, built_here(args))
	tools = [(name, ours, round(seconds * 1000)) for name, (seconds, ours) in times.items()]
	return sorted(tools, key=lambda tool: (not tool[1], -tool[2]))


def colored(code, text):
	return '\033[%sm%s\033[0m' % (code, text) if COLOR else text


def progress(text):
	if TERMINAL:
		sys.stdout.write('\r\033[K' + text)
		sys.stdout.flush()


# Run a test or a part and give its row: its depth, name, whether it passed, its milliseconds, the
# milliseconds in each tool it ran, and its failure. A part run elsewhere returns its milliseconds
# and the milliseconds in each tool.
def run_part(depth, name, fn):
	start = time.perf_counter()
	first = len(COMMANDS)
	try:
		reported = fn()
	except Failed as error:
		return depth, name, False, milliseconds(start), tool_times(COMMANDS[first:]), str(error)
	took, tools = reported or (milliseconds(start), tool_times(COMMANDS[first:]))
	return depth, name, True, took, tools, None


def line(depth, name, width, passed, took, tools):
	status = colored('32', 'OK ') if passed else colored('31', 'ERR')
	text = '%s%-*s %s (%4d ms)' % ('  ' * depth, width, name + ':', status, took)
	shown = [colored('1;97', '%s (%d ms)' % (tool, ms)) if ours else '%s (%d ms)' % (tool, ms)
		for tool, ours, ms in tools]
	return text + (' [%s]' % ', '.join(shown) if shown else '')


# Print the rows of a test with the names of each depth padded to 'widths', each failure under its
# row. A test printed on several lines is set apart by blank lines. Returns whether a blank line ends
# the output.
def report(tested, widths, spaced):
	lines = []
	for depth, name, passed, took, tools, message in tested:
		lines.append(line(depth, name, widths[depth], passed, took, tools))
		indent = '  ' * (depth + 1)
		lines += [indent + message.replace('\n', '\n' + indent)] if message else []
	block = len(lines) > 1
	print('\n' * (block and not spaced) + '\n'.join(lines) + '\n' * block, flush=True)
	return block


def main():
	global OUT, BIN, STD, WORK, FUZZ_SECONDS, RELEASE
	parser = argparse.ArgumentParser(description='Run the tests of a group.')
	parser.add_argument('group', choices=TESTS)
	parser.add_argument('names', nargs='*', help='tests to run, as names or patterns')
	parser.add_argument('--out', help='the build directory, .build/debug without')
	parser.add_argument('--release', action='store_true', help='use .build/release')
	parser.add_argument('--keep-going', '-k', action='store_true', help='run on after a failure')
	parser.add_argument('--fuzz-seconds', type=int, default=FUZZ_SECONDS)
	args = parser.parse_args()
	os.chdir(HERE)
	OUT = Path(args.out).resolve() if args.out else ROOT / '.build' / (
		'release' if args.release else 'debug')
	BIN = OUT / 'bin'
	STD = OUT / 'std.sbc'
	WORK = OUT / 'test'
	WORK.mkdir(parents=True, exist_ok=True)
	FUZZ_SECONDS = args.fuzz_seconds
	RELEASE = args.release
	tests = TESTS[args.group]
	if args.names:
		tests = [(name, fn) for name, fn in tests
			if any(fnmatch.fnmatchcase(name, pattern) for pattern in args.names)]
		if not tests:
			sys.exit('no test of %s is named %s' % (args.group, ' or '.join(args.names)))
	# The parts of every test are collected before any test runs, so names line up across the run.
	collected = [(name, fn, list(fn()) if inspect.isgeneratorfunction(fn) else None)
		for name, fn in tests]
	parts = [part for name, fn, test_parts in collected for part, run in test_parts or ()]
	widths = {0: max(len(name) for name, fn, test_parts in collected) + 1,
		1: max(map(len, parts), default=0) + 1}
	passed = failed = 0
	spaced = True
	interrupted = False
	try:
		for at, (name, fn, test_parts) in enumerate(collected, 1):
			COMMANDS.clear()
			if test_parts is None:
				progress('%d of %d: %s' % (at, len(collected), name))
				tested = [run_part(0, name, fn)]
			else:
				start = time.perf_counter()
				rows = []
				for part, part_fn in test_parts:
					progress('%d of %d: %s: %s' % (at, len(collected), name, part))
					rows.append(run_part(1, part, part_fn))
					if rows[-1][5] and not args.keep_going:
						break
				ok = all(row[2] for row in rows)
				tested = [(0, name, ok, milliseconds(start), [], None)] + rows
			passed += tested[0][2]
			failed += not tested[0][2]
			progress('')
			spaced = report(tested, widths, spaced)
			if failed and not args.keep_going:
				break
	except KeyboardInterrupt:
		interrupted = True
		progress('')
	print('%d passed, %d failed%s' % (passed, failed, ', interrupted' if interrupted else ''))
	sys.exit(130 if interrupted else 1 if failed else 0)


if __name__ == '__main__':
	main()
