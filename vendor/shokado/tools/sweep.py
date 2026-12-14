#!/usr/bin/env python3
# Generator of a Bento source that calls every overload of std declared as an opcode. Each generic
# overload is called once for each of a few types admitted by the bounds. Overloads with textures,
# images, or 'const' parameters, const fns, and simdgroup and quad operations are skipped.
import itertools
import re
import sys

DECLARATION = re.compile(r'^\[\[.*\]\] export fn (\w+)(?:\[(.*?)\])?\(([^()]*)\) -> (.+);$')
PARAMETER = re.compile(r'^\w+: (\w+)$')
MATRIX = re.compile(r'\[matrix; (\w+)\]\[vector; (\w+)\](\w+)')
VECTOR = re.compile(r'\[vector; (\w+)\](\w+)')
BINDING = re.compile(r'\bconst (\w+)\]')
MEMBERS = {
	'Numeric': ['i32', 'u32', 'f16', 'f32'], 'Integral': ['i32', 'u32'], 'Signed': ['i32'],
	'Unsigned': ['u32'], 'Floating': ['f16', 'f32'], 'Boolean': ['b32'], 'u32': ['2', '3', '4'],
	'Any': ['i32', 'u32', 'f32']
}
for family in ['Numeric', 'Integral', 'Signed', 'Unsigned', 'Floating', 'Boolean']:
	MEMBERS[family + 'Vector'] = [s + 'x' + n for s in MEMBERS[family] for n in MEMBERS['u32']]
	MEMBERS[family + 'Like'] = MEMBERS[family] + MEMBERS[family + 'Vector']


def instances(generics, text, result):
	params = [part.split(': ') for part in generics.split(', ')] if generics else []
	params += [[name, 'u32'] for name in BINDING.findall(text)]
	text = BINDING.sub(r'\1]', text)
	for values in itertools.product(*[MEMBERS[bound] for _, bound in params]):
		bound = dict(zip([name for name, _ in params], values))
		def value(name):
			return bound.get(name, name)
		def concrete(source):
			source = MATRIX.sub(lambda m: value(m.group(3)) + 'x' + value(m.group(1)) + 'x'
				+ value(m.group(2)), source)
			source = VECTOR.sub(lambda m: value(m.group(2)) + 'x' + value(m.group(1)), source)
			return re.sub(r'\b[A-Z]\b', lambda m: value(m.group(0)), source)
		yield concrete(text), concrete(result)


def fail(message):
	sys.stderr.write('sweep: ' + message + '\n')
	sys.exit(1)


def parameters(line, text):
	types = []
	for param in text.split(', ') if text else []:
		match = PARAMETER.match(param)
		if not match:
			fail('cannot call ' + line)
		types.append(match.group(1))
	return types


def title(name):
	return ''.join(part.capitalize() for part in name.split('_')) + 'Results'


def struct(name, fields):
	return (['[[layout(.Std430)]]', 'struct ' + name + ' {']
		+ ['\t' + field + ': ' + kind + ',' for field, kind in fields]
		+ ['}', ''])


def main():
	source = sys.argv[1] if len(sys.argv) > 1 else 'std/std.bento'
	target = sys.argv[2] if len(sys.argv) > 2 else 'sweep.bento'
	with open(source, 'r', encoding='utf-8') as handle:
		lines = handle.read().splitlines()
	inputs = {}
	groups = {}
	calls = []
	for line in lines:
		code = line.split('//')[0].rstrip()
		if not re.search(r'\bfn\b', code) or not code.startswith('[[') or 'export' not in code \
				or re.search(r'\[(sampled|texture|image);', code) or 'const fn' in code \
				or re.search(r'\bconst \w+:|\bfn (simdgroup|quad)_', code):
			continue
		match = DECLARATION.match(code)
		if not match:
			fail('cannot call ' + line)
		name, generics, declared, returned = match.groups()
		for text, result in instances(generics, declared, returned):
			types = parameters(line, text)
			args = [kind + '_' + str(index) for index, kind in enumerate(types)]
			inputs.update(zip(args, types))
			field = '_'.join(types) or 'result'
			call = name + '(' + ', '.join('fs.inputs.' + arg for arg in args) + ')'
			if not result.startswith('('):
				groups.setdefault(name, []).append((field, result))
				calls.append('\tfs.results.' + name + '.' + field + ' = ' + call + ';')
				continue
			parts = result[1:-1].split(', ')
			names = ['part_' + str(len(calls)) + '_' + str(index) for index in range(len(parts))]
			calls.append('\tlet (' + ', '.join(names) + ') = ' + call + ';')
			for index, (part, local) in enumerate(zip(parts, names)):
				groups.setdefault(name, []).append((field + '_' + str(index), part))
				calls.append('\tfs.results.' + name + '.' + field + '_' + str(index) + ' = ' + local
					+ ';')

	out = ['import std;', 'using module std;', '']
	out += struct('Inputs', sorted(inputs.items()))
	for name, fields in groups.items():
		out += struct(title(name), fields)
	out += struct('Results', [(name, title(name)) for name in groups])
	out += ['struct Calls {', '\t[[storage(0)]] inputs: Inputs,',
		'\t[[storage(1)]] results: Results,', '}', '']
	out += ['struct Pixel {', '\t[[color(0)]] color: f32x4,', '}', '']
	out += ['[[stage(.Fragment)]]', 'fn calls(fs: Calls) -> Pixel {'] + calls
	out += ['\treturn { f32x4 { 0.0, 0.0, 0.0, 1.0 } };', '}']
	with open(target, 'w', encoding='utf-8') as handle:
		handle.write('\n'.join(out) + '\n')


if __name__ == '__main__':
	main()
