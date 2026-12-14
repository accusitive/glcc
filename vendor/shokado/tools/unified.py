#!/usr/bin/env python3
# Generator of bento.h, the single-header build of Shokado and Bento. Headers, sources, and tables
# of both libraries are joined into one file in the style of stb.
import os
import re
import sys

INCLUDE = re.compile(r'^\s*#\s*include\s+"((?:skd|bto)_\w+\.h|(?:(?:tab|math)/)?\w+\.inl)"\s*$')
CONFIGS = ('skd_config.h', 'bto_config.h')


def fail(message):
	sys.stderr.write('unified: ' + message + '\n')
	sys.exit(1)


def read(path):
	with open(path, 'r', encoding='utf-8') as handle:
		return handle.read().splitlines()


def includes(lines):
	return [match.group(1) for match in map(INCLUDE.match, lines) if match]


def order(headers):
	result = []
	state = {}

	def visit(name, chain):
		if state.get(name) == 'done':
			return
		if state.get(name) == 'visiting':
			fail('include cycle ' + ' -> '.join(chain + [name]))
		state[name] = 'visiting'
		for dependency in includes(headers[name]):
			if dependency in headers:
				visit(dependency, chain + [name])
		state[name] = 'done'
		result.append(name)

	for name in sorted(headers):
		visit(name, [])
	return result


def table(name):
	return 'BENTO_TAB_' + name[len('tab/'):-len('.inl')].upper()


def template(name):
	return 'BENTO_MATH_' + name[len('math/'):-len('.inl')].upper()


def resolve(name, target):
	if '/' in name and target.endswith('.inl') and '/' not in target:
		return name.rsplit('/', 1)[0] + '/' + target
	return target


def split_comment(line):
	quote = None
	for i, c in enumerate(line):
		if quote:
			quote = None if c == quote and line[i - 1] != '\\' else quote
		elif c in '"\'':
			quote = c
		elif line.startswith('//', i):
			return line[:i], line[i + 2:].strip()
	return line.rstrip(), None


def letter(lines):
	return 'SKD' if '#ifndef SKD' in (line.strip() for line in lines) else 'BTO'


def macro(name, lines):
	x = letter(lines)
	head = []
	rows = []
	for line in lines:
		stripped = line.strip()
		if stripped in ('#ifndef ' + x, '#define ' + x + '(...)', '#endif', '#undef ' + x, ''):
			continue
		if stripped.startswith('#'):
			fail(name + ' has a directive an X-macro cannot hold: ' + stripped)
		code, comment = split_comment(line)
		if not code.strip() and not rows:
			head.append(line)
			continue
		rows.append('  ' + (code + '/* ' + comment + ' */' if comment else code.rstrip()))
	rows = ['#define ' + table(name) + '(' + x + ')'] + rows
	column = max(len(row) for row in rows) + 1
	body = [row.ljust(column) + '\\' for row in rows[:-1]] + [rows[-1]]
	return head + body + ['']


def expand(name, lines):
	head = []
	rows = ['#define ' + template(name) + '()']
	for line in lines:
		match = INCLUDE.match(line)
		if match:
			rows.append('  ' + template(resolve(name, match.group(1))) + '()')
		elif line.strip().startswith('#undef '):
			continue
		elif line.strip().startswith('#'):
			fail(name + ' has a directive a template macro cannot hold: ' + line.strip())
		elif line.strip().startswith('//') and len(rows) == 1:
			head.append(line)
		elif line.strip():
			code, comment = split_comment(line)
			rows.append('  ' + (code + '/* ' + comment + ' */' if comment else code.rstrip()).expandtabs(2))
	column = max(len(row) for row in rows) + 1
	return head + [row.ljust(column) + '\\' for row in rows[:-1]] + [rows[-1], '']


def undefs(lines):
	return [line.strip() for line in lines if line.strip().startswith('#undef ')]


def unguard(name, lines):
	body = lines[:]
	while body and not body[-1].strip():
		body.pop()
	guard = name[:-len('.h')].upper() + '_H'
	if body[:2] != ['#ifndef ' + guard, '#define ' + guard] or body[-1] != '#endif':
		fail(name + ' does not open with its guard ' + guard + ' and close with #endif')
	return body[2:-1]


def fuse(name, lines, state):
	output = []
	tail = False
	for line in lines:
		if line.startswith('#define SKD_EXTERN_C_BEGIN'):
			state['defined'] = True
		if line == 'SKD_EXTERN_C_BEGIN':
			if not state['defined']:
				fail(name + ' opens extern C before SKD_EXTERN_C_BEGIN is defined')
			if not state['opened']:
				output.append(line)
				state['opened'] = True
		elif line == 'SKD_EXTERN_C_END':
			tail = True
		elif tail and line.strip() and output[-1:] != ['SKD_EXTERN_C_END']:
			if 'SKD_EXTERN_C_END' not in output:
				output.append('SKD_EXTERN_C_END')
			output.append(line)
		else:
			output.append(line)
	if 'SKD_EXTERN_C_END' in output:
		while output and not output[-1].strip():
			output.pop()
		output.append('SKD_EXTERN_C_BEGIN')
	return output


def rewrite(name, lines, files, shared):
	output = []
	for line in lines:
		match = INCLUDE.match(line)
		if not match:
			output.append(line)
			continue
		target = resolve(name, match.group(1))
		if target not in files:
			fail(name + ' includes unknown file ' + target)
		if target in shared:
			output.append(table(target) + '(' + letter(files[target]) + ')')
			output.append('#undef ' + letter(files[target]))
		elif target.startswith('math/'):
			output.append(template(target) + '()')
			output.extend(undefs(files[target]))
		elif target.endswith('.inl'):
			output.extend(files[target])
	return output


def main():
	roots = sys.argv[1:-1] if len(sys.argv) > 2 else ['src/lib/shokado', 'src/lib/bento']
	target = sys.argv[-1] if len(sys.argv) > 2 else 'bento.h'
	files = {}
	projects = []
	for source in roots:
		names = [name for name in sorted(os.listdir(source)) if name.endswith(('.h', '.c'))]
		for folder in ('tab', 'math'):
			path = os.path.join(source, folder)
			for name in sorted(os.listdir(path)) if os.path.isdir(path) else []:
				if name.endswith('.inl'):
					names.append(folder + '/' + name)
		for name in names:
			files[name] = read(os.path.join(source, name))
		projects.append(names)
	headers = {k: v for k, v in files.items() if k.endswith('.h') and k not in CONFIGS}
	sources = [k for k in files if k.endswith('.c')]

	uses = {}
	for name in list(headers) + sources:
		for used in includes(files[name]):
			uses[used] = uses.get(used, 0) + 1
	shared = sorted(name for name, count in uses.items() if name.startswith('tab/') and count > 1)

	copyright = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'COPYRIGHT')
	lines = [('// ' + line).rstrip() for line in read(copyright)] + ['', '#ifndef BENTO_H', '#define BENTO_H', '']
	for name in CONFIGS:
		lines += unguard(name, files[name]) + [''] if name in files else []
	state = {'defined': False, 'opened': False}
	emitted = set()
	for names in projects:
		for name in (k for k in names if k in shared):
			lines.extend(macro(name, files[name]))
		for name in (k for k in names if k.startswith('math/')):
			lines.extend(expand(name, files[name]))
		for name in order({k: headers[k] for k in names if k in headers}):
			for dependency in includes(headers[name]):
				if dependency in headers and dependency not in emitted:
					fail(name + ' includes ' + dependency + ' from a later project')
			lines.extend(fuse(name, rewrite(name, unguard(name, headers[name]), files, shared), state))
			lines.append('')
			emitted.add(name)
	lines.append('SKD_EXTERN_C_END')
	lines.append('')
	lines.append('#endif')
	lines.append('')

	condition = 'defined(BENTO_IMPLEMENTATION) && !defined(BENTO_IMPLEMENTED)'
	lines.append('#if ' + condition)
	lines.append('#define BENTO_IMPLEMENTED')
	lines.append('')
	for names in projects:
		for name in (k for k in names if k.endswith('.c')):
			lines.extend(rewrite(name, files[name], files, shared))
			lines.append('')
	lines.append('#endif')

	kept = []
	for line in lines:
		if line.strip() or (kept and kept[-1].strip()):
			kept.append(line)
	with open(target, 'w', encoding='utf-8') as handle:
		handle.write('\n'.join(kept) + '\n')


if __name__ == '__main__':
	main()
