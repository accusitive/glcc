#!/usr/bin/env python3
# Reader of Metal libraries. With 'dump', the header, functions, and bitcode of each library are
# printed and every hash is checked. With 'extract', the bitcode of each function is written to a
# directory.
import hashlib
import os
import struct
import sys

SECTIONS = ('functions', 'public', 'private', 'bitcode')
TYPES = {0: 'vertex', 1: 'fragment', 2: 'kernel', 3: 'visible'}


def fail(message):
	sys.stderr.write('metallib: ' + message + '\n')
	sys.exit(1)


def tags(data, at, end):
	found = []
	while at + 4 <= end:
		name = data[at:at + 4].decode('latin1')
		if name == 'ENDT':
			return found, at + 4
		if at + 6 > end:
			break
		size, = struct.unpack_from('<H', data, at + 4)
		found.append((name, data[at + 6:at + 6 + size]))
		at += 6 + size
	fail('a tag list runs past its end at 0x%x' % at)


def text(name, value):
	if name == 'NAME':
		return value.rstrip(b'\0').decode('latin1')
	elif name == 'TYPE' and len(value) == 1:
		return TYPES.get(value[0], str(value[0]))
	elif name == 'HASH':
		return value.hex()[:16] + '...'
	elif name == 'MDSZ' and len(value) == 8:
		return '0x%x' % struct.unpack('<Q', value)
	elif name == 'OFFT' and len(value) == 24:
		return ' '.join('0x%x' % v for v in struct.unpack('<3Q', value))
	elif name == 'VERS' and len(value) == 8:
		return 'air %d.%d metal %d.%d' % struct.unpack('<4H', value)
	return value.hex(' ')


def read(path):
	try:
		with open(path, 'rb') as handle:
			data = handle.read()
	except OSError as error:
		fail(str(error))
	if len(data) < 0x58 or data[:4] != b'MTLB':
		fail(path + ' is not a metallib')
	fields = struct.unpack_from('<9Q', data, 0x10)
	sections = {name: (fields[1 + 2 * i], fields[2 + 2 * i]) for i, name in enumerate(SECTIONS)}
	at = sections['functions'][0]
	count, = struct.unpack_from('<I', data, at)
	functions = []
	at += 4
	for _ in range(count):
		size, = struct.unpack_from('<I', data, at)
		functions.append(dict(tags(data, at + 4, at + size)[0]))
		at += size
	extension, _ = tags(data, at, sections['public'][0])
	return data, fields[0], sections, functions, extension


def entry(data, base, offset):
	size, = struct.unpack_from('<I', data, base + offset)
	return tags(data, base + offset + 4, base + offset + 4 + size)[0]


def module(data, sections, function):
	offset = struct.unpack('<3Q', function['OFFT'])[2]
	size, = struct.unpack('<Q', function['MDSZ'])
	start = sections['bitcode'][0] + offset
	return data[start:start + size]


def dump(path):
	data, total, sections, functions, extension = read(path)
	platform, major, minor, kind, system, os_major, os_minor = struct.unpack_from('<3H2B2H', data, 4)
	print('%s: %d bytes, file version %d.%d, type %d' % (path, len(data), major, minor, kind))
	print('  platform 0x%04x, os 0x%02x %d.%d' % (platform, system, os_major, os_minor))
	if total != len(data):
		print('  the header gives a size of %d bytes' % total)
	for name in SECTIONS:
		print('  %-9s at 0x%x, 0x%x bytes' % ((name,) + sections[name]))
	for i, function in enumerate(functions):
		print('  function %d: %s' % (i, ', '.join('%s %s' % (name, text(name, value))
			for name, value in function.items())))
		public, private, _ = struct.unpack('<3Q', function['OFFT'])
		for label, offset in (('public', public), ('private', private)):
			found = entry(data, sections[label][0], offset)
			if found:
				print('    %s: %s' % (label, ', '.join('%s %s' % (n, v.hex(' ')) for n, v in found)))
		code = module(data, sections, function)
		_, _, _, size, _ = struct.unpack_from('<5I', code)
		hashed = hashlib.sha256(code).digest() == function['HASH']
		print('    bitcode: %d bytes in a %d byte block, hash %s' % (size, len(code),
			'correct' if hashed else 'WRONG'))
	if extension:
		print('  library: %s' % ', '.join('%s %s' % (n, v.hex(' ')) for n, v in extension))


def extract(path, directory):
	data, _, sections, functions, _ = read(path)
	os.makedirs(directory, exist_ok=True)
	for function in functions:
		name = text('NAME', function['NAME'])
		code = module(data, sections, function)
		with open(os.path.join(directory, name + '.bc'), 'wb') as handle:
			handle.write(code)
		print(os.path.join(directory, name + '.bc'))


def main():
	if len(sys.argv) >= 3 and sys.argv[1] == 'dump':
		for path in sys.argv[2:]:
			dump(path)
	elif len(sys.argv) == 4 and sys.argv[1] == 'extract':
		extract(sys.argv[2], sys.argv[3])
	else:
		fail('usage: metallib.py dump file.metallib... | extract file.metallib directory')


if __name__ == '__main__':
	main()
