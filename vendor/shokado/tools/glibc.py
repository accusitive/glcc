#!/usr/bin/env python3
# Patcher of x86_64 executables for glibc 2.17, the release of CentOS 7, once every symbol of the
# program is pinned by skd_glibc.h. __libc_start_main is called by the startup file of glibc 2.34
# and later with the version of 2.34. That reference is repointed to the version of 2.2.5. Since no
# init and fini functions are passed by that startup file, the init and fini arrays of the
# executable are never run by glibc before 2.34. The sizes of both arrays are zeroed when each
# contains only the one entry from crtbeginS.o. Every glibc then behaves the same. Versions nothing
# requires are dropped. Usage: glibc.py BINARY...

import struct
import sys

OLDEST = (2, 17)
START = '__libc_start_main'
BASE = 'GLIBC_2.2.5'
DT_NULL = 0
DT_INIT_ARRAYSZ = 27
DT_FINI_ARRAYSZ = 28
DT_PREINIT_ARRAYSZ = 33


def fail(message):
	sys.stderr.write('glibc: ' + message + '\n')
	sys.exit(1)


def version(name):
	return tuple(int(part) for part in name[len('GLIBC_'):].split('.'))


class Binary:
	def __init__(self, path):
		self.path = path
		self.data = bytearray(open(path, 'rb').read())
		if self.data[:4] != b'\x7fELF' or self.data[4] != 2 or self.data[5] != 1:
			fail('%s is not a little-endian ELF64 file' % path)
		shoff, = struct.unpack_from('<Q', self.data, 0x28)
		shentsize, shnum, shstrndx = struct.unpack_from('<HHH', self.data, 0x3a)
		headers = [struct.unpack_from('<IIQQQQIIQQ', self.data, shoff + i * shentsize)
			for i in range(shnum)]
		names = headers[shstrndx][4]
		self.sections = {self.string(names, header[0]): header for header in headers}
		for name in ('.dynsym', '.dynstr', '.gnu.version', '.gnu.version_r', '.dynamic'):
			if name not in self.sections:
				fail('%s has no %s section' % (path, name))
		self.strings = self.sections['.dynstr'][4]

	def string(self, table, offset):
		start = table + offset
		return self.data[start:self.data.index(0, start)].decode()

	def symbols(self):
		dynsym = self.sections['.dynsym']
		versym = self.sections['.gnu.version'][4]
		for i in range(dynsym[5] // 24):
			name, = struct.unpack_from('<I', self.data, dynsym[4] + i * 24)
			yield self.string(self.strings, name), versym + i * 2

	def needed(self):
		entries = {}
		at = self.sections['.gnu.version_r'][4]
		while True:
			_, count, _, aux, after = struct.unpack_from('<HHIII', self.data, at)
			entry, before = at + aux, None
			for _ in range(count):
				_, _, index, name, following = struct.unpack_from('<IHHII', self.data, entry)
				entries[index] = (self.string(self.strings, name), entry, before, at)
				before, entry = entry, entry + following
			if not after:
				return entries
			at += after

	def repoint(self):
		indices = {name: index for index, (name, _, _, _) in self.needed().items()}
		if BASE not in indices:
			fail('%s requires no %s' % (self.path, BASE))
		for name, slot in self.symbols():
			if name == START:
				struct.pack_into('<H', self.data, slot, indices[BASE])

	def drop_unused(self):
		used = {struct.unpack_from('<H', self.data, slot)[0] & 0x7fff for _, slot in self.symbols()}
		entries = sorted(self.needed().items(), key=lambda item: -item[1][1])
		for index, (_, entry, before, file) in entries:
			if index in used:
				continue
			following, = struct.unpack_from('<I', self.data, entry + 12)
			link = file + 8 if before is None else before + 12
			current, = struct.unpack_from('<I', self.data, link)
			struct.pack_into('<I', self.data, link, current + following if following else 0)
			count, = struct.unpack_from('<H', self.data, file + 2)
			struct.pack_into('<H', self.data, file + 2, count - 1)

	def empty_arrays(self):
		dynamic = self.sections['.dynamic']
		for at in range(dynamic[4], dynamic[4] + dynamic[5], 16):
			tag, value = struct.unpack_from('<qQ', self.data, at)
			if tag == DT_NULL:
				return
			elif tag == DT_PREINIT_ARRAYSZ and value:
				fail('%s has a preinit array' % self.path)
			elif tag in (DT_INIT_ARRAYSZ, DT_FINI_ARRAYSZ) and value > 8:
				fail('%s has constructors or destructors of its own' % self.path)
			elif tag in (DT_INIT_ARRAYSZ, DT_FINI_ARRAYSZ):
				struct.pack_into('<Q', self.data, at + 8, 0)

	def check(self):
		requirements = self.needed()
		for name, slot in self.symbols():
			index = struct.unpack_from('<H', self.data, slot)[0] & 0x7fff
			required = requirements[index][0] if index in requirements else None
			if required and required.startswith('GLIBC_') and version(required) > OLDEST:
				fail('%s requires %s@%s' % (self.path, name, required))

	def write(self):
		open(self.path, 'wb').write(self.data)


def main(paths):
	if not paths:
		fail('usage: glibc.py BINARY...')
	for path in paths:
		binary = Binary(path)
		binary.repoint()
		binary.drop_unused()
		binary.empty_arrays()
		binary.check()
		binary.write()
	return 0


if __name__ == '__main__':
	sys.exit(main(sys.argv[1:]))
