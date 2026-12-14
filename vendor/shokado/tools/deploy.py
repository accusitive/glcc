#!/usr/bin/env python3
# Packager of the releases of Shokado and Bento for x86_64 Linux and Windows. Each platform is a
# RELEASE=1 build of the Makefile in .build/deploy. Windows is cross compiled with clang for
# MinGW-w64 and linked by lld, with bto-c and skd-strip run under wine. Libraries for MSVC are built
# with clang for the MSVC ABI against the Windows SDK in .xwin, as unpacked by xwin. The file table
# of std.sbc is stripped since it contains the absolute path of std.bento. Zips are written to
# .deploy as shokado-VERSION-x86_64-PLATFORM.zip, with the version from the VERSION file. A zip
# contains bin/ with std.sbc, lib/, bento.h, README, COPYRIGHT, and VERSION. Usage: deploy.py
import os
import re
import stat
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPLOY = os.path.join(ROOT, '.deploy')
XWIN = '.xwin'
LIBRARIES = ('bento', 'shokado')
FILES = ('bento.h', 'COPYRIGHT', 'VERSION')
STRIP_STD = 'deploy-std: ; $(EMULATOR) ./$(BINDIR)/skd-strip$(EXE) $(STD)'
LIST_BINS = 'deploy-bins: ; @echo $(BINS)'
SDK = ('crt/include', 'sdk/include/ucrt', 'sdk/include/um', 'sdk/include/shared')
MINGW = ('CC=clang --target=x86_64-w64-mingw32 -fuse-ld=lld', 'AR=llvm-ar', 'STRIP=llvm-strip')
MSVC = ('CC=clang --target=x86_64-pc-windows-msvc'
	+ ''.join(' -isystem %s/%s' % (XWIN, include) for include in SDK), 'AR=llvm-ar')
UNIFIED = 'bento.h is the unified header of Shokado and Bento. You can use it with the static ' \
	'libraries in lib/, or you can include it in any source file and #define ' \
	'BENTO_IMPLEMENTATION before the include in one translation unit of your own to use it ' \
	'STB-style.'
WINDOWS = 'The libraries in lib/mingw are for MinGW-w64. The libraries in lib/msvc are for MSVC ' \
	'and clang-cl.'
LINUX_SUPPORT = 'The binaries in bin/ work on any Linux distribution from CentOS 7 and up.'
WINDOWS_SUPPORT = 'The binaries in bin/ work on Windows 10 and up.'


def fail(message):
	sys.stderr.write('deploy: ' + message + '\n')
	sys.exit(1)


def make(arguments, quiet=False):
	environment = dict(os.environ)
	environment.setdefault('WINEDEBUG', '-all')
	command = ['make', '--no-print-directory'] + (['-s'] if quiet else []) + arguments
	result = subprocess.run(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE if quiet
		else None, universal_newlines=True)
	if result.returncode != 0:
		fail('%s failed' % ' '.join(command))
	return result.stdout


def build(name, variables, goals):
	arguments = ['RELEASE=1', 'BUILDDIR=.build/deploy/' + name] + list(variables)
	make(['-j%d' % (os.cpu_count() or 1)] + arguments + list(goals))
	return arguments, os.path.join(ROOT, '.build', 'deploy', name)


def release(name, variables):
	arguments, out = build(name, variables, ('lib', 'bin'))
	make(arguments + ['--eval', STRIP_STD, 'deploy-std'])
	bins = make(arguments + ['--eval', LIST_BINS, 'deploy-bins'], quiet=True).split()
	files = [(os.path.join(ROOT, path), 'bin/' + os.path.basename(path)) for path in bins]
	return out, files + [(os.path.join(out, 'std.sbc'), 'bin/std.sbc')]


def libraries(out, folder, name):
	return [(os.path.join(out, 'lib', 'lib%s.a' % library), folder + '/' + name % library)
		for library in LIBRARIES]


def text(name):
	info = zipfile.ZipInfo(name, time.localtime()[:6])
	info.external_attr = (stat.S_IFREG | 0o644) << 16
	info.compress_type = zipfile.ZIP_DEFLATED
	return info


def package(version, name, paragraphs, files):
	path = os.path.join(DEPLOY, 'shokado-%s-x86_64-%s.zip' % (version, name))
	readme = '\n\n'.join(('Shokado ' + version, UNIFIED) + paragraphs) + '\n'
	with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
		archive.writestr(text('README'), readme)
		for file in FILES:
			archive.write(os.path.join(ROOT, file), file)
		for source, target in files:
			archive.write(source, target)
	print(os.path.relpath(path, ROOT))


def main():
	if sys.platform != 'linux' or os.uname().machine != 'x86_64':
		fail('the Linux build needs an x86_64 Linux host')
	if not os.path.isfile(os.path.join(ROOT, XWIN, 'sdk', 'include', 'um', 'windows.h')):
		fail('no Windows SDK in %s; unpack one with xwin --accept-license --arch x86_64 splat '
			'--copy --output %s' % (XWIN, XWIN))
	with open(os.path.join(ROOT, 'VERSION'), 'r', encoding='utf-8') as handle:
		version = handle.read().strip()
	if not re.fullmatch(r'\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?', version):
		fail("VERSION is '%s', not major.minor.patch with an optional -tag" % version)
	os.makedirs(DEPLOY, exist_ok=True)
	make(['unified'])
	out, files = release('linux', ())
	package(version, 'linux', (LINUX_SUPPORT,), files + libraries(out, 'lib', 'lib%s.a'))
	out, files = release('windows', MINGW)
	_, msvc = build('msvc', MSVC, ('lib',))
	files += libraries(out, 'lib/mingw', 'lib%s.a') + libraries(msvc, 'lib/msvc', '%s.lib')
	package(version, 'windows', (WINDOWS, WINDOWS_SUPPORT), files)
	return 0


if __name__ == '__main__':
	sys.exit(main())
