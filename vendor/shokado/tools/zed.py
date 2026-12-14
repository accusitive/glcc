#!/usr/bin/env python3
# Build a ready-to-load Zed extension without generating files in editors/zed.
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main():
	if len(sys.argv) > 2:
		sys.exit('usage: zed.py [BUILDDIR]')
	root = Path(__file__).resolve().parents[1]
	source = root / 'editors/zed'
	builddir = sys.argv[1] if len(sys.argv) == 2 else os.getenv('BUILDDIR') or root / '.build/debug'
	build = Path(builddir).resolve() / 'zed'
	build.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(dir=build) as tmp:
		work = Path(tmp)
		grammar = work / 'tree-sitter-bento'
		shutil.copytree(source / grammar.name, grammar, ignore=shutil.ignore_patterns('src'))
		package = work / 'bento'
		(package / 'grammars').mkdir(parents=True)
		subprocess.run(['tree-sitter', 'generate', '--abi', '14'], cwd=grammar, check=True)
		subprocess.run(['tree-sitter', 'test'], cwd=grammar, check=True,
		               env=dict(os.environ, TREE_SITTER_LIBDIR=str(work / 'test-lib')))
		subprocess.run(['tree-sitter', 'build', '--wasm', '-o', package / 'grammars/bento.wasm'],
		               cwd=grammar, check=True)

		shutil.copy(source / 'Cargo.toml', work)
		shutil.copytree(source / 'src', work / 'src')
		target = build / 'target'
		subprocess.run(['cargo', 'build', '--target', 'wasm32-wasip2', '--release',
		                '--target-dir', target], cwd=work, check=True)
		shutil.copy(target / 'wasm32-wasip2/release/bento_zed.wasm', package / 'extension.wasm')
		shutil.copy(source / 'extension.toml', package)
		shutil.copy(source.parents[1] / 'COPYRIGHT', package)
		shutil.copytree(source / 'languages', package / 'languages')
		output = build / 'bento'
		if output.exists():
			shutil.rmtree(output)
		package.rename(output)
		print(output)


if __name__ == '__main__':
	try:
		main()
	except (OSError, subprocess.CalledProcessError) as error:
		sys.exit(f'zed: {error}')
