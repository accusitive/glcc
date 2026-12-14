#!/usr/bin/env python3
# Generator of the Sublime Text package from the VS Code extension. The TextMate grammar is copied
# over. Comment and indentation settings are converted to preferences.
import json
import os
import plistlib
import sys


def fail(message):
	sys.stderr.write('sublime: ' + message + '\n')
	sys.exit(1)


def read(path):
	try:
		with open(path, 'r', encoding='utf-8') as handle:
			return json.load(handle)
	except (OSError, ValueError) as error:
		fail(str(error))


def write(path, value):
	with open(path, 'wb') as handle:
		plistlib.dump(value, handle)


def preferences(name, settings):
	return {'name': name, 'scope': 'source.bento', 'settings': settings}


def main():
	source = sys.argv[1] if len(sys.argv) > 1 else 'editors/vscode'
	target = sys.argv[2] if len(sys.argv) > 2 else 'editors/sublime'
	grammar = read(os.path.join(source, 'syntaxes', 'bento.tmLanguage.json'))
	config = read(os.path.join(source, 'language-configuration.json'))
	grammar.pop('$schema', None)
	block = config['comments']['blockComment']
	rules = config['indentationRules']

	write(os.path.join(target, 'Bento.tmLanguage'), grammar)
	write(os.path.join(target, 'Comments.tmPreferences'), preferences('Comments', {
		'shellVariables': [
			{'name': 'TM_COMMENT_START', 'value': config['comments']['lineComment'] + ' '},
			{'name': 'TM_COMMENT_START_2', 'value': block[0]},
			{'name': 'TM_COMMENT_END_2', 'value': block[1]},
		],
	}))
	write(os.path.join(target, 'Indentation Rules.tmPreferences'), preferences('Indentation Rules', {
		'increaseIndentPattern': rules['increaseIndentPattern'],
		'decreaseIndentPattern': rules['decreaseIndentPattern'],
	}))


if __name__ == '__main__':
	main()
