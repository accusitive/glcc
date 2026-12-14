'use strict';

const fs = require('fs');
const path = require('path');
const vscode = require('vscode');
const { LanguageClient } = require('vscode-languageclient/node');

let client = null;

function folder() {
	const folders = vscode.workspace.workspaceFolders;
	return folders && folders.length ? folders[0].uri.fsPath : undefined;
}

function expand(text, root) {
	return root ? text.split('${workspaceFolder}').join(root) : text;
}

function runnable(file) {
	try {
		fs.accessSync(file, fs.constants.X_OK);
		return fs.statSync(file).isFile();
	} catch (error) {
		return false;
	}
}

function places(root) {
	const dirs = [];
	const files = vscode.workspace.textDocuments
		.filter((doc) => doc.languageId === 'bento' && doc.uri.scheme === 'file');
	for (const doc of root ? [] : files) {
		for (let dir = path.dirname(doc.uri.fsPath); !dirs.includes(dir);
		     dir = path.dirname(dir))
		{
			dirs.push(dir);
		}
	}
	return root ? [root] : dirs;
}

function options() {
	const root = folder();
	const config = vscode.workspace.getConfiguration('bento.server');
	const given = config.get('path', '');
	const name = process.platform === 'win32' ? 'bto-lsp.exe' : 'bto-lsp';
	const search = places(root);
	const command = given.length !== 0 ? expand(given, root)
		: (process.env.PATH || '').split(path.delimiter).concat(search)
			.filter((dir) => dir.length !== 0)
			.map((dir) => path.join(dir, name))
			.find(runnable);
	const args = [];
	for (const dir of config.get('importPaths', [])) {
		const expanded = expand(dir, root);
		args.push('-i', root ? path.resolve(root, expanded) : expanded);
	}
	const cwd = root || search[0];
	return { command: command, args: args, options: { cwd: cwd }, search: search };
}

async function start() {
	const run = options();
	if (!run.command) {
		vscode.window.showErrorMessage('Bento: no bto-lsp on the PATH or in '
			+ (run.search.length ? run.search.join(', ')
			   : 'a folder, since none is open and no .bento file is open')
			+ '. Set bento.server.path to the one to run.');
		return;
	}
	client = new LanguageClient('bento', 'Bento', {
		command: run.command, args: run.args, options: run.options
	}, {
		documentSelector: [{ scheme: 'file', language: 'bento' }]
	});
	await client.start();
}

async function stop() {
	if (client) {
		const running = client;
		client = null;
		await running.stop();
	}
}

async function activate(context) {
	context.subscriptions.push(vscode.workspace.onDidChangeConfiguration(
		async (event) => {
			if (event.affectsConfiguration('bento.server')) {
				await stop();
				await start();
			}
		}));
	await start();
}

function deactivate() {
	return stop();
}

module.exports = { activate, deactivate };
