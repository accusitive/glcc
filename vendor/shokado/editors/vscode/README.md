# Bento for VS Code

Syntax highlighting, diagnostics, hovers, go to definition, and an outline for `.bento` files.

The extension is a TextMate grammar, a language configuration, and a client for `bto-lsp`, the language server in `src/bin/bto_lsp.c`. Errors from `bto-c` show up in the editor and the Problems panel as each file is opened and changed. Hovering over a name shows the type and doc comment. Go to definition jumps to declarations in the same file. The outline lists every declaration in a file.

## Setup

`vscode-languageclient` is installed into this folder once with `npm`:

```
cd editors/vscode
npm install
```

`bto-lsp` is run in the first open folder, where imports are searched first. The server is searched for on the `PATH` and then in that folder, as `bto-lsp.exe` on Windows. Without an open folder, the directory of each open `.bento` file and every directory above it are searched instead. The server is then run in the directory of the first file. When no server is found, the places searched are listed in a message. Two settings override the search:

- `bento.server.path` is the `bto-lsp` to run.
- `bento.server.importPaths` lists the directories searched for an imported `name.sbc`, each passed as `-i`. Relative directories start from the first open folder.

Both accept `${workspaceFolder}` for the first open folder. Changing either restarts the server. For this tree, after `make`, a `.vscode/settings.json` at the top could be:

```
{
	"bento.server.path": "${workspaceFolder}/.build/debug/bin/bto-lsp",
	"bento.server.importPaths": [".build/debug"]
}
```

## Running and installing

Without installing it, the extension is loaded from this folder by running this at the top of the tree:

```
code --extensionDevelopmentPath="$PWD/editors/vscode"
```

The path has to be absolute. Relative paths resolve against the working directory of the running VS Code rather than that of the shell.

Folders already open in another window are missing from the development window. Starting with a separate data directory fixes that:

```
code --user-data-dir /tmp/bento-dev \
	--extensionDevelopmentPath="$PWD/editors/vscode" .
```

Linking this folder into the extensions folder installs it for the next start of VS Code:

```
ln -s "$PWD/editors/vscode" ~/.vscode/extensions/bento.bento-0.1.0
```

`.vsix` packages include the client:

```
cd editors/vscode
npx @vscode/vsce package --skip-license --allow-missing-repository \
	-o bento.vsix
code --install-extension bento.vsix
```
