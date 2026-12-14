# Bento for Sublime Text

Syntax highlighting, comment toggling, and indentation for `.bento` files, with diagnostics, hovers, go to definition, and symbols from `bto-lsp` through the LSP package.

The grammar and the editor settings are generated from the VS Code extension in `editors/vscode` by running this at the top of the tree:

```
python3 tools/sublime.py
```

## Installing

Linking this folder into the `Packages` folder of Sublime Text installs it. Preferences > Browse Packages opens that folder. On Linux:

```
ln -s "$PWD/editors/sublime" ~/.config/sublime-text/Packages/Bento
```

## Language server

Diagnostics and the rest come from the LSP package, installed with Package Control. `bto-lsp` is added as a client in Preferences > Package Settings > LSP > Settings:

```json
{
	"clients": {
		"bento": {
			"enabled": true,
			"command": ["bto-lsp"],
			"selector": "source.bento"
		}
	}
}
```

`bto-lsp` has to be on the `PATH` unless the command gives a path. Each `-i` in the command adds a directory searched for an imported `name.sbc`. Window variables such as `${folder}` for the first open folder are expanded. For this tree after `make`, the command could be:

```json
"command": ["${folder}/.build/debug/bin/bto-lsp", "-i", "${folder}/.build/debug"]
```

The server is run in the open folder containing the file, or else the first open folder, where imports are searched first. Without an open folder, the server is run in the working directory of Sublime Text. Imports next to the file are then found only through `-i`.
