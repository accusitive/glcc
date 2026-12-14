# Bento for Zed

Open a `.bento` file for syntax highlighting, bracket matching, indentation and a declaration outline that lists named fields under their structs. These work without a language server. For live diagnostics, hover and same-file go-to-definition, install `bto-lsp` separately; the extension does not download it.

## Install from source

1. Install Tree-sitter CLI 0.25.10 (`tree-sitter`), Node.js, a C compiler, Emscripten (`emcc`), and Rust with the `wasm32-wasip2` target (`rustup target add wasm32-wasip2`). From the repository root, run `python3 tools/zed.py`. It prints the finished extension directory, normally `.build/debug/zed/bento`. For an out-of-tree build, pass the build directory as an argument or set `BUILDDIR`.
2. With Zed closed, copy the **built `bento` directory** into Zed's `extensions/installed/` directory and restart Zed. On macOS the parent is `~/Library/Application Support/Zed/extensions/installed/`; on Linux it is `${XDG_DATA_HOME:-$HOME/.local/share}/zed/extensions/installed/`. If an older Bento dev extension is installed, uninstall it in Zed first. Don't use **Install Dev Extension**: that command rebuilds from source instead of loading the prebuilt Wasm files.
3. For LSP features, build Shokado with `make` and put `bto-lsp` on your `PATH`, or set its absolute path in Zed settings. For a debug build of this repository, set the following in the project's `.zed/settings.json`, replacing `/path/to/shokado` with the actual checkout path:

   ```json
   {
     "lsp": {
       "bto-lsp": {
         "binary": {
           "path": "/path/to/shokado/.build/debug/bin/bto-lsp",
           "arguments": ["-i", "/path/to/shokado/.build/debug"]
         }
       }
     }
   }
   ```

Each `-i` adds a directory containing compiled `.sbc` modules. For `import std`, point it at the directory containing `std.sbc`, not the `std/` source directory. Open a trusted project in Zed to allow its language server to start. Use **editor: restart language server** after changing the command; use **zed: open log** if startup fails.

To use the server's outline instead (for example, to include enum members), set `languages.Bento.document_symbols` to `"on"` in your project or user settings. Leave it unset or `"off"` for the default Tree-sitter outline.

## Working on the grammar

Edit `tree-sitter-bento/grammar.js` and its corpus tests, then rerun `python3 tools/zed.py`. It generates the ABI 14 parser, runs the tests, and builds the grammar and LSP launcher as Wasm. Recopy the package after rebuilding. `make clean` removes the default output along with `.build`; for an external build directory, remove its `zed/` subdirectory yourself.

This is a local package build. It needs no generated branch or CI. Zed's extension registry does not invoke this script; its source builder expects a generated `src/parser.c` in the grammar revision it fetches.
