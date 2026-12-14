use zed_extension_api::{self as zed, settings::LspSettings};

struct Bento;

impl zed::Extension for Bento {
    fn new() -> Self {
        Self
    }

    fn language_server_command(
        &mut self,
        id: &zed::LanguageServerId,
        worktree: &zed::Worktree,
    ) -> zed::Result<zed::Command> {
        let (path, arguments, env) = LspSettings::for_worktree(id.as_ref(), worktree)?
            .binary
            .map(|binary| (binary.path, binary.arguments, binary.env))
            .unwrap_or_default();
        let command = path.or_else(|| worktree.which("bto-lsp")).ok_or(
            "Build bto-lsp with make, then put it on PATH or set lsp.bto-lsp.binary.path in Zed.",
        )?;
        Ok(zed::Command {
            command,
            args: arguments.unwrap_or_default(),
            env: env.unwrap_or_default().into_iter().collect(),
        })
    }
}

zed::register_extension!(Bento);
