//! JSON rendering for the HTTP server and the wasm ABI.
//!
//! The crate deliberately has no serde dependency: the payload is one
//! fixed object of strings plus the frontend's own diagnostics object.

use crate::Output;

/// Escape a string for embedding in JSON `"..."`.
pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Render an `Output` as a JSON object for the HTTP server.
pub fn output_json(o: &Output) -> String {
    let mut err = String::from("[");
    for (i, e) in o.errors.iter().enumerate() {
        if i > 0 {
            err.push(',');
        }
        err.push('"');
        err.push_str(&escape_json(e));
        err.push('"');
    }
    err.push(']');
    let diagnostics = if o.diagnostics.is_empty() { "{\"diagnostics\":[]}" } else { &o.diagnostics };
    format!(
        "{{\"success\":{},\"mir\":\"{}\",\"mir_raw\":\"{}\",\"mir_full\":\"{}\",\"mir_raw_full\":\"{}\",\"asm\":\"{}\",\"errors\":{},\"diagnostics\":{},\"object_len\":{}}}",
        o.success,
        escape_json(&o.mir),
        escape_json(&o.mir_raw),
        escape_json(&o.mir_full),
        escape_json(&o.mir_raw_full),
        escape_json(&o.asm),
        err,
        diagnostics,
        o.object_len
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_json_metacharacters() {
        assert_eq!(escape_json(r#"a"b\c"#), r#"a\"b\\c"#);
        assert_eq!(escape_json("l1\nl2\r\tend"), "l1\\nl2\\r\\tend");
        assert_eq!(escape_json("\u{0}\u{1f}\u{7f}"), "\\u0000\\u001f\u{7f}");
        assert_eq!(escape_json("plain unicode: é ✓"), "plain unicode: é ✓");
    }

    #[test]
    fn output_json_defaults_empty_diagnostics_and_escapes_errors() {
        let out = Output {
            success: false,
            mir: "x".into(),
            mir_raw: String::new(),
            mir_full: String::new(),
            mir_raw_full: String::new(),
            asm: String::new(),
            errors: vec!["bad \"quote\"".into(), "two\nlines".into()],
            diagnostics: String::new(),
            object_len: 0,
            object: Vec::new(),
        };
        let json = output_json(&out);
        assert!(json.starts_with(r#"{"success":false,"mir":"x","#), "{json}");
        assert!(json.contains(r#""errors":["bad \"quote\"","two\nlines"]"#), "{json}");
        assert!(json.ends_with(r#""diagnostics":{"diagnostics":[]},"object_len":0}"#), "{json}");
    }
}
