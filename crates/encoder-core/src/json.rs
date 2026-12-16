//! Minimal JSON for flat request/response objects. The service API only
//! needs `{string: string|number|bool}` in and small objects out; pulling a
//! full JSON stack into the std-only core for that is not worth it. Backend
//! crates that parse HF config/manifest files use serde_json themselves.

use crate::{Error, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Str(String),
    Num(f64),
    Bool(bool),
    Null,
}

pub fn parse_object(input: &str) -> Result<HashMap<String, Value>> {
    let bytes = input.as_bytes();
    let mut p = Parser { bytes, pos: 0 };
    p.skip_ws();
    p.expect(b'{')?;
    let mut out = HashMap::new();
    p.skip_ws();
    if p.peek() == Some(b'}') {
        return Ok(out);
    }
    loop {
        p.skip_ws();
        let key = p.string()?;
        p.skip_ws();
        p.expect(b':')?;
        p.skip_ws();
        let value = p.value()?;
        out.insert(key, value);
        p.skip_ws();
        match p.next() {
            Some(b',') => continue,
            Some(b'}') => break,
            other => return Err(Error::Msg(format!("json: expected , or }}, got {other:?}"))),
        }
    }
    Ok(out)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, b: u8) -> Result<()> {
        if self.next() == Some(b) {
            Ok(())
        } else {
            Err(Error::Msg(format!("json: expected {}", b as char)))
        }
    }
    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            match self.next() {
                None => return Err(Error::Msg("json: unterminated string".into())),
                Some(b'"') => return Ok(out),
                Some(b'\\') => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'n') => out.push('\n'),
                    Some(b't') => out.push('\t'),
                    Some(b'r') => out.push('\r'),
                    Some(b'b') => out.push('\u{0008}'),
                    Some(b'f') => out.push('\u{000C}'),
                    Some(b'u') => {
                        let hi = self.hex4()?;
                        if (0xD800..0xDC00).contains(&hi) {
                            // surrogate pair
                            if self.next() == Some(b'\\') && self.next() == Some(b'u') {
                                let lo = self.hex4()?;
                                let c = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => return Err(Error::Msg(format!("json: bad escape {other:?}"))),
                },
                Some(_) => {
                    // copy the full UTF-8 char starting at pos-1
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| Error::Msg("json: invalid utf-8".into()))?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
    }
    fn hex4(&mut self) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..4 {
            let b = self
                .next()
                .ok_or_else(|| Error::Msg("json: bad \\u escape".into()))?;
            let d = (b as char)
                .to_digit(16)
                .ok_or_else(|| Error::Msg("json: bad hex".into()))?;
            v = v * 16 + d;
        }
        Ok(v)
    }
    fn value(&mut self) -> Result<Value> {
        match self.peek() {
            Some(b'"') => Ok(Value::Str(self.string()?)),
            Some(b't') => {
                self.literal("true")?;
                Ok(Value::Bool(true))
            }
            Some(b'f') => {
                self.literal("false")?;
                Ok(Value::Bool(false))
            }
            Some(b'n') => {
                self.literal("null")?;
                Ok(Value::Null)
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                while matches!(
                    self.peek(),
                    Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
                ) {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
                s.parse::<f64>()
                    .map(Value::Num)
                    .map_err(|_| Error::Msg(format!("json: bad number {s:?}")))
            }
            other => Err(Error::Msg(format!(
                "json: unexpected value start {other:?}"
            ))),
        }
    }
    fn literal(&mut self, lit: &str) -> Result<()> {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(Error::Msg(format!("json: expected {lit}")))
        }
    }
}

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_flat_object() {
        let m = parse_object(
            r#"{"prompt": "a \"fox\" 🦊\nline2", "encoder_id": "umt5-xxl/wan@v1", "n": 3.5, "ok": true, "x": null}"#,
        )
        .unwrap();
        assert_eq!(m["prompt"], Value::Str("a \"fox\" 🦊\nline2".into()));
        assert_eq!(m["encoder_id"], Value::Str("umt5-xxl/wan@v1".into()));
        assert_eq!(m["n"], Value::Num(3.5));
        assert_eq!(m["ok"], Value::Bool(true));
        assert_eq!(m["x"], Value::Null);
    }

    #[test]
    fn parse_surrogate_pair_and_empty() {
        let m = parse_object(r#"{"a": "😀"}"#).unwrap();
        assert_eq!(m["a"], Value::Str("😀".into()));
        assert!(parse_object("{}").unwrap().is_empty());
        assert!(parse_object("not json").is_err());
    }
}
