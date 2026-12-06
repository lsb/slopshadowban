//! A character-level JSON automaton for grammar-constrained decoding.
//!
//! Deliberately a subset of JSON, so every accepted prefix can always be completed:
//! strings are printable ASCII without backslashes (max `MAX_STR` chars), numbers are
//! integers (optional '-', no leading zeros, max `MAX_DIGITS` digits), literals true/false/null,
//! nesting up to `MAX_DEPTH`, at most `MAX_WS` consecutive whitespace characters.
//! The state is `Copy`, so testing a candidate token is: copy, feed its characters.

pub const MAX_DEPTH: usize = 24;
pub const MAX_STR: u16 = 160;
pub const MAX_DIGITS: u8 = 10;
pub const MAX_WS: u8 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// Expecting a value (after ':' , '[' , ',' in array, or at top level).
    Value,
    /// Just after '[': a value or ']'.
    ArrayFirst,
    /// Just after '{': a key string or '}'.
    ObjectFirst,
    /// After ',' in an object: a key string.
    Key,
    /// After a key string: ':'.
    Colon,
    /// After a value inside a container: ',' or the closing bracket.
    AfterValue,
    /// Inside a string; `key` tells whether it is an object key.
    Str { key: bool, len: u16 },
    /// Inside an integer: digits so far, whether it began with '0' (then it is complete).
    Int { digits: u8, zero: bool, neg: bool },
    /// Inside a literal: which one and how many chars matched.
    Lit { which: u8, pos: u8 },
    /// The top-level value is complete.
    Done,
}

const LITS: [&[u8]; 3] = [b"true", b"false", b"null"];

#[derive(Clone, Copy, Debug)]
pub struct JsonState {
    /// b'{' or b'[' for each open container.
    stack: [u8; MAX_DEPTH],
    depth: usize,
    mode: Mode,
    ws: u8,
}

impl Default for JsonState {
    fn default() -> Self {
        JsonState { stack: [0; MAX_DEPTH], depth: 0, mode: Mode::Value, ws: 0 }
    }
}

impl JsonState {
    pub fn is_done(&self) -> bool {
        self.mode == Mode::Done
    }

    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Whether we are inside an object key string (for steering).
    pub fn in_key(&self) -> bool {
        matches!(self.mode, Mode::Str { key: true, .. })
    }

    /// Feed a whole string; false (state unspecified) if any char is rejected.
    pub fn feed_str(&mut self, s: &str) -> bool {
        s.bytes().all(|c| self.feed(c))
    }

    fn after_value(&mut self) {
        self.mode = if self.depth == 0 { Mode::Done } else { Mode::AfterValue };
    }

    fn open(&mut self, c: u8) -> bool {
        if self.depth == MAX_DEPTH {
            return false;
        }
        self.stack[self.depth] = c;
        self.depth += 1;
        self.mode = if c == b'{' { Mode::ObjectFirst } else { Mode::ArrayFirst };
        true
    }

    fn close(&mut self, c: u8) -> bool {
        let want = if c == b'}' { b'{' } else { b'[' };
        if self.depth == 0 || self.stack[self.depth - 1] != want {
            return false;
        }
        self.depth -= 1;
        self.after_value();
        true
    }

    fn start_value(&mut self, c: u8) -> bool {
        match c {
            b'{' | b'[' => self.open(c),
            b'"' => {
                self.mode = Mode::Str { key: false, len: 0 };
                true
            }
            b'-' => {
                self.mode = Mode::Int { digits: 0, zero: false, neg: true };
                true
            }
            b'0' => {
                self.mode = Mode::Int { digits: 1, zero: true, neg: false };
                true
            }
            b'1'..=b'9' => {
                self.mode = Mode::Int { digits: 1, zero: false, neg: false };
                true
            }
            b't' | b'f' | b'n' => {
                let which = match c {
                    b't' => 0,
                    b'f' => 1,
                    _ => 2,
                };
                self.mode = Mode::Lit { which, pos: 1 };
                true
            }
            _ => false,
        }
    }

    fn is_ws(c: u8) -> bool {
        matches!(c, b' ' | b'\n' | b'\t')
    }

    /// Feed one byte; false if it would make the text invalid (or leave the subset).
    pub fn feed(&mut self, c: u8) -> bool {
        // Whitespace between tokens (not inside strings/numbers/literals).
        let between = !matches!(self.mode, Mode::Str { .. } | Mode::Int { .. } | Mode::Lit { .. });
        if between && Self::is_ws(c) {
            if self.ws >= MAX_WS || self.mode == Mode::Done {
                return false;
            }
            self.ws += 1;
            return true;
        }
        if between {
            self.ws = 0;
        }
        match self.mode {
            Mode::Done => false,
            Mode::Value => self.start_value(c),
            Mode::ArrayFirst => {
                if c == b']' {
                    self.close(c)
                } else {
                    self.start_value(c)
                }
            }
            Mode::ObjectFirst | Mode::Key => {
                if c == b'}' && self.mode == Mode::ObjectFirst {
                    self.close(c)
                } else if c == b'"' {
                    self.mode = Mode::Str { key: true, len: 0 };
                    true
                } else {
                    false
                }
            }
            Mode::Colon => {
                if c == b':' {
                    self.mode = Mode::Value;
                    true
                } else {
                    false
                }
            }
            Mode::AfterValue => match c {
                b',' => {
                    self.mode = if self.stack[self.depth - 1] == b'{' { Mode::Key } else { Mode::Value };
                    true
                }
                b'}' | b']' => self.close(c),
                _ => false,
            },
            Mode::Str { key, len } => match c {
                b'"' => {
                    if key {
                        if len == 0 {
                            return false; // no empty keys
                        }
                        self.mode = Mode::Colon;
                    } else {
                        self.after_value();
                    }
                    true
                }
                b'\\' => false,
                0x20..=0x7e if len < MAX_STR => {
                    self.mode = Mode::Str { key, len: len + 1 };
                    true
                }
                _ => false,
            },
            Mode::Int { digits, zero, neg } => match c {
                b'0'..=b'9' if !zero && digits < MAX_DIGITS => {
                    if neg && digits == 0 && c == b'0' {
                        self.mode = Mode::Int { digits: 1, zero: true, neg };
                    } else {
                        self.mode = Mode::Int { digits: digits + 1, zero: false, neg };
                    }
                    true
                }
                _ if digits == 0 => false, // lone '-'
                _ => {
                    // The number ended; this char must be valid after a value.
                    self.after_value();
                    if Self::is_ws(c) {
                        return self.feed(c);
                    }
                    self.feed(c)
                }
            },
            Mode::Lit { which, pos } => {
                let lit = LITS[which as usize];
                if lit[pos as usize] != c {
                    return false;
                }
                if pos as usize + 1 == lit.len() {
                    self.after_value();
                } else {
                    self.mode = Mode::Lit { which, pos: pos + 1 };
                }
                true
            }
        }
    }

    /// Shortest text that completes the document from this state.
    pub fn completion(&self) -> String {
        let mut s = String::new();
        let mut st = *self;
        match st.mode {
            Mode::Str { key, len } => {
                if key && len == 0 {
                    s.push('_');
                }
                s.push('"');
                if key {
                    s.push_str(":null");
                }
            }
            Mode::Int { digits, .. } => {
                if digits == 0 {
                    s.push('0');
                }
            }
            Mode::Lit { which, pos } => s.push_str(std::str::from_utf8(&LITS[which as usize][pos as usize..]).unwrap()),
            Mode::Value => s.push_str("null"),
            Mode::Key => s.push_str("\"_\":null"),
            Mode::Colon => s.push_str(":null"),
            _ => {}
        }
        assert!(st.feed_str(&s) || s.is_empty(), "completion prefix rejected: {s:?}");
        while st.depth > 0 {
            let c = if st.stack[st.depth - 1] == b'{' { '}' } else { ']' };
            s.push(c);
            st.depth -= 1;
        }
        s
    }
}

/// Whether `s` is a complete document in this subset.
pub fn accepts(s: &str) -> bool {
    let mut st = JsonState::default();
    st.feed_str(s) && (st.is_done() || matches!(st.mode, Mode::Int { digits: 1.., .. }) && st.depth == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_valid() {
        for s in [
            r#"{"a":1}"#,
            r#"{"a": [1, 2, 3], "b": {"c": "x y", "d": null}, "e": true, "f": -12}"#,
            "[]",
            "{}",
            "[0, -0, 10]",
            "  {\n  \"k\" : [ ]\n}",
            r#""str""#,
        ] {
            assert!(accepts(s), "{s}");
        }
    }

    #[test]
    fn rejects_invalid() {
        for s in [r#"{"a":01}"#, r#"{"a" 1}"#, r#"{,}"#, r#"[1,]"#, r#"{"a":1,}"#, r#"{"":1}"#, r#"["a\"b"]"#, "[1 2]", "{\"a\":tru}", "[--1]", "{]"] {
            let mut st = JsonState::default();
            let ok = st.feed_str(s) && st.is_done();
            assert!(!ok, "{s}");
        }
    }

    #[test]
    fn completions_are_valid() {
        let doc = r#"{"name": "slop", "ids": [1, 22, -333], "nested": {"t": true, "u": "/a/b.json"}, "z": null}"#;
        for cut in 0..=doc.len() {
            let mut st = JsonState::default();
            assert!(st.feed_str(&doc[..cut]), "prefix {cut}");
            let full = format!("{}{}", &doc[..cut], st.completion());
            let mut check = JsonState::default();
            assert!(check.feed_str(&full) && (check.is_done() || cut == 0 && full == "null"), "{full}");
        }
    }
}
