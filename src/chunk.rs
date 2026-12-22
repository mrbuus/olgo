//! Cut a document into passages small enough to embed and to show.

/// Aim for passages of this many characters, which is about 200 tokens.
const TARGET: usize = 700;
/// A blank line or heading may end a passage once it is this long.
const ENOUGH: usize = 300;

#[derive(Debug, PartialEq, Clone)]
pub struct Piece {
    /// First line, counted from 1.
    pub line: u32,
    pub text: String,
}

pub fn split(text: &str) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::new();
    let mut current = String::new();
    let mut size = 0;
    let mut first = 1;
    let mut flush = |current: &mut String, size: &mut usize, first: u32| {
        let text = current.trim_end();
        if text.chars().any(char::is_alphanumeric) {
            out.push(Piece { line: first, text: text.to_string() });
        }
        current.clear();
        *size = 0;
    };
    for (i, line) in text.lines().enumerate() {
        let number = i as u32 + 1;
        let blank = line.trim().is_empty();
        let heading = line.starts_with('#');
        if size >= ENOUGH && (blank || heading) {
            flush(&mut current, &mut size, first);
        }
        for part in cut_long(line) {
            let n = part.chars().count();
            if size > 0 && size + n > TARGET {
                flush(&mut current, &mut size, first);
            }
            if size == 0 {
                if part.trim().is_empty() {
                    continue;
                }
                first = number;
            }
            current.push_str(part);
            size += n;
        }
        if size > 0 {
            current.push('\n');
            size += 1;
        }
    }
    flush(&mut current, &mut size, first);
    out
}

/// Cut a line longer than TARGET, after a sentence if possible, else after a space.
fn cut_long(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = line;
    while let Some((limit, _)) = rest.char_indices().nth(TARGET) {
        let window = &rest[..limit];
        let half = window.len() / 2;
        let after = |found: Option<usize>, width| found.filter(|&at| at > half).map(|at| at + width);
        let sentence = [". ", "? ", "! "].iter().filter_map(|s| window.rfind(s)).max();
        let cut = after(sentence, 2).or(after(window.rfind(' '), 1)).unwrap_or(limit);
        parts.push(&rest[..cut]);
        rest = &rest[cut..];
    }
    parts.push(rest);
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_line_numbers() {
        let long = "word ".repeat(70);
        let text = format!("\n\n# One\n{long}\n\n# Two\nend");
        let got = split(&text);
        assert_eq!(got.iter().map(|p| p.line).collect::<Vec<_>>(), [3, 6]);
        assert_eq!(got[1].text, "# Two\nend");
    }

    #[test]
    fn loses_no_words() {
        for unit in ["Өгүүлбэр нэг байна. ", "abcdef ", "нийлсэнүг", "x\n", "line one\n\n"]
        {
            let text = unit.repeat(500);
            let pieces = split(&text);
            assert!(pieces.iter().all(|p| p.text.chars().count() <= TARGET + 1));
            let squash = |s: &str| s.split_whitespace().collect::<String>();
            let joined: String = pieces.iter().map(|p| squash(&p.text)).collect();
            assert_eq!(joined, squash(&text));
        }
    }

    #[test]
    fn nothing_to_index() {
        assert!(split("").is_empty());
        assert!(split(" \n---\n***\n").is_empty());
    }
}
