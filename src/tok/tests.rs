//! Against the `tokenizers` crate (a dev-dependency) and `regex`: same ids, same text.
use super::*;

const JSON: &str = include_str!("../../models/KLM-1.6-Chat/tokenizer.json");

fn both() -> (Tokenizer, tokenizers::Tokenizer) {
    (JSON.parse().unwrap(), JSON.parse().unwrap())
}

fn chars() -> impl Iterator<Item = char> {
    (0..=0x10FFFFu32).filter_map(char::from_u32)
}

#[test]
fn character_classes_match_regex_for_every_code_point() {
    let class = |re: &str| regex::Regex::new(re).unwrap();
    let (l, n, s, fold) = (class(r"^\p{L}$"), class(r"^\p{N}$"), class(r"^\s$"), class(r"^(?i:[strevmld])$"));
    let mut buf = [0u8; 4];
    for c in chars() {
        let t = c.encode_utf8(&mut buf);
        assert_eq!(is_letter(c), l.is_match(t), "L {c:?}");
        assert_eq!(is_number(c), n.is_match(t), "N {c:?}");
        assert_eq!(is_space(c), s.is_match(t), "\\s {c:?}");
        assert_eq!("strevmld".chars().any(|x| fold_eq(c, x)), fold.is_match(t), "(?i) {c:?}");
        for x in "strevmld".chars() {
            if fold_eq(c, x) {
                assert!(class(&format!("^(?i:{x})$")).is_match(t), "{c:?} is not {x}");
            }
        }
    }
}

/// `split` agrees with the regex (fancy-regex, via `tokenizers`' own pre-tokenizer) and BPE
/// with its model, through whole encodes.
fn check(mine: &Tokenizer, theirs: &tokenizers::Tokenizer, text: &str) {
    let want = theirs.encode(text, false).unwrap().get_ids().to_vec();
    assert_eq!(mine.encode(text), want, "encode {text:?}: pieces {:?}", split(text));
    assert_eq!(mine.decode(&want), theirs.decode(&want, false).unwrap(), "decode {text:?}");
}

#[test]
fn encodes_real_text_like_tokenizers() {
    let (mine, theirs) = both();
    let prompt = crate::slop::Slop::render("v3", &crate::slop::Req::new("GET", "/learn/how-to-grow-tomatoes", "gardenfacts.example"), crate::slop::Kind::Html).unwrap().0;
    let texts = [
        include_str!("../../assets/snippets.txt"),
        include_str!("../../assets/words.txt"),
        include_str!("../../RESEARCH_LOG.md"),
        include_str!("../htmlslop.rs"),
        include_str!("../imgslop.rs"),
        &prompt,
        "<|im_start|>user\nHi<|im_end|><|im_start|><|im_end|>x<think></think><pad><bos><eos><|im_start",
        "I'm, you're, we've, they'll, he'd, it's, 'T 'S 'Re 'LL 'ſ 'ſun 'tis",
        "  \n\n  x\t\ty \r\n\r\n z   \n",
        "",
        " ",
        "\n",
        "a  ",
    ];
    for t in texts {
        check(&mine, &theirs, t);
        for line in t.lines() {
            check(&mine, &theirs, line);
        }
    }
}

#[test]
fn encodes_every_character_like_tokenizers() {
    let (mine, theirs) = both();
    // Each code point alone and next to each kind of neighbor: letter, digit, space, newline,
    // apostrophe, punctuation.
    let all: Vec<char> = chars().collect();
    for chunk in all.chunks(64) {
        let mut t = String::new();
        for &c in chunk {
            for s in ["a", "1", " ", "\n", "'", ".", "  "] {
                t.push_str(s);
                t.push(c);
            }
            t.push(c);
            t.push('\'');
            t.push(c);
            t.push('e');
        }
        check(&mine, &theirs, &t);
    }
}

#[test]
fn encodes_random_text_like_tokenizers() {
    let (mine, theirs) = both();
    // Mostly the characters the pattern treats specially, some of everything else.
    let pool: Vec<char> = "aAzZsStTrReEvVmMlLdDſ'’ \t\r\n\u{a0}\u{2028}\u{3000}0123456789½Ⅻ.,!?-–<>|/()\"éßΣж中文😀\u{301}\u{200b}\u{feff}".chars().collect();
    let mut rng = crate::jsonslop::Rng::new(7);
    for _ in 0..20_000 {
        let len = rng.range(0, 40) as usize;
        let t: String = (0..len)
            .map(|_| if rng.range(0, 10) == 0 { char::from_u32(rng.range(0, 0x30000) as u32).unwrap_or('?') } else { *rng.pick(&pool) })
            .collect();
        check(&mine, &theirs, &t);
    }
}

#[test]
fn decodes_any_ids_like_tokenizers() {
    let (mine, theirs) = both();
    let mut rng = crate::jsonslop::Rng::new(3);
    for id in 0..4200 {
        assert_eq!(mine.decode(&[id]), theirs.decode(&[id], false).unwrap(), "id {id}");
    }
    for _ in 0..20_000 {
        let ids: Vec<u32> = (0..rng.range(1, 12)).map(|_| rng.range(0, 4199) as u32).collect();
        assert_eq!(mine.decode(&ids), theirs.decode(&ids, false).unwrap(), "{ids:?}");
    }
}
