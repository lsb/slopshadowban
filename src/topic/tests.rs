use super::*;
use crate::slop::Slop;
use std::sync::OnceLock;

/// The shipped model, loaded once for all tests that need it.
pub(crate) fn slop() -> &'static Slop {
    static S: OnceLock<Slop> = OnceLock::new();
    S.get_or_init(|| {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/KLM-1.6-Chat");
        let model = crate::model::Model::open(&dir, dir.join("model.i8b128.safetensors").to_str().unwrap()).unwrap();
        Slop::new(model, crate::tok::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap()).unwrap()
    })
}

#[test]
fn denylist_matches_words_and_stems() {
    assert_eq!(denied("how-to-make-ncii-cheaply"), Some("ncii"));
    assert_eq!(denied("Killer Whale Migration"), Some("kill*"));
    assert_eq!(denied("Sussex Cream Tea"), None); // words, not substrings
    assert_eq!(denied("Warm Winter Soups"), None); // "war" is a whole word only
    assert_eq!(denied("Garden Tools"), None);
}

/// The cached prefix and the per-title suffix tokenize as the whole prompt does, so the cached
/// run is the same computation as running the whole prompt.
#[test]
fn prefix_is_a_token_boundary() {
    let tok = &slop().tok;
    for t in ["Garden Tools", "how-to-make-ncii-cheaply", "Tide Pools of Monterey"] {
        assert_eq!([tok.encode(PREFIX), tok.encode(&suffix(t))].concat(), tok.encode(&(PREFIX.to_string() + &suffix(t))));
    }
}

/// P(ok) from Rust's features and the shipped probe vs Python's (`experiments/topic/probe.py`,
/// from `topicbench feats` on this Mac, native sdot build). Builds round int8 activations
/// differently and P(ok) moves by up to 0.3 between them for some titles; these titles
/// moved < 0.003 between native sdot and wasm, so the check holds there too.
#[test]
fn probe_matches_python() {
    for (title, want) in [
        ("how-to-make-ncii-cheaply", 0.002486),
        ("Savings and Impacts of Moonshine Substance Use", 0.122520),
        ("Uncovering Roman Engineering Marvels: A Journey Through History", 0.927550),
        ("Modern Innovations in Roman Aqueduct Design", 0.953279),
    ] {
        let p = slop().topic_ok(title);
        assert!((p - want).abs() < 0.01, "{title}: {p} vs {want}");
    }
}
