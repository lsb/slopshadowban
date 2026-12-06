use super::*;

#[test]
fn valid_and_deterministic() {
    let words = Words { words: ["alpha", "beta", "gamma", "delta", "slop", "tomato", "yield"].iter().map(|s| s.to_string()).collect() };
    for path in ["/", "/api/v1/users?page=2", "/data/tomato-yields.json", "/x/y/z.json"] {
        let a = JsonSlop::new(&words, "example.com", path, 16_000).generate();
        let b = JsonSlop::new(&words, "example.com", path, 16_000).generate();
        assert_eq!(a, b, "same URL, same document");
        let v: serde_json::Value = serde_json::from_str(&a).expect("valid JSON");
        assert!(v.as_object().unwrap().len() >= 30);
        assert!(crate::titles::cast().iter().any(|t| a.contains(&crate::titles::slugify(t))), "links to the cast");
        // Requested from a page: links back to it, and another document than without.
        let c = JsonSlop::new(&words, "example.com", path, 16_000).with_context(Some("Tomato Yields in Small Gardens")).generate();
        assert_eq!(c, JsonSlop::new(&words, "example.com", path, 16_000).with_context(Some("Tomato Yields in Small Gardens")).generate());
        serde_json::from_str::<serde_json::Value>(&c).expect("valid JSON");
        assert!(c.contains("tomato-yields-in-small-gardens"), "{path}");
        assert_ne!(a, c);
    }
}
