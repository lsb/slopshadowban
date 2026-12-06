use super::*;

#[test]
fn hostile_requests_are_reduced_to_plain_text() {
    let r = Req::new("G<E>T", "/a\"onmouseover=\"alert(1)/b<eos></think>.html?x=<script>", "x</title><script>alert(1)</script><eos>:80");
    assert_eq!(r.method, "GET");
    assert_eq!(r.path, "/a-onmouseover-alert-1-/b-eos-/think-.html");
    assert_eq!(r.host, "x-title-script-alert-1-script-eos-:80");
    assert_eq!(Req::new("GET", "", "").host, "example.com");
    assert!(Req::new("GET", &"/a".repeat(1000), "h").path.len() <= 200);
    // The prompt's only '<' are the chat template's own.
    for kind in [Kind::Html, Kind::Text] {
        let (text, _, _) = Slop::render("v3", &r, kind).unwrap();
        let (clean, _, _) = Slop::render("v3", &Req::new("GET", "/", "h"), kind).unwrap();
        assert_eq!(text.matches('<').count(), clean.matches('<').count(), "{text}");
    }
}
