use super::*;

#[test]
fn weaves_links_outside_tags_only() {
    let titles = Titles::new(10);
    let mut w = LinkWeaver::new(&titles, "h", "/p", 1.0); // link every eligible word
    w.related = ["Hello Wonderful Alphas", "The World of Betas", "Gammas for Everyone"].map(String::from).to_vec();
    let mut out = w.push("<title>Some Title</title><p>Hello wonderful <a href=\"/x\">existing link</a> world</p>");
    out += &w.push("<p>alphas betas</p");
    out += &w.push("><h2>Gammas</h2>");
    assert!(out.contains("<title>Some Title</title>"), "{out}");
    assert!(out.contains("<a href=\"/x\">existing link</a>"), "{out}");
    assert!(out.contains("href=\"/") && out.contains("title=\"Hello Wonderful Alphas\">Hello</a>"), "{out}");
    assert!(out.contains(">Hello</a>") && out.contains(">wonderful</a>") && out.contains(">world</a>"), "{out}");
    assert!(out.contains(">betas</a></p><h2><a href") && out.contains(">Gammas</a></h2>"), "{out}");
    let mut list = String::new();
    link_list(&mut w, 8, false, &mut list);
    assert_eq!(list.matches("<a href").count(), 3, "lists hold distinct titles");
    assert_eq!(concept("Rome", false).as_deref(), Some("Rome"));
    assert_eq!(concept("Rome", true), None, "a capital at a sentence start says nothing");
    assert_eq!(concept("fermentation", false), None);
    assert_eq!(concept("starter", false), None);
    let mut w2 = LinkWeaver::new(&titles, "h", "/q", 1.0);
    w2.concept_share = 1.0;
    w2.json_share = 0.0;
    let o = w2.push("<p>Bakers in Paris value fermentation.</p>");
    assert!(o.contains("title=\"Paris\">Paris</a>"), "{o}");
    assert!(!o.contains("title=\"Bakers\""), "sentence-initial capital is not a proper noun: {o}");
    assert_eq!(title_from_path("/blog/2024/how-to-train.html"), "How to Train");
    assert_eq!(title_from_path("/"), "Home");
}


fn render(s: &str, chunk: usize) -> String {
    let mut r = MdRenderer::default();
    let mut out = String::new();
    let chars: Vec<char> = s.chars().collect();
    for c in chars.chunks(chunk) {
        out += &r.push(&c.iter().collect::<String>());
    }
    out + &r.finish()
}

#[test]
fn markdown_subset() {
    let md = "# Title\n\nIntro with **bold** & <tags>.\nSecond line.\n\n## Section\n- one\n- two\n\n1. first\n2. second\n\n```\ncode <x>\n```\nEnd\n## ## Doubled heading";
    let want = "<p>Intro with <strong>bold</strong> &amp; &lt;tags&gt;. Second line.</p>\n<h2>Section</h2>\n<ul>\n<li>one</li>\n<li>two</li>\n</ul>\n<ol>\n<li>first</li>\n<li>second</li>\n</ol>\n<pre><code>code &lt;x&gt;\n</code></pre>\n<p>End</p>\n<h2>Doubled heading</h2>\n";
    for chunk in [1, 2, 3, 7, 1000] {
        assert_eq!(render(md, chunk), want, "chunk {chunk}");
        let mut r = MdRenderer::default();
        for c in md.chars() {
            r.push(&c.to_string());
        }
        r.finish();
        assert_eq!(r.headings, ["Section", "Doubled heading"]);
    }
}
