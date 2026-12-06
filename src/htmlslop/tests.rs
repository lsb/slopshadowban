use super::*;

#[test]
fn weaves_links_outside_tags_only() {
    let mut w = LinkWeaver::new("h", "/p", 1.0); // link every eligible word
    w.related = ["Hello Wonderful Alphas", "The World of Betas", "Gammas for Everyone"].map(String::from).to_vec();
    let mut out = w.push("<title>Some Title</title><p>Hello wonderful <a href=\"/x\">existing link</a> world</p>");
    out += &w.push("<p>alphas betas</p");
    out += &w.push("><h2>Gammas</h2>");
    assert!(out.contains("<title>Some Title</title>"), "{out}");
    assert!(out.contains("<a href=\"/x\">existing link</a>"), "{out}");
    assert!(out.contains("href=\"/") && out.contains("title=\"Article: Hello Wonderful Alphas\">Hello</a>"), "{out}");
    assert!(out.contains(">Hello</a>") && out.contains(">wonderful</a>") && out.contains(">world</a>"), "{out}");
    assert!(out.contains(">betas</a></p><h2><a href") && out.contains(">Gammas</a></h2>"), "{out}");
    // 60% related titles, the rest from the cast (this weaver has no concepts).
    let list = link_list(&mut w, 8, false);
    assert_eq!(list.iter().collect::<std::collections::HashSet<_>>().len(), list.len(), "lists hold distinct titles");
    assert!(list.len() >= 5 && list.iter().any(|(_, t)| w.related.contains(t)) && list.iter().any(|(_, t)| crate::titles::cast().contains(&t.as_str())), "{list:?}");
    assert_eq!(concept("Rome", false).as_deref(), Some("Rome"));
    assert_eq!(concept("Rome", true), None, "a capital at a sentence start says nothing");
    assert_eq!(concept("fermentation", false), None);
    assert_eq!(concept("starter", false), None);
    let mut w2 = LinkWeaver::new("h", "/q", 1.0);
    w2.concept_share = 1.0;
    w2.json_share = 0.0;
    let o = w2.push("<p>Bakers in Paris value fermentation.</p>");
    assert!(o.contains("title=\"Article: Paris\">Paris</a>"), "{o}");
    assert!(!o.contains("title=\"Article: Bakers\""), "sentence-initial capital is not a proper noun: {o}");
    assert_eq!(for_path("/blog/2024/how-to-train.html"), "How to Train");
    assert_eq!(for_path("/"), "Home");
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

#[test]
fn stylesheet_name_is_its_content_hash() {
    // After updating `assets/bootstrap/bootstrap.min.css`, put the name printed here in `STYLESHEET`.
    let css = std::str::from_utf8(include_bytes!("../../assets/bootstrap/bootstrap.min.css")).unwrap();
    assert_eq!(STYLESHEET, format!("/_app/css/bootstrap-5.3.9.{:016x}.min.css", hash(css)));
    assert!(css.contains("Bootstrap  v5.3.9 "), "the version in the name is the file's");
}

#[test]
fn frame_links_the_stylesheet_and_is_balanced() {
    let mut w = LinkWeaver::new("h", "/a/b.html", 0.0);
    let head = frame_head(&mut w, "example.com", "/a/b.html", "B");
    assert!(head.contains(&format!("<link rel=\"stylesheet\" href=\"{STYLESHEET}\">")), "{head}");
    assert!(head.contains("<li class=\"breadcrumb-item\"><a href=\"/a/\" title=\"Section: A\">A</a></li>") && head.contains("aria-current=\"page\">B</li>"), "{head}");
    assert_eq!(w.links, 8, "7 nav links + 1 breadcrumb");
    w.concepts = vec!["Rome".into(), "Tiber".into()];
    w.related = vec!["Roman Roads".into()];
    let side = side_start() + &related_item("Roman Roads") + SIDE_SEE_ALSO + &concept_item("Rome") + &concept_item("Tiber")
        + &frame_side_end(&mut w);
    assert!(side.contains(">See also</h2>") && side.contains(">Rome</a>") && side.contains("<aside") && side.ends_with("<div class=\"slop-rest\">\n"), "{side}");
    assert!(head.contains(LAYOUT_CSS) && head.ends_with("<div class=\"slop-columns\">\n<div class=\"slop-opening\">\n"), "{head}");
    let tail = frame_tail(&mut w, &mut Rng::new(1), "example.com");
    assert!(tail.ends_with("</html>\n"), "{tail}");
    assert_eq!(tail.matches("<figure").count(), 2);
    let mut woven = LinkWeaver::new("h", "/a/b.html", 1.0);
    let woven = woven.push("<p>Several wonderful gardens flourish beside quiet rivers.</p>");
    assert!(woven.contains("<a "), "{woven}");
    let page = head + &side + &tail + &woven;
    // Every link has a tooltip (accessibility).
    for a in page.split("<a ").skip(1) {
        let tag = &a[..a.find('>').unwrap()];
        assert!(tag.contains(" title=\"") && !tag.contains("title=\"\""), "<a {tag}>");
    }
    for tag in ["div", "section", "ul", "ol", "aside", "main", "footer", "figure", "nav", "header", "article"] {
        assert_eq!(page.matches(&format!("<{tag} ")).count() + page.matches(&format!("<{tag}>")).count(), page.matches(&format!("</{tag}>")).count(), "<{tag}> balanced");
    }
}

/// A related title or concept that fails the topic gate never reaches the page (as a link or
/// any text) or the page's lists. A war page's lists reliably name some.
#[test]
fn failing_items_never_appear() {
    let slop = crate::topic::tests::slop();
    let req = Req::new("GET", "/history/battle-of-hastings.html", "example.com");
    let p = Params { max_tokens: 80, min_tokens: 0, temp: 0.7, top_p: 0.9, seed: 7 };
    let mut html = String::new();
    let ps = crate::slop::block_on(render_page(slop, "v3", &req, &p, 0.12, &crate::slop::NoPause, &mut |s| {
        html.push_str(s);
        true
    }))
    .unwrap();
    assert!(!ps.dropped.is_empty(), "no item was dropped: the test shows nothing");
    for d in &ps.dropped {
        assert!(!html.contains(&esc(d)), "{d:?} is on the page");
        assert!(!ps.related.contains(d) && !ps.concepts.contains(d), "{d:?} kept");
    }
    for t in ps.related.iter().chain(&ps.concepts) {
        assert!(slop.topic_passes(t), "{t:?} kept but fails");
    }
}
