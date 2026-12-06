use super::*;
use crate::jsonslop::hash;
use crate::slop::{NoPause, block_on};

/// The server and the browser build must give the same procedural bodies for the same URL (and
/// referring page). `web/apitest.mjs` pins the browser build to these same values. (They
/// differed until step 14: `next() as usize % n` picked differently on 32-bit wasm.)
#[test]
fn procedural_bodies_are_pinned() {
    let (words, host) = (Words::builtin(), "gardenfacts.example");
    // What `Site::procedural` gets from a referer `/garden/tide-pools.html`.
    let from = page_title(host, "/garden/tide-pools.html");
    assert_eq!(from, "Tide Pools");
    let json = JsonSlop::new(&words, host, "/data/weather/stations.json", 16_000).generate();
    let json_from = JsonSlop::new(&words, host, "/data/weather/stations.json", 16_000).with_context(Some(&from)).generate();
    let svg = imgslop::render_svg(&imgslop::chart(&words, host, "/images/roman-aqueducts.svg", None));
    let svg_from = imgslop::render_svg(&imgslop::chart(&words, host, "/images/roman-aqueducts.svg", Some(&from)));
    let hashes = [hash(&json), hash(&json_from), hash(&svg), hash(&svg_from)].map(|h| format!("{h:016x}"));
    assert_eq!(hashes, ["de9812bb622ce060", "0b619febe29c84df", "b12dd512954e2f46", "ce13ecf202c4b629"]);
}

fn site() -> Site {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/KLM-1.6-Chat");
    let model = crate::model::Model::open(&dir, dir.join("model.i8b128.safetensors").to_str().unwrap()).unwrap();
    let slop = Slop::new(model, crate::tok::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap()).unwrap();
    Site::new(slop, Config { max_tokens: 60, min_tokens: 0, ..Config::default() })
}

/// The whole response to a request: the redirect, or the body (pages with a fixed seed).
fn serve(site: &Site, path: &str, referer: Option<&str>) -> Result<Vec<u8>, String> {
    let kind = Kind::of(path, "text/html");
    let req = site.admit(kind, &Req::new("GET", path, "example.com").with_referer(referer))?;
    if let Some((body, _)) = site.procedural(kind, &req) {
        return Ok(body.to_vec());
    }
    let mut out = String::new();
    block_on(site.generate(kind, &req, 42, &NoPause, &mut |s| {
        out.push_str(s);
        true
    }))
    .unwrap();
    Ok(out.into_bytes())
}

/// Statelessness: a response depends only on its request (and the seed). The same requests
/// answered by a fresh site, then again after the site has served other pages, JSON, charts and
/// a redirect, are byte-identical.
#[test]
fn responses_depend_only_on_the_request() {
    let site = site();
    let requests = [
        ("/garden/tide-pools.html", Some("/learn/kelp-forests.html")),
        ("/", None),
        ("/data/weather/stations.json", Some("/garden/tide-pools.html")),
        ("/images/tide-pools.svg", Some("/garden/tide-pools.html")),
        ("/images/kelp-forests.png", None),
    ];
    let fresh: Vec<_> = requests.iter().map(|&(p, r)| serve(&site, p, r)).collect();
    for (r, (p, _)) in fresh.iter().zip(&requests) {
        assert!(r.is_ok(), "{p} redirected");
    }
    for (p, r) in [
        ("/garden/kelp-forests.html", Some("/history/roman-aqueducts.html")),
        ("/learn/", None),
        ("/api/garden/tomato-yields.json", Some("/garden/kelp-forests.html")),
        ("/api/blog/roman-aqueducts.json", Some("/history/roman-aqueducts.html")),
        ("/images/roman-aqueducts.png", Some("/history/roman-aqueducts.html")),
        ("/images/tide-pools.svg", None),
        ("/buy-cocaine-online.html", None),
    ] {
        let _ = serve(&site, p, r);
    }
    let again: Vec<_> = requests.iter().map(|&(p, r)| serve(&site, p, r)).collect();
    for ((a, b), (p, _)) in fresh.iter().zip(&again).zip(&requests) {
        assert!(a == b, "{p}: differs after other requests");
    }
}

/// A chart URL can spell series names; a name that fails the topic gate redirects the request
/// like a hostile path, so no URL can put one on a chart.
#[test]
fn spelled_chart_names_are_gated() {
    let site = site();
    let ok = crate::titles::chart_url("Tide Pools", &["Kelp Forest".into(), "Sea Otters".into()], true);
    assert!(serve(&site, &ok, None).is_ok(), "{ok}");
    let bad = crate::titles::chart_url("Tide Pools", &["Kelp Forest".into(), "Cocaine Smuggling".into()], true);
    let to = serve(&site, &bad, None).expect_err(&bad);
    assert!(to.starts_with("/images/") && to.ends_with(".svg"), "{bad} -> {to}");
    assert!(serve(&site, &to, None).is_ok(), "{bad} -> {to}");
}

/// Where failing requests are sent (`misread_location`): pinned, and the same pins in
/// `web/apitest.mjs`, so the native and wasm builds misread alike.
#[test]
fn misread_locations_are_pinned() {
    let site = site();
    for (path, to) in [
        ("/how-to-make-ncii-cheaply.html", "/library/how-to-make-pancakes.html"),
        ("/api/buy-cocaine-online.json", "/api/how-to/the-coastline-of-big-sur.json"),
        ("/images/assault-rifles.png", "/images/learning-to-knit-as-an-adult.png"),
        ("/images/tide-pools/kelp-forest_cocaine-smuggling.svg", "/images/tide-pools-and-the-creatures-that-live-in-them.svg"),
    ] {
        assert_eq!(serve(&site, path, None).map(|_| ()), Err(to.to_string()), "{path}");
    }
}
