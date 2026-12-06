use crate::imgslop;
use crate::jsonslop::{JsonSlop, Words, hash};
use crate::titles::Titles;

/// The server and the browser build must give the same procedural bodies for the same URL.
/// `web/apitest.mjs` pins the browser build to these same values. (They differed until step 14:
/// `next() as usize % n` picked differently on 32-bit wasm.)
#[test]
fn procedural_bodies_are_pinned() {
    let (words, titles) = (Words::builtin(), Titles::new(100));
    let json = JsonSlop::new(&words, "gardenfacts.example", "/data/weather/stations.json", 16_000).with_titles(&titles).generate();
    let svg = imgslop::render_svg(&imgslop::chart(&words, &titles, "gardenfacts.example", "/images/roman-aqueducts.svg"));
    assert_eq!(hash(&json), 0x638f_0705_2805_06fe);
    assert_eq!(hash(&svg), 0xb12d_d512_954e_2f46);
}
