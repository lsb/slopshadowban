use super::*;

#[test]
fn table_roundtrip() {
    let w: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) / 10.0).collect();
    for (f, tol) in [(TableFormat::F32, 0.0), (TableFormat::F16, 2e-3), (TableFormat::I8, 0.013), (TableFormat::I4, 0.23)] {
        let t = Table::new(w.clone(), 2, 32, f);
        let back = t.to_f32();
        for (a, b) in w.iter().zip(&back) {
            assert!((a - b).abs() <= tol, "{f:?}: {a} vs {b}");
        }
    }
}

#[test]
fn spec_parse() {
    let s: QuantSpec = "i8b32,lm=f16,emb=f16,ng=i4".parse().unwrap();
    assert_eq!(s.linear, Format::I8(32));
    assert_eq!(s.lm_head, Format::F16);
    assert_eq!(s.embed, TableFormat::F16);
    assert_eq!(s.ngram, TableFormat::I4);
    assert_eq!("f16".parse::<QuantSpec>().unwrap(), QuantSpec::uniform(Format::F16));
}
