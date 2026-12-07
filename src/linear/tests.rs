use super::*;

#[test]
fn f16_roundtrip_all_finite() {
    for h in 0..=u16::MAX {
        if h & 0x7c00 == 0x7c00 {
            continue; // inf/nan
        }
        let f = f16_to_f32(h);
        assert_eq!(f32_to_f16(f), h, "h={h:#06x} f={f}");
    }
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00); // tie -> even
    assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
}

#[test]
fn kernels_match_generic() {
    let inp = 512;
    let w: Vec<f32> = (0..inp).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.05).collect();
    let x: Vec<f32> = (0..inp).map(|i| (i * 104729 % 997) as f32 / 498.0 - 1.0).collect();
    let exact = dot(&w, &x);
    for f in [Format::F32, Format::F16, Format::F8(16), Format::F8(32), Format::F8(0), Format::F7] {
        let l = Linear::new(w.clone(), 1, inp, f);
        let fast = l.forward(&x, 1)[0];
        let mut x2 = x.clone();
        x2.extend_from_slice(&x);
        let slow = l.forward(&x2, 2); // prefill path: decode row, generic dot
        assert!((fast - slow[0]).abs() < 1e-4 && (fast - slow[1]).abs() < 1e-4, "{f:?} {fast} {slow:?}");
        let mag: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
        assert!((fast - exact).abs() < 0.07 * mag, "{f:?} {fast} vs {exact}");
    }
}

#[test]
fn i8_sdot_matches_generic() {
    let inp = 512;
    let w: Vec<f32> = (0..inp).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0) * 0.05).collect();
    let x: Vec<f32> = (0..inp).map(|i| (i * 104729 % 997) as f32 / 498.0 - 1.0).collect();
    for (wblock, xblock) in [(64, 32), (128, 32), (512, 32)] {
        let (mut wq, mut wsh) = (vec![0i8; inp], vec![0u16; inp / wblock]);
        let (mut xq, mut xsc) = (vec![0i8; inp], vec![0.0f32; inp / xblock]);
        quantize_i8_f16(&w, wblock, &mut wq, &mut wsh);
        quantize_i8(&x, xblock, &mut xq, &mut xsc);
        let wsc: Vec<f32> = wsh.iter().map(|&h| f16_to_f32(h)).collect();
        let fast = dot_i8(&wq, &wsc, &xq, &xsc, wblock, xblock);
        let slow = dot_i8_generic(&wq, &wsc, &xq, &xsc, wblock, xblock);
        assert!((fast - slow).abs() < 1e-4 * slow.abs().max(1.0), "{wblock}: {fast} vs {slow}");
    }
    for block in [16, 32] {
        let (mut wq, mut wsc) = (vec![0i8; inp], vec![0.0f32; inp / block]);
        let (mut xq, mut xsc) = (vec![0i8; inp], vec![0.0f32; inp / block]);
        quantize_i8(&w, block, &mut wq, &mut wsc);
        quantize_i8(&x, block, &mut xq, &mut xsc);
        let fast = dot_i8(&wq, &wsc, &xq, &xsc, block, block);
        let mut slow = 0.0f32;
        for b in 0..inp / block {
            let d: i32 = (b * block..(b + 1) * block).map(|i| wq[i] as i32 * xq[i] as i32).sum();
            slow += d as f32 * wsc[b] * xsc[b];
        }
        assert!((fast - slow).abs() < 1e-4 * slow.abs().max(1.0), "block {block}: {fast} vs {slow}");
        let exact = dot(&w, &x);
        let mag: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
        assert!((fast - exact).abs() < 0.02 * mag, "{fast} vs {exact}");
    }
}

#[test]
fn f7_codes() {
    assert_eq!(e3m3_to_f32(0x18), 1.0); // exp 3, mant 0
    assert_eq!(e3m3_to_f32(0x3f), 30.0);
    assert_eq!(e3m3_to_f32(0x01), 1.0 / 32.0); // smallest subnormal
    assert_eq!(e3m3_signed(0x58), -1.0);
    for c in 0..=0x3fu8 {
        assert_eq!(f32_to_e3m3(e3m3_to_f32(c)), c);
    }
    assert_eq!(ue4m4_to_f32(0xf0), 1.0); // exp 15, mant 0
    assert_eq!(ue4m4_to_f32(0xff), 1.9375);
    assert_eq!(ue4m4_to_f32(0x01), 2f32.powi(-18));
    // packing round trip: block scale bits survive in the top bits
    let row: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.01).collect();
    let (p, rs) = quantize_f7_row(&row);
    let mut out = vec![0.0; 16];
    decode_f7(&p, rs, &mut out);
    for (a, b) in row.iter().zip(&out) {
        assert!((a - b).abs() < 0.004, "{a} vs {b}");
    }
}

#[test]
fn e4m3_values() {
    assert_eq!(e4m3_to_f32(0x38), 1.0); // exp 7, mant 0
    assert_eq!(e4m3_to_f32(0x7e), 448.0);
    assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9)); // smallest subnormal
    assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6)); // smallest normal
    assert_eq!(e4m3_to_f32(0xb8), -1.0);
    for b in 0..=0x7eu8 {
        assert_eq!(f32_to_e4m3(e4m3_to_f32(b)), b);
        assert_eq!(f32_to_e4m3(-e4m3_to_f32(b)), b | if b == 0 { 0x80 } else { 0x80 });
    }
    assert_eq!(f32_to_e4m3(1000.0), 0x7e);
    assert_eq!(f32_to_e4m3(1.0625), 0x38); // halfway 1 and 1.125 -> even (1.0)
    assert_eq!(f32_to_e4m3(1.07), 0x39);
}

/// The f32 dot (SIMD on x86_64/wasm) against a plain sum, at lengths with and without tails.
#[test]
fn dot_matches_plain_sum() {
    for n in [0, 1, 7, 31, 32, 33, 100, 512] {
        let a: Vec<f32> = (0..n).map(|i| ((i * 7919 % 1000) as f32 / 500.0 - 1.0)).collect();
        let b: Vec<f32> = (0..n).map(|i| (i * 104729 % 997) as f32 / 498.0 - 1.0).collect();
        let plain: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
        assert!((dot(&a, &b) as f64 - plain).abs() < 1e-4 * n.max(1) as f64, "n={n}");
    }
}
