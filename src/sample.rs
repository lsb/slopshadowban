//! Token sampling: temperature + nucleus (top-p), with the vocabulary padding ids suppressed.

/// Ids >= this are padding rows of the embedding (generation_config.suppress_tokens 4100..4159).
pub const REAL_VOCAB: usize = 4100;
pub const IM_END: u32 = 4097;

pub struct Sampler {
    pub temperature: f32,
    pub top_p: f32,
    rng: u64,
    probs: Vec<(f32, u32)>,
}

impl Sampler {
    /// temperature 0 = greedy.
    pub fn new(temperature: f32, top_p: f32, seed: u64) -> Self {
        Sampler { temperature, top_p, rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, probs: Vec::new() }
    }

    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        ((self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let logits = &logits[..REAL_VOCAB];
        if self.temperature <= 0.0 {
            return (0..REAL_VOCAB).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
        }
        let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.probs.clear();
        let mut sum = 0.0;
        for (i, &l) in logits.iter().enumerate() {
            let p = ((l - m) / self.temperature).exp();
            sum += p;
            self.probs.push((p, i as u32));
        }
        self.probs.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        // Keep the smallest prefix whose mass reaches top_p (always at least one token).
        let mut keep = 0;
        let mut cum = 0.0;
        for &(p, _) in &self.probs {
            keep += 1;
            cum += p / sum;
            if cum >= self.top_p {
                break;
            }
        }
        let kept_mass: f32 = self.probs[..keep].iter().map(|p| p.0).sum();
        let mut r = self.next_f32() * kept_mass;
        for &(p, id) in &self.probs[..keep] {
            r -= p;
            if r <= 0.0 {
                return id;
            }
        }
        self.probs[keep - 1].1
    }
}
