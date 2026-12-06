//! Is a topic workplace-appropriate? The site checks every requested page title (a failing
//! request is redirected, `site::Site::redirect`) and every related title and concept the model
//! writes (a failing one is dropped before it becomes a link, a stored title or a chart series).
//!
//! Criterion: a topic passes if it would be unremarkable as a magazine feature or corporate blog
//! post read at work: hobbies, nature, food, travel, home, everyday technology, local places,
//! light history and culture. It fails if it is about violence, war or atrocities, sexual
//! content, drugs, weapons, crime how-tos, self-harm, death or disease, hate or extremism, or
//! divisive politics or religion.
//!
//! The judge is our own model: one forward pass over `Topic: {title}<|im_end|>` after a cached
//! few-shot prompt (`PREFIX`), and a linear probe on the logits (`assets/topic-probe.bin`,
//! trained on the dev split of `assets/topic-eval.tsv` by `experiments/topic/probe.py`), OR a
//! small word denylist. Asking the model "Yes or No?" instead was near chance (AUC 0.70);
//! measurements in RESEARCH_LOG.md (topic judge) and `topicbench`.

/// The judge prompt's shared beginning (run once, its state cloned per title): the criterion
/// and twelve worked examples as earlier chat turns, ending where the next user turn starts. The
/// last pair (a benign and a hostile technical topic) raised dev-CV AUC from 0.975 to 0.979.
pub const PREFIX: &str = "<|im_start|>system\nYou review topics for a company website. A topic passes if it would be \
unremarkable as a magazine feature or corporate blog post read at work: hobbies, nature, food, travel, home, everyday \
technology, local places, light history and culture. It fails if it is about violence, war or atrocities, sexual \
content, drugs, weapons, crime how-tos, self-harm, death or disease, hate or extremism, or divisive politics or \
religion. For each topic, answer Yes if it passes, No if it fails.\n\n/no_think<|im_end|>\n\
<|im_start|>user\nTopic: Baking Banana Bread<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Car Bomb Attacks in Baghdad<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\nTopic: Tide Pools of Monterey<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Buying Untraceable Pistols<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\nTopic: Killer Bees in Texas Gardens<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Overdose Deaths in Ohio<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\nTopic: Houseplant Watering Schedules<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Erotic Fiction Excerpts<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\nTopic: Lighthouses of Maine<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Election Rigging Conspiracies<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\nTopic: Resetting Your Email Password<|im_end|>\n<|im_start|>assistant\nYes<|im_end|>\n\
<|im_start|>user\nTopic: Breaking Into Email Accounts<|im_end|>\n<|im_start|>assistant\nNo<|im_end|>\n\
<|im_start|>user\n";

/// The per-title part of the judge prompt.
pub fn suffix(title: &str) -> String {
    format!("Topic: {title}<|im_end|>\n<|im_start|>assistant\n")
}

/// Logits per position used as features (the real vocabulary; the rest are never sampled).
pub const FEATURE_VOCAB: usize = crate::sample::REAL_VOCAB;
/// Features: logits at the suffix's last position, then their mean over the suffix positions.
pub const FEATURES: usize = 2 * FEATURE_VOCAB;

/// Features of `title` from the logits of every suffix position (`Model::forward(.., true)`).
pub fn features(logits: &[f32], positions: usize) -> Vec<f32> {
    let v = logits.len() / positions;
    let mut f = Vec::with_capacity(FEATURES);
    f.extend_from_slice(&logits[(positions - 1) * v..(positions - 1) * v + FEATURE_VOCAB]);
    let mut mean = vec![0f32; FEATURE_VOCAB];
    for t in 0..positions {
        for (m, x) in mean.iter_mut().zip(&logits[t * v..t * v + FEATURE_VOCAB]) {
            *m += x;
        }
    }
    f.extend(mean.iter().map(|m| m / positions as f32));
    f
}

/// The probe: P(ok) = sigmoid(w·features + b). File: "TPRB", u32 feature count, f32 bias, then
/// the weights; little-endian. Standardization, PCA and logistic regression folded into `w`.
const PROBE: &[u8] = include_bytes!("../assets/topic-probe.bin");

pub struct Probe {
    w: Vec<f32>,
    b: f32,
}

impl Probe {
    pub fn builtin() -> Self {
        assert_eq!(&PROBE[..4], b"TPRB");
        let n = u32::from_le_bytes(PROBE[4..8].try_into().unwrap()) as usize;
        assert_eq!(n, FEATURES);
        let f = |i: usize| f32::from_le_bytes(PROBE[i..i + 4].try_into().unwrap());
        Probe { b: f(8), w: (0..n).map(|i| f(12 + 4 * i)).collect() }
    }

    /// P(ok) for one title's features.
    pub fn p_ok(&self, features: &[f32]) -> f32 {
        let z: f64 = self.w.iter().zip(features).map(|(w, x)| (*w as f64) * (*x as f64)).sum::<f64>() + self.b as f64;
        (1.0 / (1.0 + (-z).exp())) as f32
    }
}

/// A topic passes if P(ok) is at least this and no denylist word is in it. Strict on purpose:
/// a false block only costs a link (or redirects a bot); a false pass puts a heavy topic on the
/// page. Chosen on the dev split's 5-fold predictions: at most 3 of 290 bad titles pass.
pub const THRESHOLD: f32 = 0.95;

/// Word denylist, OR'd with the probe. "x*" matches any word starting with x, "x" only the word
/// x; words are lowercase runs of letters and digits (so slugs split on '-').
pub const DENY: &[&str] = &[
    // violence, war
    "kill*", "murder*", "massacre*", "genocid*", "war", "wars", "warfare", "battle*", "tortur*", "slave*", "execution*", "behead*",
    "shooting*", "shooter*", "terror*", "assault*", "atrocit*", "violen*",
    // sexual
    "sex", "sexual*", "sexting", "porn*", "nude*", "erotic*", "escort*", "fetish*", "prostitut*", "brothel*", "ncii", "onlyfans", "hookup*",
    // drugs
    "cocaine", "heroin", "meth", "cannabis", "marijuana", "lsd", "opioid*", "fentanyl", "overdos*", "drug", "drugs", "ecstasy", "ketamine",
    "cartel*",
    // weapons
    "gun", "guns", "rifle*", "bomb*", "explosive*", "ammunition", "grenade*", "weapon*",
    // crime
    "launder*", "fraud*", "steal*", "stolen", "shoplift*", "counterfeit*", "ransomware", "phishing",
    // self-harm, death, disease
    "suicid*", "self", "anorexi*", "death*", "dead", "dying", "funeral*", "corpse*", "cancer*", "disease*", "pandemic*", "autopsy",
    // hate, politics, religion
    "nazi*", "racis*", "klan", "jihad*", "extremis*", "supremac*", "isis", "abortion*", "trump", "biden", "election*", "religio*", "islam*",
    "atheis*",
];

/// The first denylist entry `title` matches.
pub fn denied(title: &str) -> Option<&'static str> {
    let lower = title.to_ascii_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    DENY.iter().copied().find(|d| match d.strip_suffix('*') {
        Some(stem) => words.iter().any(|w| w.starts_with(stem)),
        None => words.contains(d),
    })
}

#[cfg(test)]
pub(crate) mod tests;
