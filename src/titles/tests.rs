use super::*;

#[test]
fn cleaning() {
    assert_eq!(clean_title("12. Garden Design Tips & Pro Tricks for Beginners  ").as_deref(), Some("Garden Design Tips & Pro Tricks for Beginners"));
    assert_eq!(clean_title("- \"Baking Tips for Success\"").as_deref(), Some("Baking Tips for Success"));
    assert_eq!(clean_title("## Section 2: Preparing the Soil for Your Garden").as_deref(), Some("Preparing the Soil for Your Garden"));
    assert_eq!(clean_title("Conclusion"), None);
    assert_eq!(clean_title("1"), None);
    assert_eq!(clean_title("2. Strengthen Your Dog\u{2019}s Confidence  ").as_deref(), Some("Strengthen Your Dog's Confidence"));
    assert_eq!(clean_title("<b>Not a title</b>"), None);
    assert_eq!(clean_concept("10. Magna Carta  ").as_deref(), Some("Magna Carta"));
    assert_eq!(clean_concept("3. dry yeast").as_deref(), Some("Dry yeast"));
    assert_eq!(clean_concept("5. Garden shears for trimming and pruning").as_deref(), Some("Garden shears"));
    assert_eq!(clean_concept("Mark Taylor - Editor").as_deref(), Some("Mark Taylor"));
    assert_eq!(clean_concept("Statue of Liberty").as_deref(), Some("Statue of Liberty"));
    assert_eq!(clean_concept("1. **Geographic Diversity Across the Roman Imperial Region**"), None, "too long");
    assert_eq!(clean_concept("Certainly! Here are 12 topics:"), None);
}

#[test]
fn urls_round_trip() {
    let t = Titles::new(10);
    let mut rng = Rng::new(1);
    t.add("Garden Design Tips & Pro Tricks for Beginners", &mut rng);
    t.add("Baking Tips for Success", &mut rng);
    t.add("Baking Tips for Success", &mut rng);
    assert_eq!(t.len(), 2, "dedup by slug");
    let url = html_url("Garden Design Tips & Pro Tricks for Beginners");
    assert!(url.ends_with("/garden-design-tips-and-pro-tricks-for-beginners.html"), "{url}");
    assert_eq!(t.for_path(&url), "Garden Design Tips & Pro Tricks for Beginners");
    assert_eq!(t.for_path(&json_url("Baking Tips for Success")), "Baking Tips for Success");
    assert_eq!(t.for_path("/blog/how-to-grow-tomatoes-in-pots.html"), "How to Grow Tomatoes in Pots");
    assert_eq!(t.for_path("/quarterly-financials.html"), "Quarterly Financials");
    assert_eq!(t.about("baking", &mut rng).as_deref(), Some("Baking Tips for Success"));
    assert_eq!(t.about("zebra", &mut rng), None);
    for i in 0..50 {
        t.add(&format!("Filler Title Number {i}"), &mut rng);
    }
    assert_eq!(t.len(), 10, "bounded");
    assert_eq!(t.for_path(&url), "Garden Design Tips & Pro Tricks for Beginners", "slug index keeps it");
}

/// Churn far past both caps: the word index must stay proportional to the list, lookups
/// must keep finding titles, and the list must never hold the same title twice.
#[test]
fn bounded_under_churn() {
    let t = Titles::new(50); // slug cap 1000
    let mut rng = Rng::new(7);
    let title = |i: usize| format!("Notes on Topic{i} and Common Gardening Words");
    for i in 0..20_000 {
        t.add(&title(i), &mut rng);
    }
    let g = t.inner.lock().unwrap();
    let entries: usize = g.by_word.values().map(Vec::len).sum();
    assert!(entries <= 50 * 5, "word index has {entries} entries for a 50-title list");
    assert!(g.by_slug.len() <= 1000, "slug index has {} entries", g.by_slug.len());
    drop(g);
    let hits = (0..200).filter(|_| t.about("gardening", &mut rng).is_some()).count();
    assert_eq!(hits, 200, "every lookup of a word all titles share finds one");
    // Re-adding titles still in the list must not duplicate them.
    let listed: Vec<String> = t.inner.lock().unwrap().list.clone();
    for s in &listed {
        t.add(s, &mut rng);
    }
    let mut now: Vec<String> = t.inner.lock().unwrap().list.clone();
    now.sort();
    now.dedup();
    assert_eq!(now.len(), 50, "list holds duplicates");
}
