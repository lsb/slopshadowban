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


/// A link's URL gives back the title the link showed, from the URL alone.
#[test]
fn urls_round_trip() {
    let names = ["Crystal Lagoons", "Rocks & Waves", "Kelp", "Sea Otters", "Fifth Name"].map(String::from);
    let u = chart_url("Tide Pools: A Guide", &names, false);
    assert_eq!(for_path(&u), "Tide Pools: A Guide");
    assert_eq!(chart_names(&u).unwrap().1, ["Crystal Lagoons", "Rocks and Waves", "Kelp", "Sea Otters"], "at most CHART_NAMES");
    assert_eq!(chart_url("Tide Pools", &[], true), image_url("Tide Pools", true));
    assert_eq!(chart_names("/images/tide-pools.png"), None);
    for t in [
        "Garden Design Tips and Pro Tricks for Beginners",
        "Understanding API Login Flows for Efficiency",
        "Harvesting Like a Pro: Essential Tools for Success in Gardening",
        "WordPress Connection: Getting Started",
        "Choosing an iPhone Case",
        "Rome",
    ] {
        assert_eq!(for_path(&html_url(t)), t, "{}", html_url(t));
        assert_eq!(for_path(&json_url(t)), t);
        assert_eq!(for_path(&image_url(t, true)), t);
    }
    let url = html_url("Garden Design Tips & Pro Tricks for Beginners");
    assert!(url.ends_with("/garden-design-tips-and-pro-tricks-for-beginners.html"), "{url}");
    assert!(html_url("Understanding API Login Flows").ends_with("/understanding-API-login-flows.html"));
    assert_eq!(slugify("Tools: A Guide"), "tools--a-guide");
    // Close, not exact: apostrophes, hyphens and sentence case.
    assert_eq!(for_path(&html_url("Strengthen Your Dog's Confidence")), "Strengthen Your Dogs Confidence");
    assert_eq!(for_path(&html_url("Building a High-Quality Starter")), "Building a High Quality Starter");
    assert_eq!(for_path(&html_url("Growth through creativity")), "Growth Through Creativity");
    // Paths nobody linked to.
    assert_eq!(for_path("/blog/how-to-grow-tomatoes-in-pots.html"), "How to Grow Tomatoes in Pots");
    assert_eq!(for_path("/quarterly-financials.html"), "Quarterly Financials");
    assert_eq!(for_path("/"), "Home");
    assert_eq!(for_path("/a--b--.html"), "A: B");
    assert_eq!(for_path("/wp-login.php"), "How Logging In to WordPress Works");
}

/// Index pages show a title of the cast, the same one for every request of that host and path.
#[test]
fn index_pages_feature_a_cast_title() {
    let a = page_title("example.com", "/");
    assert_eq!(a, page_title("example.com", "/"));
    assert!(cast().contains(&a.as_str()));
    let many: std::collections::HashSet<String> = (0..40).map(|i| page_title("example.com", &format!("/s{i}/"))).collect();
    assert!(many.len() > 20, "the cast rotates: {} distinct of 40", many.len());
    assert_eq!(page_title("example.com", "/blog/tide-pools.html"), "Tide Pools");
    assert_eq!(page_title("example.com", "/wp-admin/"), "A Tour of the WordPress Dashboard", "a probe is not an index page");
}

/// The cast: about 100 distinct light titles, each a clean title that round-trips through its
/// URL and passes the topic gate (it reaches prompts and pages without a runtime check).
#[test]
fn the_cast() {
    let c = cast();
    assert!((90..=110).contains(&c.len()), "{} titles", c.len());
    let slugs: std::collections::HashSet<String> = c.iter().map(|t| slugify(t)).collect();
    assert_eq!(slugs.len(), c.len(), "distinct");
    let slop = crate::topic::tests::slop();
    for t in c {
        assert_eq!(clean_title(t).as_deref(), Some(*t));
        assert_eq!(for_path(&html_url(t)), *t, "round trip");
    }
    let failing: Vec<_> = c.iter().filter(|t| !slop.topic_passes(t)).collect();
    assert!(failing.is_empty(), "fail the topic gate: {failing:?}");
    let mut rng = Rng::new(1);
    assert_eq!(cast_about("sourdough", &mut rng), Some("Baking Sourdough Bread at Home"));
    assert_eq!(cast_about("zebra", &mut rng), None);
}

