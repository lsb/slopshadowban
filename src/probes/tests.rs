use super::*;
use crate::slop::Kind;

#[test]
fn common_probes_get_boring_titles() {
    let t = |p| probe_title(p);
    assert_eq!(t("/wp-login.php"), Some("How Logging In to WordPress Works"));
    assert_eq!(t("/blog/wp-login.php?redirect_to=x"), Some("How Logging In to WordPress Works"));
    assert_eq!(t("/api/login"), Some("How to Log In with an API"));
    assert_eq!(t("/about"), Some("About Us"));
    assert_eq!(t("/wp-admin/"), Some("A Tour of the WordPress Dashboard"));
    assert_eq!(t("/.env"), Some("Creating a Calm Home Environment"));
    assert_eq!(t("/laravel/.env"), Some("Creating a Calm Home Environment"));
    assert_eq!(t("/.git/config"), Some("Getting Started with Git"));
    assert_eq!(t("/etc/passwd"), Some("Choosing a Good Password"));
    assert_eq!(t("/admin/login.php"), Some("How Website Logins Work"));
    assert_eq!(t("/vendor/phpunit/phpunit/src/Util/PHP/eval-stdin.php"), Some("Unit Testing in PHP"));
    assert_eq!(t("/phpMyAdmin/"), Some("Getting to Know phpMyAdmin"));
    assert_eq!(t("/shell.php"), Some("Seashells of the Atlantic Coast"));
}

/// The site's own links (`/{section}/{slug}.html`) keep their own titles, even when the slug is
/// a probe word; other paths are not probes.
#[test]
fn site_links_are_not_probes() {
    for p in ["/garden/shell.html", "/learn/console.html", "/home/settings.html", "/garden/tide-pools.html", "/", "/learn/", "/data/garden/tomato-yields.json", "/environment.html", "/blog/dotenv-files.html"] {
        assert_eq!(probe_title(p), None, "{p}");
    }
}

/// A probe is always an article page, whatever its extension or Accept header.
#[test]
fn probes_are_pages() {
    assert_eq!(Kind::of("/api/login", "application/json"), Kind::Html);
    assert_eq!(Kind::of("/.env", "*/*"), Kind::Html);
    assert_eq!(Kind::of("/backup.sql", "*/*"), Kind::Html);
    assert_eq!(Kind::of("/data/x.json", "*/*"), Kind::Json);
}
