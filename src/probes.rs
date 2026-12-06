//! Paths that scanners and login-guessers ask for on every site (`/wp-login.php`, `/.env`,
//! `/phpmyadmin/`…), each answered by an article page with a fixed, boring title: a polite
//! misunderstanding of what was asked for (`/.env` → "Creating a Calm Home Environment"),
//! which is what the whole site is. These skip the topic gate (`Site::redirect`): titled from
//! the path alone, several were redirected (`/about`, `/wp-login.php`, `POST /api/login`;
//! step 19), and these pages are where the site's least welcome visitors arrive.
//! A probe is always an HTML page (`Kind::of`), whatever its extension or `Accept`.

/// (key, title). A key matches when the lowercased path, trailing `/` trimmed, ends with
/// `/` + key; a key without `.` or `/` also matches a last segment whose name before its
/// extension is the key (`login` matches `/admin/login.php`), except in the site's own links
/// (`/garden/shell.html` is a page about shells). First match wins.
const PROBES: &[(&str, &str)] = &[
    // WordPress
    ("wp-login", "How Logging In to WordPress Works"),
    ("wp-admin/admin-ajax.php", "How WordPress Uses Ajax"),
    ("wp-admin/install.php", "Installing WordPress, Step by Step"),
    ("wp-admin/setup-config.php", "Installing WordPress, Step by Step"),
    ("wp-admin", "A Tour of the WordPress Dashboard"),
    ("wp-config", "Configuring a WordPress Site"),
    ("wp-config.php.bak", "Configuring a WordPress Site"),
    ("wp-cron", "Scheduling Posts in WordPress"),
    ("wlwmanifest.xml", "Windows Live Writer: A Look Back"),
    ("wp-json/wp/v2/users", "Managing Users in WordPress"),
    ("xmlrpc", "A Short History of XML-RPC"),
    ("wp-content", "Choosing a WordPress Theme"),
    ("wp-includes", "Choosing a WordPress Theme"),
    // Logins and admin panels
    ("api/login", "How to Log In with an API"),
    ("api/v1/login", "How to Log In with an API"),
    ("api/auth", "How to Log In with an API"),
    ("api/v1/auth", "How to Log In with an API"),
    ("oauth/token", "How to Log In with an API"),
    ("login", "How Website Logins Work"),
    ("logon", "How Website Logins Work"),
    ("signin", "How Website Logins Work"),
    ("sign-in", "How Website Logins Work"),
    ("formlogin", "How Website Logins Work"),
    ("user/register", "Signing Up for a New Account"),
    ("register", "Signing Up for a New Account"),
    ("signup", "Signing Up for a New Account"),
    ("auth", "An Introduction to Authentication"),
    ("administrator", "Getting Started with Joomla"),
    ("admin", "What Website Administrators Do All Day"),
    ("phpmyadmin", "Getting to Know phpMyAdmin"),
    ("pma", "Getting to Know phpMyAdmin"),
    ("myadmin", "Getting to Know phpMyAdmin"),
    ("adminer", "Getting to Know phpMyAdmin"),
    ("cpanel", "Choosing a Web Hosting Control Panel"),
    ("webmail", "Organizing Your Email Inbox"),
    ("owa", "Getting the Most out of Outlook on the Web"),
    ("autodiscover.xml", "How Email Apps Find Their Settings"),
    ("manager/html", "Running Java Web Applications with Tomcat"),
    ("console", "Video Game Consoles Through the Decades"),
    ("jenkins", "The Role of the Butler in Country Houses"),
    ("dashboard", "Car Dashboard Warning Lights Explained"),
    ("hnap1", "Setting Up a Home Network"),
    ("cgi-bin", "The Common Gateway Interface: A Short History"),
    ("remote", "Choosing a Universal Remote Control"),
    // Secrets, configuration and version control
    (".env", "Creating a Calm Home Environment"),
    (".env.local", "Creating a Calm Home Environment"),
    (".env.production", "Creating a Calm Home Environment"),
    ("actuator/env", "Creating a Calm Home Environment"),
    ("actuator/health", "Staying Healthy at Your Desk"),
    ("actuator", "How Machines Move: Motors and Actuators"),
    (".git/config", "Getting Started with Git"),
    (".git/head", "Getting Started with Git"),
    (".git", "Getting Started with Git"),
    (".gitignore", "Getting Started with Git"),
    (".svn/entries", "Version Control Before Git"),
    (".svn", "Version Control Before Git"),
    (".hg", "Version Control Before Git"),
    (".aws/credentials", "Understanding Professional Credentials"),
    (".git-credentials", "Understanding Professional Credentials"),
    ("credentials", "Understanding Professional Credentials"),
    (".ssh/id_rsa", "Public-Key Cryptography, Gently Explained"),
    ("id_rsa", "Public-Key Cryptography, Gently Explained"),
    ("id_ed25519", "Public-Key Cryptography, Gently Explained"),
    ("authorized_keys", "Keeping Track of Your Keys"),
    ("server.key", "Keeping Track of Your Keys"),
    ("private.key", "Keeping Track of Your Keys"),
    ("etc/passwd", "Choosing a Good Password"),
    (".htpasswd", "Choosing a Good Password"),
    ("passwords", "Choosing a Good Password"),
    ("password", "Choosing a Good Password"),
    ("etc/shadow", "Shadow Puppetry for Beginners"),
    (".htaccess", "Apache Configuration Basics"),
    ("web.config", "Configuring a Web Server"),
    ("config", "Configuring a Web Server"),
    ("configuration", "Configuring a Web Server"),
    ("settings", "Configuring a Web Server"),
    (".ds_store", "What Is That .DS_Store File?"),
    ("docker-compose.yml", "How Shipping Containers Changed Trade"),
    ("dockerfile", "How Shipping Containers Changed Trade"),
    (".vscode", "Setting Up a Comfortable Code Editor"),
    (".idea", "Where Good Ideas Come From"),
    // Backups and dumps
    ("backup", "Backing Up Your Files: A Checklist"),
    ("backups", "Backing Up Your Files: A Checklist"),
    ("backup.zip", "Backing Up Your Files: A Checklist"),
    ("backup.tar.gz", "Backing Up Your Files: A Checklist"),
    ("backup.sql", "Backing Up Your Files: A Checklist"),
    ("dump.sql", "Backing Up Your Files: A Checklist"),
    ("database.sql", "Backing Up Your Files: A Checklist"),
    ("db.sql", "Backing Up Your Files: A Checklist"),
    ("site.zip", "Backing Up Your Files: A Checklist"),
    ("www.zip", "Backing Up Your Files: A Checklist"),
    // Framework and server internals
    ("server-status", "How to Tell Whether a Website Is Up"),
    ("server-info", "How to Tell Whether a Website Is Up"),
    ("status", "How to Tell Whether a Website Is Up"),
    ("health", "Staying Healthy at Your Desk"),
    ("healthz", "Staying Healthy at Your Desk"),
    ("phpinfo", "What PHP Is and How It Works"),
    ("info", "What PHP Is and How It Works"),
    ("eval-stdin", "Unit Testing in PHP"),
    ("phpunit", "Unit Testing in PHP"),
    ("test", "How to Prepare for a Test"),
    ("debug", "Debugging for Beginners"),
    ("_profiler", "Writing a Good Professional Profile"),
    ("_ignition/execute-solution", "Starting a Car in Cold Weather"),
    ("telescope/requests", "Choosing Your First Telescope"),
    ("telescope", "Choosing Your First Telescope"),
    ("graphql", "An Introduction to GraphQL"),
    ("graphiql", "An Introduction to GraphQL"),
    ("swagger", "Writing Good API Documentation"),
    ("swagger-ui", "Writing Good API Documentation"),
    ("api-docs", "Writing Good API Documentation"),
    ("openapi", "Writing Good API Documentation"),
    ("solr", "Solar Panels for the Home"),
    ("druid", "Stone Circles of Britain"),
    ("geoserver", "How Online Maps Are Made"),
    ("setup", "Installing Software Safely"),
    ("install", "Installing Software Safely"),
    ("installer", "Installing Software Safely"),
    ("upload", "Sharing Files with Colleagues"),
    ("uploads", "Sharing Files with Colleagues"),
    ("filemanager", "Organizing Files and Folders"),
    // Web shells (by their usual names)
    ("shell", "Seashells of the Atlantic Coast"),
    ("cmd", "Learning the Windows Command Prompt"),
    ("c99", "Learning the Windows Command Prompt"),
    ("r57", "Learning the Windows Command Prompt"),
    ("wso", "Learning the Windows Command Prompt"),
    ("alfa", "Learning the Windows Command Prompt"),
    ("eval", "How Teachers Grade Essays"),
    // Ordinary site pages crawlers ask for everywhere
    ("about", "About Us"),
    ("about-us", "About Us"),
    ("contact", "Contact Us"),
    ("contact-us", "Contact Us"),
    ("privacy", "Privacy Policy"),
    ("privacy-policy", "Privacy Policy"),
    ("terms", "Terms of Use"),
    ("faq", "Frequently Asked Questions"),
];

/// The fixed title of a well-known probe path, if `path` is one.
pub fn probe_title(path: &str) -> Option<&'static str> {
    let p = path.split('?').next().unwrap_or("").trim_end_matches('/').to_ascii_lowercase();
    let last = p.rsplit('/').next().unwrap_or("");
    let stem = last.split_once('.').map_or(last, |(s, _)| s);
    // The site's own links are `/{section}/{slug}.html` (`titles::html_url`): a concept such
    // as "Shell" or "Console" keeps its own page; only `/shell.html` at the top is a probe.
    let own_link = p.matches('/').count() >= 2 && last.ends_with(".html");
    PROBES.iter().find_map(|&(key, title)| {
        let tail = p.len() > key.len() && p.ends_with(key) && p.as_bytes()[p.len() - key.len() - 1] == b'/';
        let named = !own_link && !key.contains(['.', '/']) && !stem.is_empty() && stem == key;
        (tail || named).then_some(title)
    })
}

#[cfg(test)]
mod tests;
