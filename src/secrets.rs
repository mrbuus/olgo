//! Files that must never enter the index: credentials, keys and environment files.
//!
//! This is a safety net built from names and well-known token formats. It cannot recognise
//! every secret, for example a password inside an ordinary note.

const NAMES: &[&str] = &[
    "credentials",
    "credentials.json",
    "credentials.csv",
    "credentials.xml",
    "credentials.yml",
    "credentials.yaml",
    "secrets.json",
    "secrets.yml",
    "secrets.yaml",
    "secrets.toml",
    "secret.json",
    "secret.yml",
    "secret.yaml",
    "client_secret.json",
    "service-account.json",
    "service_account.json",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    "htpasswd",
    "netrc",
    "_netrc",
    "wallet.dat",
    "passwords.txt",
    "password.txt",
    "passwords.csv",
    "master.key",
    "kubeconfig",
    "terraform.tfvars",
];
const EXTENSIONS: &[&str] = &[
    "pem",
    "key",
    "p8",
    "p12",
    "pfx",
    "jks",
    "keystore",
    "kdbx",
    "kdb",
    "ppk",
    "ovpn",
    "asc",
    "gpg",
    "tfstate",
    "env",
    "agekey",
    "mobileprovision",
];

pub fn is_secret_name(name: &str) -> bool {
    let name = name.to_lowercase();
    let extension = name.rsplit_once('.').map_or("", |n| n.1);
    // Matches .env, .env.local, prod.env, env.production and any copy such as id_rsa.bak.
    name.starts_with(".env")
        || name.starts_with("env.")
        || name.contains(".env.")
        || EXTENSIONS.contains(&extension)
        || NAMES.iter().any(|n| {
            name == *n
                || name.strip_prefix(n).is_some_and(|r| r.starts_with(['.', '~']) && !r.ends_with(".pub"))
        })
        || name.starts_with("client_secret_")
        || name.starts_with('.')
            && [".netrc", ".npmrc", ".pypirc", ".pgpass", ".htpasswd", ".git-credentials"]
                .contains(&name.as_str())
}

/// (prefix, minimum number of token characters after it)
const TOKENS: &[(&str, usize)] = &[
    ("AKIA", 16),
    ("ASIA", 16),
    ("ghp_", 36),
    ("gho_", 36),
    ("ghs_", 36),
    ("ghu_", 36),
    ("github_pat_", 40),
    ("glpat-", 20),
    ("xoxb-", 20),
    ("xoxp-", 20),
    ("xoxa-", 20),
    ("sk_live_", 20),
    ("rk_live_", 20),
    ("sk-ant-", 30),
    ("sk-proj-", 30),
    ("AIza", 35),
    ("npm_", 36),
    ("pypi-AgEI", 40),
    ("SG.", 60),
    ("hf_", 34),
    ("AGE-SECRET-KEY-1", 50),
];

/// What kind of secret `text` holds, if a known format appears in it.
pub fn find_secret(text: &str) -> Option<&'static str> {
    for (at, _) in text.match_indices("-----BEGIN ") {
        let line = text[at..].lines().next().unwrap_or("");
        if line.contains("PRIVATE KEY") {
            return Some("private key");
        }
    }
    let token = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.';
    for (prefix, least) in TOKENS {
        for (at, _) in text.match_indices(prefix) {
            let fresh = at == 0 || !text.as_bytes()[at - 1].is_ascii_alphanumeric();
            let body = &text.as_bytes()[at + prefix.len()..];
            let size = body.iter().take_while(|b| token(**b)).count();
            // AWS key ids are short, so be strict, or "ASIA_INTERNATIONAL_..." would match.
            let plausible = !matches!(*prefix, "AKIA" | "ASIA")
                || size == *least
                    && body[..size].iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit());
            if fresh && size >= *least && plausible {
                return Some("access token");
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        for name in [
            ".env",
            ".env.local",
            "prod.env",
            "app.env.bak",
            "env.production",
            "server.key",
            "cert.PEM",
            "id_rsa",
            "id_ed25519.bak",
            "credentials",
            "Secrets.yaml",
            "client_secret_123.json",
            ".npmrc",
            "vault.kdbx",
        ] {
            assert!(is_secret_name(name), "{name}");
        }
        for name in [
            "environment.md",
            "keyboard.txt",
            "id_rsa.pub",
            "monkey.py",
            "credentials-guide.md",
            "secrets.rs",
            "main.rs",
            "envelope.txt",
        ] {
            assert!(!is_secret_name(name), "{name}");
        }
    }

    // Built at run time so that this file does not itself look like it holds secrets.
    #[test]
    fn contents() {
        let key = format!("x\n-----BEGIN {} KEY-----\nMII", "OPENSSH PRIVATE");
        assert_eq!(find_secret(&key), Some("private key"));
        assert_eq!(find_secret(&format!("id = AKIA{}", "A1".repeat(8))), Some("access token"));
        assert_eq!(find_secret(&format!("t=\"ghp_{}\"", "a".repeat(36))), Some("access token"));
        assert_eq!(find_secret("-----BEGIN CERTIFICATE-----"), None);
        assert_eq!(find_secret("AKIA is the prefix; ghp_ too. MAKIAAAAAAAAAAAAAAAAAAAAAAA"), None);
        assert_eq!(find_secret("1st_ASIA_INTERNATIONAL_FILM_FESTIVAL"), None);
        assert_eq!(find_secret("Нууц үг гэж юу вэ"), None);
    }
}
