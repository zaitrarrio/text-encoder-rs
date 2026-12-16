//! The endpoint convention: an encoder's id is its path.
//!
//! `{model}/{recipe}@v{N}`:
//! - `model` is the checkpoint the weights come from, as its Hugging Face
//!   name, lower-cased (`umt5-xxl`, `qwen2.5-vl-7b`, `clip-vit-l-14`);
//! - `recipe` is the output contract (template, taps, crop, padding),
//!   named after the pipeline it reproduces, or `default` for the plain
//!   last hidden state;
//! - `vN` is that contract's version, bumped whenever the output for the
//!   same prompt changes.
//!
//! Routes: `/v1/{id}/{encode|prefetch|checkin|health}`. The id is the
//! cache namespace, the origin variable (`origin_var`) and the log label.
//! The ids before this convention (`umt5-xxl@v1`, routed at
//! `/umt5-xxl/v1/...`) stay accepted through [`LEGACY`].

/// Every served id, with the id it had before this convention.
pub const LEGACY: &[(&str, &str)] = &[
    ("umt5-xxl/wan@v1", "umt5-xxl@v1"),
    ("t5-v1.1-xxl/default@v1", "t5-xxl@v1"),
    ("t5-11b/cosmos@v1", "t5-11b@v1"),
    ("t5-base/stable-audio@v1", "t5-base@v1"),
    ("gemma-4-12b/ltx2.5@v1", "gemma-4@v1"),
    ("gemma-3-12b/ltx2@v1", "gemma-3-12b@v1"),
    ("gemma-2-2b/sana@v1", "gemma-2-2b-sana@v1"),
    ("qwen3-vl-32b/h3@v1", "qwen3-vl-32b@v1"),
    ("qwen3-vl-8b/h3-recovered@v1", "qwen3-vl-8b-h3@v1"),
    ("qwen3-vl-4b/lingbot@v1", "qwen3-vl-4b-lingbot@v1"),
    ("qwen2.5-vl-7b/hunyuan1.5@v1", "qwen2.5-vl-7b-hunyuan15@v1"),
    ("qwen2.5-vl-7b/kandinsky5@v1", "qwen2.5-vl-7b-kandinsky5@v1"),
    ("qwen3-4b/z-image@v1", "qwen3-4b-zimage@v1"),
    ("qwen3-4b/flux2-klein@v1", "qwen3-4b-flux2@v1"),
    ("qwen3-8b/flux2-klein@v1", "qwen3-8b-flux2@v1"),
    (
        "mistral-small-3.1-24b/flux2-dev@v1",
        "mistral3-24b-flux2@v1",
    ),
    ("byt5-small/default@v1", "byt5-small@v1"),
    ("byt5-small/glyph@v1", "byt5-small-glyph@v1"),
    ("clip-vit-l-14/default@v1", "clip-l@v1"),
    ("clip-vit-l-14/pooled@v1", "clip-l-pooled@v1"),
    ("clip-vit-l-14/sd3@v1", "clip-l-sd3@v1"),
    ("clip-vit-bigg-14/sd3@v1", "clip-g-sd3@v1"),
    ("clip-vit-h-14-dfn5b/mmaudio@v1", "openclip-h14@v1"),
];

/// The current id for `id`: itself when current or unknown, the mapped id
/// when it is a legacy one (with or without its `@version`).
pub fn canonical(id: &str) -> &str {
    for (new, old) in LEGACY {
        if id == *old || Some(id) == old.split('@').next() {
            return new;
        }
    }
    id
}

/// Whether `id` has the `{model}/{recipe}@v{N}` shape.
pub fn is_well_formed(id: &str) -> bool {
    let Some((path, version)) = id.split_once('@') else {
        return false;
    };
    let Some((model, recipe)) = path.split_once('/') else {
        return false;
    };
    let seg = |s: &str| {
        !s.is_empty()
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
    };
    seg(model)
        && seg(recipe)
        && version.len() > 1
        && version.starts_with('v')
        && version[1..].bytes().all(|b| b.is_ascii_digit())
}

/// The gateway's origin variable for an id: `ORIGIN_` + the id
/// upper-cased with `/`, `.`, `-` and `@` as `_`.
pub fn origin_var(id: &str) -> String {
    let mut s = String::from("ORIGIN_");
    for c in id.chars() {
        s.push(match c {
            '/' | '.' | '-' | '@' => '_',
            c => c.to_ascii_uppercase(),
        });
    }
    s
}

/// The directory an id's weights live in under a multi-encoder worker's
/// `MODEL_DIR`: the id with `/` and `@` as `_`
/// (`umt5-xxl/wan@v1` -> `umt5-xxl_wan_v1`).
pub fn dir_name(id: &str) -> String {
    id.replace(['/', '@'], "_")
}

/// Split a request path into the encoder it names and the route under it.
///
/// - `/v1/{model}/{recipe}@vN/{action}` → (id, `/v1/{action}`), or
///   `/health` for `health`;
/// - legacy `/{alias}/v1/...` and `/{alias}/health` → (current id, rest).
///
/// `%40` is read as `@`. `None` when the path names no encoder.
pub fn split_path(path: &str) -> Option<(String, String)> {
    let path = path.replace("%40", "@");
    let trimmed = path.trim_start_matches('/');
    if let Some(rest) = trimmed.strip_prefix("v1/") {
        let mut parts = rest.splitn(3, '/');
        if let (Some(model), Some(recipe), Some(action)) =
            (parts.next(), parts.next(), parts.next())
        {
            if recipe.contains('@') {
                let id = format!("{model}/{recipe}");
                let route = if action == "health" {
                    "/health".to_string()
                } else {
                    format!("/v1/{action}")
                };
                return Some((id, route));
            }
        }
        return None;
    }
    let (alias, rest) = trimmed.split_once('/')?;
    if rest.starts_with("v1/") || rest == "health" {
        let id = canonical(alias);
        // A bare alias that maps nowhere keeps its text so the handler
        // can answer "unknown encoder".
        return Some((id.to_string(), format!("/{rest}")));
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn dir_names_are_flat() {
        assert_eq!(dir_name("umt5-xxl/wan@v1"), "umt5-xxl_wan_v1");
        assert_eq!(
            dir_name("qwen2.5-vl-7b/hunyuan1.5@v1"),
            "qwen2.5-vl-7b_hunyuan1.5_v1"
        );
    }

    use super::*;

    #[test]
    fn every_id_is_well_formed_and_unique() {
        let mut seen = std::collections::HashSet::new();
        for (new, old) in LEGACY {
            assert!(is_well_formed(new), "{new}");
            assert!(!is_well_formed(old), "{old}");
            assert!(seen.insert(*new), "{new}");
            assert!(seen.insert(*old), "{old}");
        }
    }

    #[test]
    fn legacy_ids_and_aliases_map_to_the_current_id() {
        assert_eq!(canonical("umt5-xxl@v1"), "umt5-xxl/wan@v1");
        assert_eq!(canonical("clip-g-sd3"), "clip-vit-bigg-14/sd3@v1");
        assert_eq!(canonical("umt5-xxl/wan@v1"), "umt5-xxl/wan@v1");
        assert_eq!(canonical("nope@v1"), "nope@v1");
    }

    #[test]
    fn origin_var_is_derived_from_the_id() {
        assert_eq!(
            origin_var("qwen2.5-vl-7b/kandinsky5@v1"),
            "ORIGIN_QWEN2_5_VL_7B_KANDINSKY5_V1"
        );
        let vars: std::collections::HashSet<_> =
            LEGACY.iter().map(|(n, _)| origin_var(n)).collect();
        assert_eq!(vars.len(), LEGACY.len());
    }

    #[test]
    fn paths_split_into_encoder_and_route() {
        let s = split_path;
        assert_eq!(
            s("/v1/qwen2.5-vl-7b/kandinsky5@v1/encode"),
            Some(("qwen2.5-vl-7b/kandinsky5@v1".into(), "/v1/encode".into()))
        );
        assert_eq!(
            s("/v1/umt5-xxl/wan%40v1/health"),
            Some(("umt5-xxl/wan@v1".into(), "/health".into()))
        );
        assert_eq!(
            s("/umt5-xxl/v1/encode"),
            Some(("umt5-xxl/wan@v1".into(), "/v1/encode".into()))
        );
        assert_eq!(s("/v1/encode"), None);
        assert_eq!(s("/v1/encoders"), None);
        assert_eq!(s("/health"), None);
    }
}
