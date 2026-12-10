// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! DeepSeek-V4 prompt encoder for cache-aware routing.
//!
//! DeepSeek-V4 ships no Jinja chat template; the engine builds the prompt in
//! code (`python/sglang/srt/entrypoints/openai/encoding_dsv4.py`, selected for
//! the `DeepseekV4` architecture). So to make the router's query tokens match
//! the engine's cached blocks, this reproduces that encoder's output for the
//! routing-relevant subset.
//!
//! # Scope
//!
//! Text content, chat (non-thinking) mode — the engine default
//! (`SGLANG_DEFAULT_THINKING=false`). For a user turn the engine emits
//! `BOS <｜User｜> content <｜Assistant｜> </think>`. Two preprocessing steps mirror
//! `serving_chat.py`/`encode_messages`: an empty system message is inserted when
//! the first message isn't a system message, and consecutive user turns are
//! merged into one (joined with `\n\n`). Tools, tasks, and per-turn reasoning
//! content are out of scope: the engine renders tools immediately after the
//! system content at the front of the prompt, so a tools-carrying request
//! diverges from the first block and routes by min-load; tasks alter only the
//! trailing turn transition; reasoning content is never emitted in chat mode,
//! so it causes no divergence.
//!
//! Tokenization does not auto-prepend special tokens (the `dynamo_tokenizers`
//! HF wrapper hardcodes `add_special_tokens = false`;
//! [`super::adapter::encode`] adds none of its own), so the literal marker text
//! below is what maps to the special token ids. Pinned byte-exact against the
//! live engine's `/tokenize` (DeepSeek-V4-Flash, snapshot `6976c7ff`):
//! `[{user:"ABCD"}]` → `[0, 128803, 51453, 128804, 128822]`.

/// Beginning-of-sequence marker (token id 0).
const BOS: &str = "<｜begin▁of▁sentence｜>";
/// End-of-sequence marker, closing each prior assistant turn (token id 1).
const EOS: &str = "<｜end▁of▁sentence｜>";
/// User-turn marker (token id 128803).
const USER: &str = "<｜User｜>";
/// Assistant-turn marker, opening the generation prompt (token id 128804).
const ASSISTANT: &str = "<｜Assistant｜>";
/// Thinking-end marker; the chat-mode generation prompt ends with it (128822).
const THINK_END: &str = "</think>";

/// Render `messages` into the DeepSeek-V4 chat prompt for routing.
///
/// Mirrors `encoding_dsv4.encode_messages` for the routing subset (chat mode,
/// text content, no tools/tasks). `messages` is the request's `messages` array;
/// non-array input renders to just the BOS marker (the caller then tokenizes it
/// and, finding no useful prefix, degrades to min-load like any short prompt).
pub fn render_messages(messages: &serde_json::Value) -> String {
    let mut msgs: Vec<(String, String)> = messages
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|m| {
                    let role = m
                        .get("role")
                        .and_then(|r| r.as_str())
                        .unwrap_or("")
                        .to_string();
                    (role, content_to_string(m.get("content")))
                })
                .collect()
        })
        .unwrap_or_default();

    // The engine inserts an empty system message when the first message isn't a
    // system message; it renders to nothing but keeps the index logic aligned.
    if msgs.first().map(|(r, _)| r != "system").unwrap_or(true) {
        msgs.insert(0, ("system".to_string(), String::new()));
    }

    merge_consecutive_user_turns(&mut msgs);

    let mut out = String::from(BOS);
    for i in 0..msgs.len() {
        render_one(i, &msgs, &mut out);
    }
    out
}

/// Collapse runs of consecutive `user` turns into one, joining their content
/// with `\n\n` — the engine merges them (`merge_tool_messages`) before encoding,
/// so back-to-back user messages must hash like the single turn it builds.
/// `developer` and other roles break a run and are left as-is.
fn merge_consecutive_user_turns(msgs: &mut Vec<(String, String)>) {
    let mut merged: Vec<(String, String)> = Vec::with_capacity(msgs.len());
    for (role, content) in msgs.drain(..) {
        match merged.last_mut() {
            Some((last_role, last_content)) if last_role == "user" && role == "user" => {
                last_content.push_str("\n\n");
                last_content.push_str(&content);
            }
            _ => merged.push((role, content)),
        }
    }
    *msgs = merged;
}

/// Append message `i`'s encoded form to `out`.
fn render_one(i: usize, msgs: &[(String, String)], out: &mut String) {
    let (role, content) = &msgs[i];
    match role.as_str() {
        "system" => out.push_str(content),
        "user" | "developer" => {
            out.push_str(USER);
            out.push_str(content);
        }
        "assistant" => {
            // Chat mode emits no reasoning block, so a prior assistant turn is
            // just its content closed by EOS.
            out.push_str(content);
            out.push_str(EOS);
        }
        // Unknown roles aren't part of routing traffic; emit the content so a
        // stray role still contributes something rather than vanishing.
        _ => out.push_str(content),
    }

    // Generation-prompt transition. The engine appends it only when this is the
    // last message OR the next message is an assistant/reminder turn, and only
    // for user/developer messages.
    let next_takes_transition = match msgs.get(i + 1) {
        Some((next_role, _)) => next_role == "assistant" || next_role == "latest_reminder",
        None => true,
    };
    if next_takes_transition && (role == "user" || role == "developer") {
        out.push_str(ASSISTANT);
        out.push_str(THINK_END);
    }
}

/// Flatten a message `content` field to a string: a plain string as-is, an
/// OpenAI parts array to its concatenated `text` parts, anything else to empty.
fn content_to_string(content: Option<&serde_json::Value>) -> String {
    match content {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
            .collect(),
        _ => String::new(),
    }
}


// === AgentX High-Throughput Segmented+Cached DeepSeek-V4.1 Thinking Encoder ===
const SYSTEM: &str = "<｜System｜>";
const THINK_START: &str = "<think>";
const EFFORT_HIGH_HEADER: &str =
    "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)\n\n";

struct Dsv41Specials {
    header_ids: Vec<u32>,
    eos_id: u32,
    sys_id: u32,
    usr_id: u32,
    ast_id: u32,
    thk_start_id: u32,
    thk_end_id: u32,
}

static DSV41_SPECIALS: std::sync::OnceLock<Option<Dsv41Specials>> = std::sync::OnceLock::new();
const SEG_CACHE_MAX_ENTRIES: usize = 4_194_304;
static SEG_CACHE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SEG_CACHE_EVICTING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn get_dsv41_specials(tokenizer: &dynamo_tokenizers::Tokenizer) -> Option<&'static Dsv41Specials> {
    DSV41_SPECIALS
        .get_or_init(|| {
            let bos = super::adapter::encode(tokenizer, BOS).ok()?;
            let eos = super::adapter::encode(tokenizer, EOS).ok()?;
            let sys = super::adapter::encode(tokenizer, SYSTEM).ok()?;
            let usr = super::adapter::encode(tokenizer, USER).ok()?;
            let ast = super::adapter::encode(tokenizer, ASSISTANT).ok()?;
            let thk_s = super::adapter::encode(tokenizer, THINK_START).ok()?;
            let thk_e = super::adapter::encode(tokenizer, THINK_END).ok()?;
            let hdr_body = super::adapter::encode(tokenizer, EFFORT_HIGH_HEADER).ok()?;
            if bos.len() != 1
                || eos.len() != 1
                || sys.len() != 1
                || usr.len() != 1
                || ast.len() != 1
                || thk_s.len() != 1
                || thk_e.len() != 1
            {
                return None;
            }
            let mut header_ids = Vec::with_capacity(2 + hdr_body.len());
            header_ids.push(bos[0]);
            header_ids.push(sys[0]);
            header_ids.extend_from_slice(&hdr_body);
            Some(Dsv41Specials {
                header_ids,
                eos_id: eos[0],
                sys_id: sys[0],
                usr_id: usr[0],
                ast_id: ast[0],
                thk_start_id: thk_s[0],
                thk_end_id: thk_e[0],
            })
        })
        .as_ref()
}

pub fn dsv41_thinking_cache_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SGL_ROUTER_DSV41_THINKING_CACHE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

fn encode_segment_cached(
    tokenizer: &dynamo_tokenizers::Tokenizer,
    text: &str,
    cache: &dashmap::DashMap<[u8; 32], std::sync::Arc<Vec<u32>>>,
) -> Option<std::sync::Arc<Vec<u32>>> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    let key: [u8; 32] = h.finalize().into();
    if let Some(hit) = cache.get(&key) {
        return Some(std::sync::Arc::clone(hit.value()));
    }
    let ids = super::adapter::encode(tokenizer, text).ok()?;
    let arc = std::sync::Arc::new(ids);
    let n = SEG_CACHE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= SEG_CACHE_MAX_ENTRIES {
        if SEG_CACHE_EVICTING
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Relaxed,
            )
            .is_ok()
        {
            cache.retain(|k, _| (k[0] & 3) != 0);
            SEG_CACHE_COUNT.store(cache.len(), std::sync::atomic::Ordering::Relaxed);
            SEG_CACHE_EVICTING.store(false, std::sync::atomic::Ordering::Release);
        }
    }
    cache.insert(key, std::sync::Arc::clone(&arc));
    Some(arc)
}

pub fn encode_messages_dsv41_thinking(
    tokenizer: &dynamo_tokenizers::Tokenizer,
    messages: &serde_json::Value,
    cache: &dashmap::DashMap<[u8; 32], std::sync::Arc<Vec<u32>>>,
) -> Option<Vec<u32>> {
    let sp = get_dsv41_specials(tokenizer)?;
    let arr = messages.as_array()?;
    if arr.is_empty() {
        return Some(vec![sp.header_ids[0]]);
    }
    let mut merged: Vec<(String, String)> = Vec::with_capacity(arr.len());
    for m in arr {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let content = content_to_string(m.get("content"));
        if role == "user" {
            if let Some(prev) = merged.last_mut() {
                if prev.0 == "user" {
                    prev.1.push_str("\n\n");
                    prev.1.push_str(&content);
                    continue;
                }
            }
        }
        merged.push((role.to_string(), content));
    }

    let est_tokens: usize = sp.header_ids.len()
        + merged.iter().map(|(_, c)| c.len() / 3 + 4).sum::<usize>();
    let mut out = Vec::with_capacity(est_tokens);
    out.extend_from_slice(&sp.header_ids);

    let n = merged.len();
    for (i, (role, content)) in merged.iter().enumerate() {
        let is_last = i + 1 == n;
        let next_role = if is_last { "" } else { merged[i + 1].0.as_str() };
        match role.as_str() {
            "system" => {
                if i > 0 {
                    out.push(sp.sys_id);
                }
                if !content.is_empty() {
                    let seg = encode_segment_cached(tokenizer, content, cache)?;
                    out.extend_from_slice(&seg);
                }
                if i > 0 && (is_last || next_role == "assistant") {
                    out.push(sp.ast_id);
                    out.push(if is_last { sp.thk_start_id } else { sp.thk_end_id });
                }
            }
            "user" | "developer" => {
                out.push(sp.usr_id);
                if !content.is_empty() {
                    let seg = encode_segment_cached(tokenizer, content, cache)?;
                    out.extend_from_slice(&seg);
                }
                if is_last {
                    out.push(sp.ast_id);
                    out.push(sp.thk_start_id);
                } else if next_role == "assistant" {
                    out.push(sp.ast_id);
                    out.push(sp.thk_end_id);
                }
            }
            "assistant" => {
                if !content.is_empty() {
                    let seg = encode_segment_cached(tokenizer, content, cache)?;
                    out.extend_from_slice(&seg);
                }
                out.push(sp.eos_id);
            }
            _ => {
                if !content.is_empty() {
                    let seg = encode_segment_cached(tokenizer, content, cache)?;
                    out.extend_from_slice(&seg);
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Byte-exact against the engine's `/tokenize`: a single user turn renders
    /// `BOS <｜User｜> content <｜Assistant｜> </think>`.
    #[test]
    fn single_user_turn() {
        let out = render_messages(&json!([{"role":"user","content":"ABCD"}]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>ABCD<｜Assistant｜></think>"
        );
    }

    /// A leading system message renders as bare content (no marker), before the
    /// user turn.
    #[test]
    fn system_then_user() {
        let out = render_messages(&json!([
            {"role":"system","content":"SYS"},
            {"role":"user","content":"ABCD"}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜>SYS<｜User｜>ABCD<｜Assistant｜></think>"
        );
    }

    /// Multi-turn: each prior user turn gets the generation prompt, the prior
    /// assistant turn is closed by EOS. Matches the engine token stream
    /// `[0,128803,55,19,128804,128822,35,19,1,128803,55,20,128804,128822]`.
    #[test]
    fn multi_turn() {
        let out = render_messages(&json!([
            {"role":"user","content":"U1"},
            {"role":"assistant","content":"A1"},
            {"role":"user","content":"U2"}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>U1<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U2<｜Assistant｜></think>"
        );
    }

    /// An empty leading system message (already present) is not duplicated and
    /// renders to nothing — same result as a bare user turn.
    #[test]
    fn explicit_empty_system_is_not_duplicated() {
        let out = render_messages(&json!([
            {"role":"system","content":""},
            {"role":"user","content":"ABCD"}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>ABCD<｜Assistant｜></think>"
        );
    }

    /// Array (multimodal) content flattens to its text parts.
    #[test]
    fn array_content_flattens_text_parts() {
        let out = render_messages(&json!([
            {"role":"user","content":[{"type":"text","text":"AB"},{"type":"text","text":"CD"}]}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>ABCD<｜Assistant｜></think>"
        );
    }

    /// Consecutive user turns merge into one `<｜User｜>` turn joined with `\n\n`
    /// (the engine's `merge_tool_messages`), so only one user marker and one
    /// generation prompt are emitted — not a marker per message.
    #[test]
    fn consecutive_user_turns_merge() {
        let out = render_messages(&json!([
            {"role":"user","content":"U1"},
            {"role":"user","content":"U2"}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>U1\n\nU2<｜Assistant｜></think>"
        );
    }

    /// A run of user turns split by an assistant turn does NOT merge across the
    /// assistant: each side is its own user turn.
    #[test]
    fn user_runs_do_not_merge_across_assistant() {
        let out = render_messages(&json!([
            {"role":"user","content":"U1"},
            {"role":"user","content":"U2"},
            {"role":"assistant","content":"A1"},
            {"role":"user","content":"U3"}
        ]));
        assert_eq!(
            out,
            "<｜begin▁of▁sentence｜><｜User｜>U1\n\nU2<｜Assistant｜></think>A1<｜end▁of▁sentence｜><｜User｜>U3<｜Assistant｜></think>"
        );
    }

    /// A `developer` turn renders identically to a user turn for text content
    /// (the engine nests the same `<｜User｜>` marker) and takes the generation
    /// prompt. Developer turns are not merged (only `user` runs merge), so two
    /// developers emit two markers.
    #[test]
    fn developer_role_renders_like_user_without_merging() {
        assert_eq!(
            render_messages(&json!([{"role":"developer","content":"D1"}])),
            "<｜begin▁of▁sentence｜><｜User｜>D1<｜Assistant｜></think>"
        );
        assert_eq!(
            render_messages(&json!([
                {"role":"developer","content":"D1"},
                {"role":"developer","content":"D2"}
            ])),
            "<｜begin▁of▁sentence｜><｜User｜>D1<｜User｜>D2<｜Assistant｜></think>"
        );
    }

    /// An empty messages list renders to just the BOS marker — the documented
    /// degrade path (the caller then routes by min-load on the empty prefix).
    #[test]
    fn empty_messages_renders_bos_only() {
        assert_eq!(render_messages(&json!([])), "<｜begin▁of▁sentence｜>");
    }
}
