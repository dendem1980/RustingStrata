//! Gemma 4: sliding-window + full attention, dense FFN beside routed experts (or dense-only when the model has
//! no router), final logit softcapping. CPU reference forward mirroring llama.cpp `gemma4.cpp`; matvecs go to the
//! GPU when STRATA_DS_GPU is set (see `gpu_defaults`).
use crate::chat::{Json, Msg};
use crate::gguf::Gguf;
use anyhow::{Context, ensure};

pub mod forward;
pub mod mtp;
pub mod sched;

pub struct Gemma4Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    /// per layer (the E models double it in their later layers)
    pub n_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub eps: f32,
    pub softcap: f32,
    pub window: usize,
    pub n_ctx_train: usize,
    /// per layer: sliding-window layer?
    pub swa: Vec<bool>,
    pub n_kv: Vec<usize>,
    pub hd_swa: usize,
    pub hd_full: usize,
    pub base_swa: f32,
    pub base_full: f32,
    /// layers from this one on reuse the K/V of an earlier layer (`kv_src`); `n_layer` when none do
    pub kv_from: usize,
    /// width of each layer's slice of the per-layer embeddings (E2B/E4B), 0 when the model has none
    pub n_embd_pl: usize,
}

impl Gemma4Config {
    pub fn from_gguf(g: &Gguf) -> anyhow::Result<Gemma4Config> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "gemma4", "architecture '{arch}' is not gemma4");
        let k = |s: &str| format!("gemma4.{s}");
        let u = |s: &str| -> anyhow::Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> anyhow::Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        // a per-layer array, or one value for every layer (the E models store head_count_kv and the 26B
        // feed_forward_length that way)
        let arr = |s: &str| -> anyhow::Result<Vec<usize>> {
            let v = g.get(&k(s))?;
            match v.as_arr() {
                Some(a) => a.iter().map(|v| v.as_u64().map(|x| x as usize).with_context(|| k(s))).collect(),
                None => Ok(vec![v.as_u64().with_context(|| k(s))? as usize; n_layer]),
            }
        };
        let swa: Vec<bool> = arr("attention.sliding_window_pattern")?.into_iter().map(|b| b != 0).collect();
        let n_kv = arr("attention.head_count_kv")?;
        let n_ff = arr("feed_forward_length")?;
        ensure!(swa.len() == n_layer && n_kv.len() == n_layer && n_ff.len() == n_layer, "per-layer arrays do not match block_count");
        let shared = u("attention.shared_kv_layers").unwrap_or(0);
        ensure!(shared == 0 || shared + 2 <= n_layer, "{shared} shared-KV layers of {n_layer}");
        let kv_from = n_layer - shared;
        let emb = g.tensors.get("token_embd.weight").context("missing token_embd.weight")?;
        Ok(Gemma4Config {
            n_layer,
            n_embd: u("embedding_length")?,
            n_head: u("attention.head_count")?,
            n_vocab: emb.dims[1] as usize,
            n_ff,
            n_expert: u("expert_count").unwrap_or(0),
            n_used: u("expert_used_count").unwrap_or(0),
            n_ff_exp: u("expert_feed_forward_length").unwrap_or(0),
            eps: f("attention.layer_norm_rms_epsilon")?,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            window: u("attention.sliding_window")?,
            n_ctx_train: u("context_length")?,
            swa,
            n_kv,
            hd_swa: u("attention.key_length_swa")?,
            hd_full: u("attention.key_length")?,
            base_swa: f("rope.freq_base_swa")?,
            base_full: f("rope.freq_base")?,
            kv_from,
            n_embd_pl: u("embedding_length_per_layer_input").unwrap_or(0),
        })
    }
    pub fn hd(&self, il: usize) -> usize { if self.swa[il] { self.hd_swa } else { self.hd_full } }
    /// The layer whose K/V cache layer `il` attends to: its own, or for a shared-KV layer the last layer of the
    /// same kind (sliding or full) before them, as llama.cpp maps them.
    pub fn kv_src(&self, il: usize) -> usize {
        if il < self.kv_from { il } else { self.kv_from - if self.swa[il] { 2 } else { 1 } }
    }
}

const CALL_OPEN: &str = "<|tool_call>";
const CALL_CLOSE: &str = "<tool_call|>";

/// The GGUF's chat template with `add_generation_prompt` (`<bos>` is added by the caller). `think` is its
/// `enable_thinking`, `preserve` its `preserve_thinking`. Tools are the normalised `chat::tool_def` shape; tool
/// results are matched to the calls by position (Msg keeps no tool_call_id).
pub fn render(msgs: &[Msg], tools: &[Json], think: bool, preserve: bool) -> String {
    let mut s = String::new();
    let first_sys = msgs.first().is_some_and(|m| m.role == "system" || m.role == "developer");
    let mut prev_type: Option<&str> = None;
    let mut prev_non_tool_role: Option<&str> = None;
    if think || !tools.is_empty() || first_sys {
        s.push_str("<|turn>system\n");
        if think {
            s.push_str("<|think|>\n");
            prev_type = Some("think");
        }
        if first_sys {
            s.push_str(msgs[0].content.trim());
        }
        if !tools.is_empty() {
            for t in tools {
                s.push_str("<|tool>");
                s.push_str(&format_function_declaration(t));
                s.push_str("<tool|>");
            }
            prev_type = Some("tool");
        }
        s.push_str("<turn|>\n");
    }
    let rest = if first_sys { &msgs[1..] } else { msgs };
    let last_user_idx = rest.iter().enumerate().rev().find(|(_, m)| m.role == "user").map_or(-1isize, |(i, _)| i as isize);

    for (i, m) in rest.iter().enumerate() {
        if m.role == "tool" {
            continue;
        }
        prev_type = None;
        let role = if m.role == "assistant" { "model" } else { m.role.as_str() };
        let continue_same = role == "model" && prev_non_tool_role == Some("assistant");
        if !continue_same {
            s.push_str("<|turn>");
            s.push_str(role);
            s.push('\n');
        }
        let gate = (i as isize) > last_user_idx || (preserve && !m.calls.is_empty());
        if gate && let Some(r) = m.reasoning.as_deref().filter(|r| !r.is_empty()) {
            s.push_str("<|channel>thought\n");
            s.push_str(r);
            s.push_str("\n<channel|>");
        }
        let mut tr_out = false;
        if !m.calls.is_empty() {
            for c in &m.calls {
                s.push_str("<|tool_call>call:");
                s.push_str(&c.name);
                s.push('{');
                match &c.args {
                    Json::Obj(o) => {
                        let mut e: Vec<&(String, Json)> = o.iter().collect();
                        e.sort_by(|a, b| a.0.cmp(&b.0));
                        for (k, (key, value)) in e.into_iter().enumerate() {
                            if k > 0 {
                                s.push(',');
                            }
                            s.push_str(key);
                            s.push(':');
                            s.push_str(&format_argument(value, false));
                        }
                    }
                    Json::Null => {}
                    Json::Str(a) => {
                        let t = a.trim();
                        if t.starts_with('{') && t.ends_with('}') {
                            s.push_str(&t[1..t.len() - 1]);
                        } else {
                            s.push_str(a);
                        }
                    }
                    _ => {}
                }
                s.push_str("}<tool_call|>");
            }
            prev_type = Some("tool_call");
            // A run of role:tool messages after the calls of this assistant message is rendered here.
            for (k, follow) in rest.iter().skip(i + 1).take_while(|x| x.role == "tool").enumerate() {
                let name = m.calls.get(k).map_or("unknown", |c| c.name.as_str());
                s.push_str("<|tool_response>response:");
                s.push_str(name);
                s.push_str("{value:");
                s.push_str(&format_argument(&Json::Str(follow.content.clone()), false));
                s.push_str("}<tool_response|>");
                tr_out = true;
                prev_type = Some("tool_response");
            }
        }
        let content = if role == "model" { strip_thinking(&m.content) } else { m.content.trim().to_string() };
        s.push_str(&content);
        let has_content = !content.trim().is_empty();
        let next_nt = rest.iter().skip(i + 1).find(|x| x.role != "tool").map(|x| x.role.as_str());
        let continues_into_next = role == "model" && next_nt == Some("assistant") && (m.calls.is_empty() || tr_out);
        if prev_type == Some("tool_call") && !tr_out {
            s.push_str("<|tool_response>");
        } else if continues_into_next {
        } else if !(tr_out && !has_content && next_nt.is_none()) {
            s.push_str("<turn|>\n");
        }
        prev_non_tool_role = Some(m.role.as_str());
    }

    if prev_type != Some("tool_response") && prev_type != Some("tool_call") {
        s.push_str("<|turn>model\n");
        if !think {
            s.push_str("<|channel>thought\n<channel|>");
        }
    } else if prev_type == Some("tool_response") && think {
        s.push_str("<|channel>thought\n");
    }
    s
}

/// The text-only form used by `chat_prompt` and existing callers.
pub fn chat_prompt(msgs: &[(&str, &str)], think: bool) -> String {
    let ms: Vec<Msg> = msgs.iter().map(|(r, t)| Msg::new(r, t)).collect();
    render(&ms, &[], think, false)
}

fn quote(s: &str) -> String { format!("<|\"|>{s}<|\"|>") }

fn truthy(v: &Json) -> bool {
    match v {
        Json::Null => false,
        Json::Bool(b) => *b,
        Json::Str(s) => !s.is_empty(),
        Json::Arr(a) => !a.is_empty(),
        Json::Obj(o) => !o.is_empty(),
        Json::Num(n) => n.as_f64() != Some(0.0),
    }
}

fn upper_type(v: &Json) -> String {
    match v {
        Json::Str(s) => s.to_uppercase(),
        Json::Null => String::new(),
        _ => v.dump().to_uppercase(),
    }
}

/// The template's `format_argument`: Gemma DSL values (`<|"|>` strings, sorted unquoted keys in objects).
fn format_argument(v: &Json, escape_keys: bool) -> String {
    match v {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Str(s) => quote(s),
        Json::Num(n) => n.to_string(),
        Json::Arr(a) => format!("[{}]", a.iter().map(|x| format_argument(x, escape_keys)).collect::<Vec<_>>().join(",")),
        Json::Obj(o) => {
            let mut e: Vec<&(String, Json)> = o.iter().collect();
            e.sort_by(|a, b| a.0.cmp(&b.0));
            let parts: Vec<String> = e.into_iter().map(|(k, v)| {
                let key = if escape_keys { quote(k) } else { k.clone() };
                format!("{key}:{}", format_argument(v, escape_keys))
            }).collect();
            format!("{{{}}}", parts.join(","))
        }
    }
}

/// The template's `format_parameters`: a schema's properties in dictsort order as Gemma DSL fields.
fn format_parameters(props: &Json, filter_keys: bool) -> String {
    const STANDARD: [&str; 5] = ["description", "type", "properties", "required", "nullable"];
    let Json::Obj(o) = props else { return String::new() };
    let mut entries: Vec<&(String, Json)> = o.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut s = String::new();
    let mut found_first = false;
    let comma = |s: &mut String, add: &mut bool| {
        if *add { s.push(','); } else { *add = true; }
    };
    for (key, value) in entries {
        if filter_keys && STANDARD.contains(&key.as_str()) {
            continue;
        }
        if found_first {
            s.push(',');
        }
        found_first = true;
        s.push_str(key);
        s.push_str(":{");
        let mut add_comma = false;
        if truthy(value.get("description")) {
            s.push_str("description:");
            s.push_str(&quote(value.get("description").as_str().unwrap_or("")));
            add_comma = true;
        }
        let ty = upper_type(value.get("type"));
        if ty == "STRING" {
            if truthy(value.get("enum")) {
                comma(&mut s, &mut add_comma);
                s.push_str("enum:");
                s.push_str(&format_argument(value.get("enum"), true));
            }
        } else if ty == "ARRAY" {
            let items = value.get("items");
            if matches!(items, Json::Obj(_)) && truthy(items) {
                comma(&mut s, &mut add_comma);
                s.push_str("items:{");
                if let Json::Obj(io) = items {
                    let mut ie: Vec<&(String, Json)> = io.iter().collect();
                    ie.sort_by(|a, b| a.0.cmp(&b.0));
                    let mut ifirst = false;
                    for (ik, iv) in ie {
                        if matches!(iv, Json::Null) {
                            continue;
                        }
                        if ifirst {
                            s.push(',');
                        }
                        ifirst = true;
                        match ik.as_str() {
                            "properties" => {
                                s.push_str("properties:{");
                                if matches!(iv, Json::Obj(_)) {
                                    s.push_str(&format_parameters(iv, false));
                                }
                                s.push('}');
                            }
                            "required" => {
                                s.push_str("required:[");
                                if let Json::Arr(a) = iv {
                                    for (ri, item) in a.iter().enumerate() {
                                        if ri > 0 { s.push(','); }
                                        s.push_str(&quote(item.as_str().unwrap_or("")));
                                    }
                                }
                                s.push(']');
                            }
                            "type" => {
                                s.push_str("type:");
                                if let Json::Str(t) = iv {
                                    s.push_str(&quote(&t.to_uppercase()));
                                } else if let Json::Arr(a) = iv {
                                    let up = Json::Arr(a.iter().map(|x| Json::Str(upper_type(x))).collect());
                                    s.push_str(&format_argument(&up, true));
                                } else {
                                    s.push_str(&format_argument(iv, true));
                                }
                            }
                            _ => {
                                s.push_str(ik);
                                s.push(':');
                                s.push_str(&format_argument(iv, true));
                            }
                        }
                    }
                }
                s.push('}');
            }
        }
        if truthy(value.get("nullable")) {
            comma(&mut s, &mut add_comma);
            s.push_str("nullable:true");
        }
        if ty == "OBJECT" {
            let p = value.get("properties");
            if matches!(p, Json::Obj(_)) {
                comma(&mut s, &mut add_comma);
                s.push_str("properties:{");
                s.push_str(&format_parameters(p, false));
                s.push('}');
            } else if matches!(value, Json::Obj(_)) {
                comma(&mut s, &mut add_comma);
                s.push_str("properties:{");
                s.push_str(&format_parameters(value, true));
                s.push('}');
            }
            if truthy(value.get("required")) {
                comma(&mut s, &mut add_comma);
                s.push_str("required:[");
                if let Json::Arr(a) = value.get("required") {
                    for (ri, item) in a.iter().enumerate() {
                        if ri > 0 { s.push(','); }
                        s.push_str(&quote(item.as_str().unwrap_or("")));
                    }
                }
                s.push(']');
            }
        }
        if add_comma {
            s.push(',');
        }
        s.push_str("type:");
        s.push_str(&quote(&ty));
        s.push('}');
    }
    s
}

/// The template's `format_function_declaration` for one normalised tool (see `chat::tool_def`).
fn format_function_declaration(tool: &Json) -> String {
    let f = tool.get("function");
    let mut s = String::from("declaration:");
    s.push_str(f.get("name").as_str().unwrap_or(""));
    s.push_str("{description:");
    s.push_str(&quote(f.get("description").as_str().unwrap_or("")));
    let p = f.get("parameters");
    if truthy(p) {
        s.push_str(",parameters:{");
        if truthy(p.get("properties")) {
            s.push_str("properties:{");
            s.push_str(&format_parameters(p.get("properties"), false));
            s.push_str("},");
        }
        if truthy(p.get("required")) {
            s.push_str("required:[");
            if let Json::Arr(a) = p.get("required") {
                for (i, item) in a.iter().enumerate() {
                    if i > 0 { s.push(','); }
                    s.push_str(&quote(item.as_str().unwrap_or("")));
                }
            }
            s.push_str("],");
        }
        if truthy(p.get("type")) {
            s.push_str("type:");
            s.push_str(&quote(&upper_type(p.get("type"))));
            s.push('}');
        }
    }
    s.push('}');
    s
}

/// Remove thinking blocks from an assistant message before it is fed back, like the template's `strip_thinking`.
fn strip_thinking(text: &str) -> String {
    let mut out = String::new();
    for part in text.split("<channel|>") {
        if let Some((before, _)) = part.split_once("<|channel>") { out.push_str(before); } else { out.push_str(part); }
    }
    out.trim().to_string()
}

/// The tool calls of a reply: the visible text before the first call and (name, JSON args) per call. None when
/// there is no call or a call is malformed; the reply then goes out as plain text.
pub fn parse_calls(text: &str) -> Option<(String, Vec<(String, String)>)> {
    let start = text.find(CALL_OPEN)?;
    let mut rest = &text[start..];
    let mut calls = Vec::new();
    loop {
        rest = rest.trim_start();
        if rest.is_empty() {
            break;
        }
        let after = rest.strip_prefix(CALL_OPEN)?.trim_start();
        let (name, after) = after.strip_prefix("call:")?.split_once('{')?;
        let name = name.trim();
        if !crate::chat::valid_tool_name(name) {
            return None;
        }
        let (args, after) = parse_object_body(after)?;
        let after = after.strip_prefix(CALL_CLOSE)?;
        calls.push((name.to_string(), Json::Obj(args).tool_args()));
        rest = after;
    }
    (!calls.is_empty()).then(|| (strip_thinking(&text[..start]), calls))
}

fn parse_object_body(mut r: &str) -> Option<(Vec<(String, Json)>, &str)> {
    let mut entries = Vec::new();
    r = r.trim_start();
    if let Some(x) = r.strip_prefix('}') {
        return Some((entries, x));
    }
    loop {
        r = r.trim_start();
        let (key, x) = r.split_once(':')?;
        let key = key.trim();
        if key.is_empty() {
            return None;
        }
        let (value, x) = parse_value(x.trim_start())?;
        entries.push((key.to_string(), value));
        r = x.trim_start();
        if let Some(x) = r.strip_prefix(',') {
            r = x;
            continue;
        }
        if let Some(x) = r.strip_prefix('}') {
            return Some((entries, x));
        }
        return None;
    }
}

fn parse_literal<'a>(r: &'a str, lit: &str, v: Json) -> Option<(Json, &'a str)> {
    let x = r.strip_prefix(lit)?;
    (x.is_empty() || x.starts_with(|c: char| matches!(c, ',' | '}' | ']') || c.is_whitespace()))
        .then_some((v, x))
}

fn parse_value(r: &str) -> Option<(Json, &str)> {
    if let Some(x) = r.strip_prefix("<|\"|>") {
        let end = x.find("<|\"|>")?;
        return Some((Json::Str(x[..end].to_string()), &x[end + 5..]));
    }
    if let Some(x) = parse_literal(r, "true", Json::Bool(true)) {
        return Some(x);
    }
    if let Some(x) = parse_literal(r, "false", Json::Bool(false)) {
        return Some(x);
    }
    if let Some(x) = parse_literal(r, "null", Json::Null) {
        return Some(x);
    }
    if let Some(x) = r.strip_prefix('{') {
        let (entries, x) = parse_object_body(x)?;
        return Some((Json::Obj(entries), x));
    }
    if let Some(x) = r.strip_prefix('[') {
        let mut arr = Vec::new();
        let mut r = x.trim_start();
        if let Some(x) = r.strip_prefix(']') {
            return Some((Json::Arr(arr), x));
        }
        loop {
            let (v, x) = parse_value(r)?;
            arr.push(v);
            r = x.trim_start();
            if let Some(x) = r.strip_prefix(',') {
                r = x.trim_start();
                continue;
            }
            if let Some(x) = r.strip_prefix(']') {
                return Some((Json::Arr(arr), x));
            }
            return None;
        }
    }
    let n = r.find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E')).unwrap_or(r.len());
    if n == 0 {
        return None;
    }
    let v: Json = serde_json::from_str(&r[..n]).ok()?;
    matches!(v, Json::Num(_)).then_some((v, &r[n..]))
}

/// GPU on, the weights in 90% of the free VRAM (a fixed 11 GB overcommitted a 12 GB card that other programs
/// use, and left a larger card half empty).
pub fn gpu_defaults() {
    if std::env::var_os("STRATA_G4_CPU").is_some() || std::env::var_os("STRATA_G4_RESIDENT").is_some() { return; }
    for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_GPU_FRACTION", "0.9"), ("STRATA_DS_NOEVICT", "1")] {
        if std::env::var_os(k).is_none() { unsafe { std::env::set_var(k, v) } }
    }
}

/// `rustingstrata generate` for gemma4: raw prompt (BOS prepended, no template), sampled with `sampler`.
/// STRATA_G4_FORCE=<file of comma-separated ids> teacher-forces those tokens, STRATA_G4_TOP5 prints top-5 log-probs per step.
pub fn generate(g: &Gguf, prompt: &str, n: usize, mut sampler: crate::ops::Sampler) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let seq = prompt_seq(&tok, prompt, None)?;
    let mut m = forward::Gemma4Model::new(g)?;
    let logits = feed(&mut m, &seq)?;
    decode(&tok, &mut m, logits, n, &mut sampler)
}

/// Image prompt: each `<image>` becomes `<|image>` (BOI) + one soft token per projector output row +
/// `<image|>` (EOI). The soft tokens are fed as the projector's embeddings, unscaled like llama.cpp's
/// embedding batches. Positions are the token index (Gemma 4 uses normal RoPE, not M-RoPE).
pub fn generate_image(
    g: &Gguf,
    prompt: &str,
    grids: &[(usize, usize)],
    embeddings: &[Vec<Vec<f32>>],
    n: usize,
    mut sampler: crate::ops::Sampler,
) -> anyhow::Result<()> {
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let seq = prompt_seq(&tok, prompt, Some((grids, embeddings)))?;
    if std::env::var_os("STRATA_G4_TRACE").is_some() { crate::say!("prompt ids {} tokens", seq.len()); }
    let mut m = forward::Gemma4Model::new(g)?;
    let logits = feed(&mut m, &seq)?;
    decode(&tok, &mut m, logits, n, &mut sampler)
}

/// What one `<image>` mark of a prompt stands for: an image, or a video as llama.cpp lays out one for Gemma 4, the
/// text `lead` and then each frame as an image with `marks[i]` after frame `i`.
pub struct Attachment { pub lead: String, pub marks: Vec<String> }

impl Attachment {
    fn image() -> Attachment { Attachment { lead: String::new(), marks: vec![String::new()] } }
    pub fn video(marks: Vec<String>) -> Attachment { Attachment { lead: "Video:".into(), marks } }
}

/// Build the BOS + prompt token sequence, expanding each `<image>` into BOI + one soft token per projector
/// row + EOI. When the prompt has no marker, all images are placed first.
fn prompt_seq<'a>(
    tok: &crate::tokenizer::Tokenizer,
    prompt: &str,
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> anyhow::Result<Vec<(u32, Option<&'a [f32]>)>> {
    let atts: Vec<Attachment> = (0..images.map_or(0, |i| i.0.len())).map(|_| Attachment::image()).collect();
    prompt_seq_with(tok, prompt, &atts, images)
}

/// `prompt_seq` for `atts`, one per mark; `images` holds the grids and embeddings of all their frames in order.
pub fn prompt_seq_with<'a>(
    tok: &crate::tokenizer::Tokenizer,
    prompt: &str,
    atts: &[Attachment],
    images: Option<(&[(usize, usize)], &'a [Vec<Vec<f32>>])>,
) -> anyhow::Result<Vec<(u32, Option<&'a [f32]>)>> {
    let (grids, embeddings) = images.unwrap_or((&[], &[]));
    anyhow::ensure!(embeddings.len() == grids.len(), "image count mismatch");
    anyhow::ensure!(atts.iter().map(|a| a.marks.len()).sum::<usize>() == grids.len(), "attachments and images do not match");
    let begin = tok.token_id("<|image>").context("tokenizer has no <|image>")?;
    let soft = tok.token_id("<|image|>").context("tokenizer has no <|image|>")?;
    let end = tok.token_id("<image|>").context("tokenizer has no <image|>")?;
    // The text around each attachment is tokenized apart from it, as mtmd does with its chunks.
    let put = |ids: &mut Vec<u32>, a: &Attachment| -> anyhow::Result<()> {
        if !a.lead.is_empty() { ids.extend(tok.encode(&a.lead)?); }
        for m in &a.marks {
            ids.extend([begin, soft, end]);
            if !m.is_empty() { ids.extend(tok.encode(m)?); }
        }
        Ok(())
    };

    let parts: Vec<&str> = prompt.split(crate::chat::image_mark(prompt)).collect();
    let n_mark = if atts.is_empty() { 0 } else { parts.len() - 1 };
    anyhow::ensure!(n_mark == 0 || n_mark == atts.len(),
        "prompt has {n_mark} <image> placeholder(s) for {} image(s)", atts.len());
    let mut ids = vec![2u32];
    if n_mark == 0 {
        for a in atts { put(&mut ids, a)?; }
        ids.extend(tok.encode(prompt)?);
    } else {
        for (i, part) in parts.iter().enumerate() {
            if i > 0 { put(&mut ids, &atts[i - 1])?; }
            ids.extend(tok.encode(part)?);
        }
    }

    let mut seq = Vec::with_capacity(ids.len());
    let (mut img, mut row) = (0usize, 0usize);
    for &id in &ids {
        if id == soft && img < grids.len() {
            let (nx, ny) = grids[img];
            let ntok = nx * ny;
            anyhow::ensure!(embeddings[img].len() == ntok, "image {img}: {} rows for {ntok} tokens", embeddings[img].len());
            for _ in 0..ntok {
                seq.push((soft, Some(&embeddings[img][row][..])));
                row += 1;
            }
            img += 1;
            row = 0;
        } else {
            seq.push((id, None));
        }
    }
    anyhow::ensure!(img == grids.len(), "used {img} of {} image(s)", grids.len());
    Ok(seq)
}

/// Feed `seq`, returning the logits for its last token. Embedding rows are passed unscaled.
fn feed(m: &mut forward::Gemma4Model, seq: &[(u32, Option<&[f32]>)]) -> anyhow::Result<Vec<f32>> {
    if let Some((_, Some(e))) = seq.iter().find(|(_, e)| e.is_some()) {
        anyhow::ensure!(e.len() == m.cfg.n_embd,
            "projector produces {} features but the text model expects {}", e.len(), m.cfg.n_embd);
    }
    let t = std::time::Instant::now();
    let logits = m.prefill_seq(seq);
    if std::env::var_os("STRATA_G4_PROF").is_some() {
        crate::say!("PROF prefill {} tokens in {:.2} s ({:.1} tok/s)", seq.len(), t.elapsed().as_secs_f64(), seq.len() as f64 / t.elapsed().as_secs_f64());
    }
    Ok(logits)
}

const VISUAL_CACHE_BYTES: usize = 64 * 1024 * 1024;
type VisualRows = Vec<(usize, Vec<f32>)>;

fn visual_rows<'a>(seq: &'a [(u32, Option<&'a [f32]>)]) -> impl Iterator<Item = (usize, &'a [f32])> {
    seq.iter().enumerate().filter_map(|(i, (_, row))| row.map(|r| (i, r)))
}

fn visual_snapshot(seq: &[(u32, Option<&[f32]>)]) -> Option<VisualRows> {
    let bytes = visual_rows(seq).fold(0usize, |acc, (_, row)| acc.saturating_add(std::mem::size_of_val(row)));
    if bytes > VISUAL_CACHE_BYTES { return None; }
    Some(visual_rows(seq).map(|(i, row)| (i, row.to_vec())).collect())
}

fn reusable_prefix(cached: &[u32], visual: Option<&VisualRows>, ids: &[u32], seq: &[(u32, Option<&[f32]>)], cvec_ok: bool) -> bool {
    if !cvec_ok || cached.len() >= ids.len() || !ids.starts_with(cached) { return false; }
    let Some(old) = visual else { return false };
    // Different images can have identical soft token IDs.
    let mut rows = visual_rows(&seq[..cached.len()]);
    for (pos, saved) in old {
        let Some((i, row)) = rows.next() else { return false };
        if *pos != i || !saved.iter().map(|v| v.to_bits()).eq(row.iter().map(|v| v.to_bits())) { return false; }
    }
    rows.next().is_none()
}

/// `rustingstrata chat` for gemma4: samples with `sampler` (greedy when it is the greedy default), KV kept across
/// turns while the history extends it.
/// `images` are encoded once by the caller and placed at the first `<image>` marker (or before the first user
/// turn when the marker is absent).
pub fn chat(
    g: &Gguf,
    system: Option<String>,
    n: usize,
    think: bool,
    images: Option<(&[(usize, usize)], &[Vec<Vec<f32>>])>,
    sampler: crate::ops::Sampler,
) -> anyhow::Result<()> {
    use std::io::{BufRead, Write};
    gpu_defaults();
    let tok = crate::tokenizer::Tokenizer::from_gguf(g)?;
    let mut m = forward::Gemma4Model::new(g)?;
    let stop = stop_ids(&tok);
    let ctx = crate::ctx_limit(m.cfg.n_ctx_train);
    let mut msgs: Vec<(String, String)> = system.into_iter().map(|s| ("system".to_string(), s)).collect();
    let mut first_user = true;
    loop {
        print!("{}", crate::term::prompt());
        std::io::stdout().flush()?;
        let mut line = String::new();
        if std::io::stdin().lock().read_line(&mut line)? == 0 { break; }
        if line.trim().is_empty() { continue; }
        let mut text = line.trim_end().to_string();
        if first_user {
            first_user = false;
            if let Some((grids, _)) = images && !text.contains("<image>") {
                text = format!("{}{}", "<image>".repeat(grids.len()), text);
            }
        }
        msgs.push(("user".into(), text));
        let view: Vec<(&str, &str)> = msgs.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
        let seq = prompt_seq(&tok, &chat_prompt(&view, think), images)?;
        let ids: Vec<u32> = seq.iter().map(|(id, _)| *id).collect();
        if ids.len() >= ctx {
            crate::say!("context full ({} tokens)", ids.len());
            break;
        }
        let mut keep = if m.toks(0).len() < ids.len() && ids.starts_with(m.toks(0)) { m.toks(0).len() } else { m.reset(); 0 };
        if keep >= seq.len() { m.reset(); keep = 0; }
        let logits = feed(&mut m, &seq[keep..])?;
        let room = n.min(ctx - ids.len());
        // A fresh sampler per reply: the penalties and DRY look back over one reply's tokens.
        let mut smp = sampler.clone();
        let (out, _) = decode_turn(&tok, &mut m, &stop, &mut smp, logits, room, &mut |t| {
            print!("{t}");
            let _ = std::io::stdout().flush();
            true
        }, None);
        println!();
        msgs.push(("assistant".into(), tok.decode(&out)?));
    }
    Ok(())
}

/// The chat of `rustingstrata serve` for gemma4 (see `serve::Own`): one request at a time, JSON or SSE.
/// `sampler` is the server's default, each request's own fields override it; prompt + reply limited
/// to the trained context; KV reused when the prompt extends it. Images in messages are encoded with
/// `mmproj` when given. `aux` is the MTP head (`--mtp-model`): when given, every step drafts the token after
/// its own and the target verifies both in one pass (see `decode_turn`).
pub fn serve<'a>(g: &'a Gguf, tok: &'a crate::tokenizer::Tokenizer, name: &'a str, mmproj: Option<&std::path::Path>, aux: Option<&'a Gguf>, sampler: crate::ops::Sampler, seed: Option<u64>) -> anyhow::Result<crate::serve::Own<'a>> {
    use serde_json::json;
    use std::io::Write;
    gpu_defaults();
    let mut m = forward::Gemma4Model::new(g)?;
    // The MTP head: the GPU drafter (option B) when the decode is resident and the assistant fits — it drafts off
    // the card's own K/V, no host mirror. Anything that does not fit (a host decode, a card without room for the
    // assistant) falls back to the host drafter and its K/V mirror.
    let mut drafter = None;
    if let Some(a) = aux {
        let gpu = if m.is_resident() { m.enable_gpu_mtp(a) } else { Err(anyhow::anyhow!("the decode is not resident")) };
        match gpu {
            Ok(()) => crate::say!("gemma4: the MTP drafter runs on the card"),
            Err(e) => {
                crate::say!("gemma4: the GPU MTP drafter is unavailable ({e:#}); the host drafter takes over");
                drafter = Some(mtp::MtpDrafter::new(a, &m.cfg)?);
            }
        }
    }
    // The resident MTP verify (R3): the drafter reads the target's K/V through the host mirror of the K/V
    // owner layers, which the resident decode keeps in step with the card's cache.
    if m.is_resident() { if let Some(d) = &drafter { m.enable_kv_mirror(d.kv_mirror_layers())?; } }
    crate::serve::warm_up(tok, |ids| { m.prefill(ids); m.reset(); })?;
    let projector = mmproj.map(crate::vision::VisionProjector::open).transpose()?;
    let stop = stop_ids(tok);
    let ctx = crate::ctx_limit(m.cfg.n_ctx_train);
    // A video is every frame at `STRATA_VIDEO_FPS` (llama.cpp's `--video-fps`, 4 by default), at most
    // `STRATA_VIDEO_MAX_TOKENS` of the context (half of it by default): a longer video gets a lower rate.
    let video_fps = std::env::var("STRATA_VIDEO_FPS").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::vision::video::DEFAULT_FPS);
    let video_tokens = std::env::var("STRATA_VIDEO_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(ctx / 2);
    let mut visual = Some(vec![]);
    Ok(Box::new(move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| {
        // The request's sampling fields override the server's defaults, as elsewhere; its grammar masks the pick.
        let mut smp = request_sampler(&sampler, q, tok, name, seed)?;
        if let Some(l) = &mut smp.limit { l.eos.extend(&stop); }
        let mut grids = vec![];
        let mut embs = vec![];
        let mut atts = vec![];
        for msg in &q.messages {
            for src in &msg.images {
                let p = projector.as_ref().context("this server has no --mmproj")?;
                if let Some(url) = crate::chat::video_source(src) {
                    let bytes = crate::vision::load_remote_bytes(url, crate::vision::video::max_video_bytes()).context("video")?;
                    let t = std::time::Instant::now();
                    let set = crate::vision::video::encode_frames(p, &crate::vision::VideoSource::Bytes(bytes.into()), video_fps, video_tokens)?;
                    crate::say!("video: {} frames at {:.2} fps encoded in {:.1} s", set.frames.len(), set.fps, t.elapsed().as_secs_f64());
                    atts.push(Attachment::video(set.marks));
                    for (grid, feats) in set.frames { grids.push(grid); embs.push(feats); }
                    continue;
                }
                let img = crate::vision::load_image(src)?;
                let (feats, nx, ny) = crate::vision::encode_image(p, &img)?;
                grids.push((nx, ny));
                embs.push(feats);
                atts.push(Attachment::image());
            }
        }
        let images = if grids.is_empty() { None } else { Some((&grids[..], &embs[..])) };
        let prompt = render(&q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking.unwrap_or(false));
        let seq = prompt_seq_with(&tok, &prompt, &atts, images)?;
        let ids: Vec<u32> = seq.iter().map(|(id, _)| *id).collect();
        anyhow::ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx - 1));
        let t = std::time::Instant::now();
        #[cfg(feature = "cvec")]
        let cvec_ok = if m.has_cvec() {
            let want = q.cvec.unwrap_or_else(crate::cvec::active_enabled);
            let ok = m.cvec_kv_on() == want;
            if !ok { m.set_cvec_enabled(want); }
            ok
        } else {
            true
        };
        #[cfg(not(feature = "cvec"))]
        let cvec_ok = true;
        let keep = if reusable_prefix(m.toks(0), visual.as_ref(), &ids, &seq, cvec_ok) {
            m.toks(0).len()
        } else {
            m.reset();
            visual = None;
            0
        };
        // A failed feed leaves part of the prompt in the cache, so the next request starts over.
        if q.stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let logits = match crate::serve::alive_prompt(c, q, name, ids.len(), || { crate::term::reused(keep); feed(&mut m, &seq[keep..]) }) {
            Ok(l) => l,
            Err(e) => {
                m.reset();
                visual = None;
                // The head of a stream is out, so the error is its last line (a response with a status cannot follow).
                if !q.stream { return Err(e); }
                crate::say!("request: {e:#}");
                let _ = write!(c, "data: {}\n\n", json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}));
                return Ok(crate::serve::Done { prompt: ids.len(), cached: keep, completion: 0, prefill_s: t.elapsed().as_secs_f64(), finish: "error", drafts: None });
            }
        };
        visual = visual_snapshot(&seq);
        let prefill_s = t.elapsed().as_secs_f64();
        let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx - ids.len());
        let stream = q.stream;
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let tools_on = q.tool_calls && !q.tools.is_empty();
        let mut hold = crate::chat::Hold::new(tools_on, q.stop.clone()).tagged(CALL_OPEN);
        // `decode_turn` finishes with "stop" when the callback ends the reply.
        let (out, done) = decode_turn(&tok, &mut m, &stop, &mut smp, logits, n, &mut |t| {
            let t = hold.push(t);
            (!stream || t.is_empty() || write!(c, "data: {}\n\n", chunk(json!({"content": t}), None)).is_ok()) && !hold.stopped
        }, drafter.as_ref());
        let calls = if tools_on { parse_calls(&hold.text) } else { None };
        let done = if calls.is_some() { "tool_calls" } else { done };
        let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
            let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": crate::serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect();
            if stream { json!({"tool_calls": c}) } else { json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c}) }
        };
        let d = crate::serve::Done { prompt: ids.len(), cached: keep, completion: out.len(), prefill_s, finish: done, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": keep}});
        if stream {
            match &calls {
                Some(x) => { let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None)); }
                None if !hold.rest().is_empty() => { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
                None => {}
            }
            let mut last = chunk(json!({}), Some(done));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": done}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    }))
}

/// The chat of `rustingstrata serve` for gemma4 with `--parallel > 1` (see `serve::OwnParHandle`): a scheduler
/// thread (`sched`) owns the model — the GGUF moves into it — and its slots; every request runs on its own thread
/// and this closure answers it through the scheduler's channels. The same limits as `serve`: `sampler` is the
/// server's default and each request's fields override it, prompt + reply within the trained context, the KV of a
/// slot reused when the prompt extends it, images/video with `mmproj`.
/// `aux` is the MTP head's GGUF (`--mtp-model`): the scheduler drafts for every running request.
pub fn serve_par<'a>(g: Gguf, tok: &'a crate::tokenizer::Tokenizer, name: &'a str, mmproj: Option<&std::path::Path>, slots: usize, aux: Option<Gguf>, sampler: crate::ops::Sampler, seed: Option<u64>) -> anyhow::Result<crate::serve::OwnParHandle<'a>> {
    use serde_json::json;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    gpu_defaults();
    // The config and the warm-up tokens are checked and encoded here: the scheduler thread has neither the
    // parsed config nor the tokenizer.
    let cfg = Gemma4Config::from_gguf(&g)?;
    let wids = crate::serve::warm_ids(tok)?;
    let projector = mmproj.map(crate::vision::VisionProjector::open).transpose()?;
    let stop = stop_ids(tok);
    let ctx = crate::ctx_limit(cfg.n_ctx_train);
    let video_fps = std::env::var("STRATA_VIDEO_FPS").ok().and_then(|v| v.parse().ok()).unwrap_or(crate::vision::video::DEFAULT_FPS);
    let video_tokens = std::env::var("STRATA_VIDEO_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(ctx / 2);
    let (tx, rx) = std::sync::mpsc::channel::<sched::Cmd>();
    let owner = std::sync::Arc::new(AtomicU64::new(0));
    let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    // The scheduler reports its model load and warm-up back here: a load error fails this call (the load fails
    // cleanly) instead of leaving a healthy server whose every request dies on a dead thread.
    let (ready_tx, ready_rx) = std::sync::mpsc::channel::<anyhow::Result<()>>();
    // The thread gets its own clone; the handle keeps `done` for the loader to wait on (below).
    let done_thread = done.clone();
    std::thread::Builder::new().name("gemma4-sched".into()).spawn(move || sched::run(g, aux, wids, rx, slots, done_thread, ready_tx))?;
    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e.context("gemma4 scheduler: the model did not load")),
        Err(_) => anyhow::bail!("the gemma4 scheduler ended before the model loaded"),
    }
    let client = move |c: &mut std::net::TcpStream, q: &crate::serve::ChatRequest| -> anyhow::Result<crate::serve::Done> {
        // The request's sampling fields override the server's defaults, as elsewhere; its grammar masks the pick.
        let mut smp = request_sampler(&sampler, q, tok, name, seed)?;
        if let Some(l) = &mut smp.limit { l.eos.extend(&stop); }
        let mut grids = vec![];
        let mut embs = vec![];
        let mut atts = vec![];
        for msg in &q.messages {
            for src in &msg.images {
                let p = projector.as_ref().context("this server has no --mmproj")?;
                if let Some(url) = crate::chat::video_source(src) {
                    let bytes = crate::vision::load_remote_bytes(url, crate::vision::video::max_video_bytes()).context("video")?;
                    let t = std::time::Instant::now();
                    let set = crate::vision::video::encode_frames(p, &crate::vision::VideoSource::Bytes(bytes.into()), video_fps, video_tokens)?;
                    crate::say!("video: {} frames at {:.2} fps encoded in {:.1} s", set.frames.len(), set.fps, t.elapsed().as_secs_f64());
                    atts.push(Attachment::video(set.marks));
                    for (grid, feats) in set.frames { grids.push(grid); embs.push(feats); }
                    continue;
                }
                let img = crate::vision::load_image(src)?;
                let (feats, nx, ny) = crate::vision::encode_image(p, &img)?;
                grids.push((nx, ny));
                embs.push(feats);
                atts.push(Attachment::image());
            }
        }
        let images = if grids.is_empty() { None } else { Some((&grids[..], &embs[..])) };
        let prompt = render(&q.messages, &q.tools, q.think.unwrap_or(false), q.preserve_thinking.unwrap_or(false));
        let seq = prompt_seq_with(&tok, &prompt, &atts, images)?;
        let ids: Vec<u32> = seq.iter().map(|(id, _)| *id).collect();
        anyhow::ensure!(ids.len() < ctx, "{}", crate::serve::too_long(ids.len(), ctx - 1));
        let n = q.max_tokens.unwrap_or(usize::MAX).min(ctx - ids.len());
        let stream = q.stream;
        let t = std::time::Instant::now();
        let (back, rb) = std::sync::mpsc::channel::<sched::Ev>();
        let who = owner.fetch_add(1, Relaxed);
        let seq: Vec<(u32, Option<Vec<f32>>)> = seq.into_iter().map(|(id, e)| (id, e.map(|e| e.to_vec()))).collect();
        #[cfg(feature = "cvec")]
        let cvec = q.cvec;
        #[cfg(not(feature = "cvec"))]
        let cvec = None;
        // Sent before the head goes out: a scheduler that ended answers a clean error, not a half-written stream.
        tx.send(sched::Cmd::Chat(sched::Job { seq, smp, n, stop: stop.clone(), cvec, owner: who, back }))
            .map_err(|_| anyhow::anyhow!("the scheduler ended"))?;
        // The head of a stream goes out before the wait, so a client with a time limit for the head keeps waiting.
        if stream && !q.head_sent { let _ = write!(c, "{}", crate::serve::sse_head(c)); }
        let chunk = |d: serde_json::Value, fin: Option<&str>| json!({"object": "chat.completion.chunk", "model": name, "choices": [{"index": 0, "delta": d, "finish_reason": fin}]});
        let tools_on = q.tool_calls && !q.tools.is_empty();
        let mut hold = crate::chat::Hold::new(tools_on, q.stop.clone()).tagged(CALL_OPEN);
        let (mut out, mut shown) = (Vec::with_capacity(n.min(4096)), 0usize);
        let (mut prefill_s, mut cached) = (0.0, 0usize);
        // Every way out of the wait assigns it (a stream error is the last line, a gone client ends the reply).
        let finish;
        'wait: loop {
            let ev = match rb.recv_timeout(std::time::Duration::from_secs(15)) {
                Ok(ev) => ev,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    // A long prefill sends nothing: a comment every 15 s keeps the client reading (as `serve::alive`).
                    if stream && write!(c, ": keep-alive\n\n").is_err() { let _ = tx.send(sched::Cmd::Cancel(who)); finish = "stop"; break 'wait; }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => { finish = "error"; break 'wait; }
            };
            match ev {
                sched::Ev::Tok(id) => {
                    out.push(id);
                    crate::term::decoded(1);
                    let s = tok.decode(&out).unwrap_or_default();
                    if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
                        let d = hold.push(&s[shown..]);
                        shown = s.len();
                        if !d.is_empty() {
                            let ok = !stream || write!(c, "data: {}\n\n", chunk(json!({"content": d}), None)).is_ok();
                            // A stop string or a client that left ends the reply; the slot goes back at once.
                            if !ok || hold.stopped { let _ = tx.send(sched::Cmd::Cancel(who)); finish = "stop"; break 'wait; }
                        }
                    }
                }
                sched::Ev::Done { cached: k, prefill_s: ps, finish: f, .. } => { finish = f; prefill_s = ps; cached = k; break 'wait; }
                sched::Ev::Err(e) => {
                    // The head of a stream is out, so the error is its last line (a response with a status cannot follow).
                    if stream {
                        crate::say!("request: {e}");
                        let _ = write!(c, "data: {}\n\n", json!({"error": {"message": e, "type": "server_error"}}));
                        finish = "error";
                        break 'wait;
                    }
                    return Err(anyhow::anyhow!(e));
                }
            }
        }
        let calls = if tools_on { parse_calls(&hold.text) } else { None };
        let finish = if calls.is_some() { "tool_calls" } else { finish };
        let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
            let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                let mut c = json!({"id": crate::serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                if stream { c["index"] = k.into(); }
                c
            }).collect();
            if stream { json!({"tool_calls": c}) } else { json!({"role": "assistant", "content": if content.is_empty() { None } else { Some(content) }, "tool_calls": c}) }
        };
        let d = crate::serve::Done { prompt: ids.len(), cached, completion: out.len(), prefill_s, finish, drafts: None };
        let timings = d.timings(t);
        let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(), "prompt_tokens_details": {"cached_tokens": cached}});
        if stream {
            match &calls {
                Some(x) => { let _ = write!(c, "data: {}\n\n", chunk(calls_json(x, true), None)); }
                None if !hold.rest().is_empty() => { let _ = write!(c, "data: {}\n\n", chunk(json!({"content": hold.rest()}), None)); }
                None => {}
            }
            let mut last = chunk(json!({}), Some(finish));
            last["usage"] = usage;
            last["timings"] = timings;
            let _ = write!(c, "data: {last}\n\ndata: [DONE]\n\n");
        } else {
            let message = match &calls { Some(x) => calls_json(x, false), None => json!({"role": "assistant", "content": hold.text}) };
            let b = json!({"object": "chat.completion", "model": name, "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage, "timings": timings});
            crate::serve::send(c, "200 OK", "application/json", &b.to_string());
        }
        Ok(d)
    };
    Ok(crate::serve::OwnParHandle { chat: std::sync::Arc::new(client), slots, done })
}

/// EOS plus the end-of-turn token that llama.cpp treats as EOG for gemma4.
fn stop_ids(tok: &crate::tokenizer::Tokenizer) -> Vec<u32> {
    let mut e = tok.eos_ids();
    if let Some(t) = tok.token_id("<turn|>") && !e.contains(&t) { e.push(t); }
    e
}

/// The request's sampling fields over the server's sampler `smp`, with its grammar: as the main engine's server —
/// the random state starts from the request's `seed`, else the server's, else the clock, so requests without one
/// differ; DRY gets the model's breaker tokens (`name` keys their cache).
fn request_sampler(smp: &crate::ops::Sampler, q: &crate::serve::ChatRequest, tok: &crate::tokenizer::Tokenizer, name: &str, seed: Option<u64>) -> anyhow::Result<crate::ops::Sampler> {
    let mut smp = smp.clone();
    if let Some(t) = q.temperature { smp.temp = t; }
    if let Some(k) = q.top_k { smp.top_k = k; }
    if let Some(p) = q.top_p { smp.top_p = p; }
    if let Some(p) = q.min_p { smp.min_p = p; }
    if let Some(p) = q.presence_penalty { smp.presence = p; }
    if let Some(f) = q.frequency_penalty { smp.frequency = f; }
    if let Some(r) = q.repeat_penalty { smp.repeat = r; }
    if let Some(n) = q.penalty_last_n { smp.last_n = n; }
    if let Some(d) = q.dry_multiplier { smp.dry_mult = d; }
    if let Some(d) = q.dry_base { smp.dry_base = d; }
    if let Some(d) = q.dry_allowed_length { smp.dry_allowed = d; }
    if smp.dry_mult > 0.0 { smp.dry_breakers = crate::ops::dry_breakers(tok, name); }
    smp.rng = crate::ops::seed(q.seed.or(seed));
    smp.limit = crate::grammar::Constraint::new(q, tok)?;
    Ok(smp)
}

/// One reply of one slot: `smp` picks each token (its grammar `limit`, when any, masks the pick). A raw greedy
/// sampler takes the plain greedy path — the bits identical to before sampling existed, and the MTP drafter runs
/// (a grammar masks the greedy pick, and a sampled draw cannot verify a draft, so a sampled request gets no
/// drafts). With an MTP drafter and no grammar, each step also drafts the token after its own and the target
/// verifies both in one fused pass (`step_rows_slot`), so an accepted draft is a token for free; a rejected one is
/// rolled back out of the caches and the corrected token comes from the next pick. The bits stay those of the
/// plain pass.
fn decode_turn(
    tok: &crate::tokenizer::Tokenizer,
    m: &mut forward::Gemma4Model,
    stop: &[u32],
    smp: &mut crate::ops::Sampler,
    mut logits: Vec<f32>,
    n: usize,
    emit: &mut dyn FnMut(&str) -> bool,
    mtp: Option<&mtp::MtpDrafter>,
) -> (Vec<u32>, &'static str) {
    let (mut out, mut shown, mut done) = (vec![], 0, "length");
    // An accepted draft: already in the caches, and `logits` are those after it.
    let mut ahead: Option<u32> = None;
    // The GPU drafter (option B) when the model has one resident; the host `mtp` head otherwise.
    let gpu = m.has_gpu_mtp();
    let (d0, a0) = if gpu { m.gpu_mtp_stats() } else { mtp.map_or((0, 0), |d| (d.drafted(), d.accepted())) };
    // Time per part of the MTP loop, printed with the stats (STRATA_G4_MTP_STATS=1).
    let (mut t_dra, mut t_ver, mut t_stp) = (0f64, 0f64, 0f64);
    // A GPU draft that fails once is reported once; the reply goes on without drafts.
    let mut draft_err = false;
    for i in 0..n {
        let (next, cached) = match ahead.take() {
            Some(d) => (d, true),
            None => (if smp.is_raw_greedy() { crate::grammar::greedy(&mut smp.limit, &mut logits) } else { smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32 }, false),
        };
        if stop.contains(&next) { done = "stop"; break; }
        out.push(next);
        crate::term::decoded(1);
        let s = tok.decode(&out).unwrap_or_default();
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            let ok = emit(&s[shown..]);
            shown = s.len();
            if !ok { done = "stop"; break; }
        }
        if cached { continue; }
        // Only when the draft has room to be emitted (the step after this one), and only for a raw greedy sampler.
        // The GPU drafter drafts off the card's own K/V when the model has one; the host `mtp` head otherwise.
        if smp.is_raw_greedy() && i + 2 < n && (gpu || mtp.is_some()) {
            let t0 = std::time::Instant::now();
            let d = if gpu {
                match m.draft_gpu(0, next) {
                    Ok(d) => Some(d),
                    Err(e) => { if !draft_err { crate::say!("gemma4: the GPU MTP draft failed ({e:#}); the reply goes on without drafts"); draft_err = true; } None }
                }
            } else if let Some(drafter) = mtp {
                Some(drafter.propose(m, 0, next))
            } else { None };
            t_dra += t0.elapsed().as_secs_f64();
            if let Some(d) = d {
                if !stop.contains(&d) {
                    // The target takes `[next, d]` in one pass; `d` is accepted iff row 0's greedy pick is it.
                    // On accept the slot keeps `d` and the hidden of its position; on reject `d` goes back out.
                    let t0 = std::time::Instant::now();
                    let (lgs, hids) = m.step_rows_slot(0, &[next, d]);
                    t_ver += t0.elapsed().as_secs_f64();
                    let mut g0 = lgs[0].clone();
                    if crate::grammar::greedy(&mut None, &mut g0) == d {
                        if gpu { m.note_gpu_mtp_accepted(); } else if let Some(drafter) = mtp { drafter.note_accepted(); }
                        m.set_slot_hidden(0, hids[1].clone());
                        logits = lgs[1].clone();
                        ahead = Some(d);
                        continue;
                    }
                    m.rollback_slot(0, 1);
                    m.set_slot_hidden(0, hids[0].clone());
                    logits = lgs[0].clone();
                    continue;
                }
            }
        }
        if i + 1 < n { let t0 = std::time::Instant::now(); logits = m.step(next); t_stp += t0.elapsed().as_secs_f64(); }
    }
    if gpu || mtp.is_some() {
        let (dd, da) = if gpu {
            let (x, y) = m.gpu_mtp_stats();
            (x - d0, y - a0)
        } else {
            let drafter = mtp.unwrap();
            (drafter.drafted() - d0, drafter.accepted() - a0)
        };
        if std::env::var_os("STRATA_G4_MTP_STATS").is_some() {
            crate::say!("mtp{}: drafted {dd}, accepted {da} ({:.0}%), drafter {:.0} ms, verify {:.0} ms, steps {:.0} ms",
                if gpu { " (gpu)" } else { "" },
                if dd > 0 { 100.0 * da as f64 / dd as f64 } else { 0.0 }, 1000.0 * t_dra, 1000.0 * t_ver, 1000.0 * t_stp);
        }
    }
    (out, done)
}

fn decode(tok: &crate::tokenizer::Tokenizer, m: &mut forward::Gemma4Model, mut logits: Vec<f32>, n: usize, smp: &mut crate::ops::Sampler) -> anyhow::Result<()> {
    use std::io::Write;
    let eos = tok.eos_ids();
    forward::PROF.iter().for_each(|a| a.store(0, std::sync::atomic::Ordering::Relaxed));
    let t_dec = std::time::Instant::now();
    let (mut out, mut shown) = (vec![], 0);
    let forced: Vec<u32> = std::env::var("STRATA_G4_FORCE").ok().and_then(|p| std::fs::read_to_string(p).ok()).map(|t| t.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
    for i in 0..n {
        // A raw greedy sampler takes the plain argmax (the bits identical to before sampling); any sampling draws.
        let mut next = if smp.is_raw_greedy() { logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32 } else { smp.pick(&logits).unwrap_or_else(|_| crate::ops::argmax(&logits)) as u32 };
        if std::env::var_os("STRATA_G4_TOP5").is_some() {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lz = mx as f64 + logits.iter().map(|&l| ((l - mx) as f64).exp()).sum::<f64>().ln();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let t: Vec<String> = idx[..5].iter().map(|&k| format!("{k}:{:.4}", logits[k] as f64 - lz)).collect();
            crate::say!("TOP5 {i} {}", t.join(" "));
        }
        if let Some(&f) = forced.get(i) { next = f; }
        if eos.contains(&next) { break; }
        out.push(next);
        let s = tok.decode(&out)?;
        if !s.ends_with('\u{FFFD}') && s.len() > shown && s.is_char_boundary(shown) {
            print!("{}", &s[shown..]);
            std::io::stdout().flush()?;
            shown = s.len();
        }
        if i + 1 < n { logits = m.step(next); }
    }
    println!();
    if std::env::var_os("STRATA_G4_PROF").is_some() {
        let p: Vec<f64> = forward::PROF.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();
        crate::say!("PROF decode {:.1} ms/token over {n} tokens", t_dec.elapsed().as_secs_f64() * 1e3 / n as f64);
        crate::say!("PROF ms attn={:.0} (prep={:.0} qkv={:.0} core={:.0} wo={:.0}) ffn={:.0} (router={:.0} card={:.0} cpu_exp={:.0}) head={:.0}", p[0], p[11], p[6], p[7], p[8], p[1], p[10], p[4], p[5], p[2]);
    }
    Ok(())
}

#[cfg(test)]
mod chat_tests {
    use super::{VISUAL_CACHE_BYTES, chat_prompt, reusable_prefix, visual_snapshot};

    #[test]
    fn prefix_reuse_checks_image_rows() {
        let red = [1.0, 0.0];
        let blue = [0.0, 1.0];
        let cached = [2, 3, 3, 4];
        let ids = [2, 3, 3, 4, 5];
        let seq = [(2, None), (3, Some(&red[..])), (3, Some(&red[..])), (4, None), (5, None)];
        let visual = visual_snapshot(&seq[..cached.len()]);
        assert!(reusable_prefix(&cached, visual.as_ref(), &ids, &seq, true));

        let mut changed = seq;
        changed[2].1 = Some(&blue);
        assert!(!reusable_prefix(&cached, visual.as_ref(), &ids, &changed, true));

        let mut missing = seq;
        missing[2].1 = None;
        assert!(!reusable_prefix(&cached, visual.as_ref(), &ids, &missing, true));

        let mut extra = seq;
        extra[3].1 = Some(&blue);
        assert!(!reusable_prefix(&cached, visual.as_ref(), &ids, &extra, true));

        let shifted = [(2, None), (3, None), (3, Some(&red[..])), (4, Some(&red[..])), (5, None)];
        assert!(!reusable_prefix(&cached, visual.as_ref(), &ids, &shifted, true));

        assert!(!reusable_prefix(&cached, None, &ids, &seq, true));

        let mut appended = seq;
        appended[4] = (3, Some(&blue));
        assert!(reusable_prefix(&cached, visual.as_ref(), &[2, 3, 3, 4, 3], &appended, true));
    }

    #[test]
    fn prefix_reuse_invalidates_on_cvec_change() {
        let red = [1.0, 0.0];
        let cached = [2, 3, 4];
        let ids = [2, 3, 4, 5];
        let img_seq = [(2, None), (3, Some(&red[..])), (4, None), (5, None)];
        let img_visual = visual_snapshot(&img_seq[..cached.len()]);
        assert!(reusable_prefix(&cached, img_visual.as_ref(), &ids, &img_seq, true));
        assert!(!reusable_prefix(&cached, img_visual.as_ref(), &ids, &img_seq, false));

        let text_seq = [(2, None), (3, None), (4, None), (5, None)];
        let text_visual = visual_snapshot(&text_seq[..cached.len()]);
        assert!(reusable_prefix(&cached, text_visual.as_ref(), &ids, &text_seq, true));
        assert!(!reusable_prefix(&cached, text_visual.as_ref(), &ids, &text_seq, false));
    }

    #[test]
    fn visual_snapshot_drops_when_over_budget() {
        let row = vec![0.0f32; 1024];
        let count = VISUAL_CACHE_BYTES / std::mem::size_of_val(row.as_slice()) + 1;
        let seq: Vec<(u32, Option<&[f32]>)> = (0..count).map(|_| (3, Some(row.as_slice()))).collect();
        assert!(visual_snapshot(&seq).is_none());
    }

    #[test]
    fn text_prefix_reuse() {
        let seq = [(2, None), (3, None), (4, None)];
        let visual = visual_snapshot(&seq[..2]);
        assert!(reusable_prefix(&[2, 3], visual.as_ref(), &[2, 3, 4], &seq, true));
    }

    #[test]
    fn prompt_matches_template() {
        assert_eq!(chat_prompt(&[("user", "Hi")], false), "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], false),
            "<|turn>system\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(chat_prompt(&[("system", "Be brief."), ("user", "Hi")], true),
            "<|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(chat_prompt(&[("user", "Hi")], true),
            "<|turn>system\n<|think|>\n<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
        assert_eq!(
            chat_prompt(&[("user", "Hi"), ("assistant", "<|channel>thought\nsecret\n<channel|>Hello")], false),
            "<|turn>user\nHi<turn|>\n<|turn>model\nHello<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
    }
}

#[cfg(test)]
mod tool_tests {
    use super::{Msg, render, parse_calls};
    use crate::chat::{Json, tool_def};

    const TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"Weather now.\nUse for cities.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"unit":{"type":"string","enum":["c","f"]},"days":{"type":"integer","minimum":1},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object","properties":{"deep":{"type":"boolean"}},"required":["deep"]},"note":{"type":"string","nullable":true}},"required":["city"]}}},{"type":"function","function":{"name":"ping","description":"","parameters":{}}}]"#;
    const HIST: &str = r#"[{"role":"system","content":"S"},{"role":"user","content":"weather?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"city":"Kyiv","days":3}}},{"id":"c2","type":"function","function":{"name":"ping","arguments":{}}}]},{"role":"tool","tool_call_id":"c1","content":"sun"},{"role":"tool","tool_call_id":"c2","content":"{\"ok\": true}"},{"role":"user","content":"thanks"},{"role":"assistant","content":"sunny"}]"#;

    fn tools() -> Vec<Json> {
        match serde_json::from_str::<Json>(TOOLS).unwrap() {
            Json::Arr(a) => a.iter().map(|t| tool_def(t).unwrap()).collect(),
            _ => unreachable!(),
        }
    }

    fn msgs(s: &str) -> Vec<Msg> {
        match serde_json::from_str::<Json>(s).unwrap() {
            Json::Arr(a) => a.iter().map(|m| Msg::from_json(m).unwrap()).collect(),
            _ => unreachable!(),
        }
    }

    #[test]
    fn render_matches_official_template_goldens() {
        let tools = tools();
        let user = msgs(r#"[{"role":"user","content":"Hi"}]"#);
        assert_eq!(render(&user, &[], false, false), "<|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        let weather = msgs(r#"[{"role":"user","content":"weather?"}]"#);
        assert_eq!(render(&weather, &tools, false, false), "<|turn>system\n<|tool>declaration:get_weather{description:<|\"|>Weather now.\nUse for cities.<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>},note:{nullable:true,type:<|\"|>STRING<|\"|>},opts:{properties:{deep:{type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>deep<|\"|>],type:<|\"|>OBJECT<|\"|>},tags:{items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:ping{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(render(&weather, &tools, true, false), "<|turn>system\n<|think|>\n<|tool>declaration:get_weather{description:<|\"|>Weather now.\nUse for cities.<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>},note:{nullable:true,type:<|\"|>STRING<|\"|>},opts:{properties:{deep:{type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>deep<|\"|>],type:<|\"|>OBJECT<|\"|>},tags:{items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:ping{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n");
        let hist = msgs(HIST);
        assert_eq!(render(&hist, &tools, false, false), "<|turn>system\nS<|tool>declaration:get_weather{description:<|\"|>Weather now.\nUse for cities.<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>},note:{nullable:true,type:<|\"|>STRING<|\"|>},opts:{properties:{deep:{type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>deep<|\"|>],type:<|\"|>OBJECT<|\"|>},tags:{items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:ping{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Kyiv<|\"|>,days:3}<tool_call|><|tool_call>call:ping{}<tool_call|><|tool_response>response:get_weather{value:<|\"|>sun<|\"|>}<tool_response|><|tool_response>response:ping{value:<|\"|>{\"ok\": true}<|\"|>}<tool_response|><turn|>\n<|turn>user\nthanks<turn|>\n<|turn>model\nsunny<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        assert_eq!(render(&hist[..4], &tools, false, false), "<|turn>system\nS<|tool>declaration:get_weather{description:<|\"|>Weather now.\nUse for cities.<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>},note:{nullable:true,type:<|\"|>STRING<|\"|>},opts:{properties:{deep:{type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>deep<|\"|>],type:<|\"|>OBJECT<|\"|>},tags:{items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:ping{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\nweather?<turn|>\n<|turn>model\n<|tool_call>call:get_weather{city:<|\"|>Kyiv<|\"|>,days:3}<tool_call|><|tool_call>call:ping{}<tool_call|><|tool_response>response:get_weather{value:<|\"|>sun<|\"|>}<tool_response|>");
        let rl = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"plan"}]"#);
        assert_eq!(render(&rl, &[], false, false), "<|turn>user\nq<turn|>\n<|turn>model\n<|channel>thought\nplan\n<channel|>a<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        let re = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"a","reasoning_content":"plan"},{"role":"user","content":"q2"}]"#);
        assert_eq!(render(&re, &[], false, false), "<|turn>user\nq<turn|>\n<|turn>model\na<turn|>\n<|turn>user\nq2<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
        let pt = msgs(r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","reasoning_content":"plan","tool_calls":[{"id":"c1","type":"function","function":{"name":"ping","arguments":{}}}]},{"role":"tool","tool_call_id":"c1","content":"pong"},{"role":"user","content":"q2"}]"#);
        assert_eq!(render(&pt, &tools, false, true), "<|turn>system\n<|tool>declaration:get_weather{description:<|\"|>Weather now.\nUse for cities.<|\"|>,parameters:{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>},days:{type:<|\"|>INTEGER<|\"|>},note:{nullable:true,type:<|\"|>STRING<|\"|>},opts:{properties:{deep:{type:<|\"|>BOOLEAN<|\"|>}},required:[<|\"|>deep<|\"|>],type:<|\"|>OBJECT<|\"|>},tags:{items:{type:<|\"|>STRING<|\"|>},type:<|\"|>ARRAY<|\"|>},unit:{enum:[<|\"|>c<|\"|>,<|\"|>f<|\"|>],type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|><|tool>declaration:ping{description:<|\"|><|\"|>}<tool|><turn|>\n<|turn>user\nq<turn|>\n<|turn>model\n<|channel>thought\nplan\n<channel|><|tool_call>call:ping{}<tool_call|><|tool_response>response:ping{value:<|\"|>pong<|\"|>}<tool_response|><turn|>\n<|turn>user\nq2<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
    }

    #[test]
    fn parse_calls_reads_dsl_and_rejects_malformed() {
        let dsl = r#"<|tool_call>call:get_weather{city:<|"|>Kyiv<|"|>,days:3}<tool_call|><|tool_call>call:ping{}<tool_call|>"#;
        assert_eq!(parse_calls(dsl), Some((String::new(), vec![
            ("get_weather".into(), r#"{"city": "Kyiv", "days": 3}"#.into()),
            ("ping".into(), "{}".into()),
        ])));
        let reply = r#"<|channel>thought
plan
<channel|>Checking.<|tool_call>call:complex{a:<|"|>b,c<|"|>,flag:true,n:null,arr:[1,2.5],obj:{k:<|"|>v<|"|>}}<tool_call|>"#;
        assert_eq!(parse_calls(reply), Some(("Checking.".into(), vec![
            ("complex".into(), r#"{"a": "b,c", "flag": true, "n": null, "arr": [1, 2.5], "obj": {"k": "v"}}"#.into()),
        ])));
        assert_eq!(parse_calls("just text"), None);
        assert_eq!(parse_calls(r#"<|tool_call>call:f{a:<|"|>x<|"|>"#), None);
        assert_eq!(parse_calls(r#"<|tool_call>call:f{a:1}<tool_call|> trailing"#), None);
        assert_eq!(parse_calls(r#"<|tool_call>call:f{a:}<tool_call|>"#), None);
        assert_eq!(parse_calls(r#"<|tool_call>call:bad name{}<tool_call|>"#), None);
    }
}
