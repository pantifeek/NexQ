use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use reqwest::{redirect::Policy, Client, Method, Url};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::{cancellable, CustomAuthType, CustomClient, GenerationParams, LLMError};

const NATIVE_OPTION: &str = "nexq_open_webui_native";
const TOOL_IDS_OPTION: &str = "nexq_open_webui_tool_ids";
const MAX_HISTORY_BYTES: usize = 48_000;
const MAX_HISTORY_TURNS: usize = 12;

#[derive(Eq, Hash, PartialEq)]
struct SessionKey {
    meeting: String,
    server: Url,
    model: String,
    credential: [u8; 32],
}

#[derive(Default)]
struct Session {
    chat_id: Option<Uuid>,
    last_assistant: Option<Uuid>,
    turns: VecDeque<(String, String)>,
}

impl Session {
    fn remember(&mut self, user: String, assistant: String) {
        self.turns.push_back((user, assistant));
        while self.turns.len() > MAX_HISTORY_TURNS
            || self
                .turns
                .iter()
                .map(|(u, a)| u.len() + a.len())
                .sum::<usize>()
                > MAX_HISTORY_BYTES
        {
            self.turns.pop_front();
        }
    }
}

type SessionHandle = Arc<tokio::sync::Mutex<Session>>;
static SESSIONS: LazyLock<Mutex<HashMap<SessionKey, SessionHandle>>> =
    LazyLock::new(Mutex::default);

pub(crate) fn close_native_meeting(meeting_id: &str) {
    SESSIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|key, _| key.meeting != meeting_id);
}

pub(super) fn enabled(extra: Option<&Map<String, Value>>) -> bool {
    extra
        .and_then(|extra| extra.get(NATIVE_OPTION))
        .and_then(Value::as_bool)
        == Some(true)
}

pub(super) fn generic_options(mut extra: Option<Map<String, Value>>) -> Option<Map<String, Value>> {
    if let Some(fields) = extra.as_mut() {
        fields.remove(NATIVE_OPTION);
        fields.remove(TOOL_IDS_OPTION);
    }
    extra
}

fn api_base(base: &str) -> Result<Url, LLMError> {
    let invalid = || {
        LLMError::NotConfigured(
            "Open WebUI Native needs an Open WebUI Base URL ending in /api or /api/v1.".into(),
        )
    };
    let mut url = Url::parse(base).map_err(|_| invalid())?;
    if !matches!(url.scheme(), "http" | "https")
        || url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(invalid());
    }
    let path = url.path().trim_end_matches('/');
    let path = path
        .strip_suffix("/api/v1")
        .or_else(|| path.strip_suffix("/api"))
        .ok_or_else(invalid)?;
    url.set_path(&format!("{path}/api/"));
    Ok(url)
}

struct Connection<'a> {
    provider: &'a CustomClient,
    client: Client,
    api: Url,
    params: &'a GenerationParams,
}

impl Connection<'_> {
    async fn request(
        &self,
        method: Method,
        path: &str,
        body: Option<&Value>,
    ) -> Result<Value, LLMError> {
        let url = self
            .api
            .join(path)
            .map_err(|e| LLMError::InvalidResponse(e.to_string()))?;
        let mut request = self.provider.apply_auth(self.client.request(method, url));
        if let Some(body) = body {
            request = request.json(body);
        }
        let response = cancellable(self.params, request.send()).await??;
        let status = response.status();
        if !status.is_success() {
            let message = format!(
                "Open WebUI Native: {path} returned HTTP {}",
                status.as_u16()
            );
            return Err(if matches!(status.as_u16(), 401 | 403) {
                LLMError::AuthError(message)
            } else {
                LLMError::ProviderError(message)
            });
        }
        let event_stream = path == "chat/completions"
            && response
                .headers()
                .get(reqwest::header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.starts_with("text/event-stream"));
        let raw = cancellable(self.params, response.bytes()).await??;
        if raw.is_empty() || event_stream {
            return Ok(Value::Null);
        }
        serde_json::from_slice(&raw).map_err(|_| {
            LLMError::InvalidResponse(format!("Open WebUI Native: {path} did not return JSON"))
        })
    }
}

pub(super) async fn complete(
    provider: &CustomClient,
    meeting_id: &str,
    model: &str,
    mut messages: Vec<Value>,
    params: &GenerationParams,
    extra: Option<Map<String, Value>>,
) -> Result<String, LLMError> {
    let api = api_base(&provider.config.base_url)?;
    let tool_ids = extra
        .as_ref()
        .and_then(|fields| fields.get(TOOL_IDS_OPTION));
    if tool_ids.is_some_and(|ids| {
        !ids.as_array()
            .is_some_and(|ids| ids.iter().all(Value::is_string))
    }) {
        return Err(LLMError::NotConfigured(format!(
            "{TOOL_IDS_OPTION} must be an array of strings."
        )));
    }
    let auth_header = match &provider.config.auth_type {
        CustomAuthType::Bearer => "authorization",
        CustomAuthType::ApiKey => provider
            .config
            .auth_header
            .as_deref()
            .unwrap_or("x-api-key"),
        CustomAuthType::None => "",
    };
    let credential = provider
        .config
        .auth_value
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty() && !auth_header.is_empty())
        .ok_or_else(|| {
            LLMError::AuthError("Open WebUI Native requires a personal Open WebUI API key.".into())
        })?;
    let key = SessionKey {
        meeting: meeting_id.into(),
        server: api.clone(),
        model: model.into(),
        credential: Sha256::new()
            .chain_update(auth_header)
            .chain_update([0])
            .chain_update(credential)
            .finalize()
            .into(),
    };
    let handle = SESSIONS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .entry(key)
        .or_default()
        .clone();
    let mut session = cancellable(params, handle.lock()).await?;
    let connection = Connection {
        provider,
        client: crate::net::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(90))
            .build()?,
        api,
        params,
    };
    let user = messages
        .pop()
        .filter(|message| message["role"] == "user")
        .and_then(|message| message["content"].as_str().map(str::to_owned))
        .ok_or_else(|| {
            LLMError::InvalidResponse("Open WebUI Native needs a user message.".into())
        })?;
    let user_id = Uuid::new_v4();
    let assistant_id = Uuid::new_v4();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let user_message = json!({
        "id": user_id.to_string(), "role": "user", "content": user,
        "parentId": session.last_assistant.map(|id| id.to_string()),
        "childrenIds": [assistant_id.to_string()], "models": [model], "timestamp": timestamp,
    });
    let assistant_message = json!({
        "id": assistant_id.to_string(), "role": "assistant", "content": "",
        "parentId": user_id.to_string(), "childrenIds": [], "model": model,
        "modelName": model, "modelIdx": 0, "done": false, "timestamp": timestamp,
    });
    let history = json!({
        "currentId": assistant_id.to_string(),
        "messages": { (user_id.to_string()): user_message, (assistant_id.to_string()): assistant_message },
    });
    let chat_id = if let Some(id) = session.chat_id {
        connection
            .request(
                Method::POST,
                &format!("v1/chats/{id}"),
                Some(&json!({"chat": {"history": history}})),
            )
            .await?;
        id
    } else {
        let created = connection
            .request(
                Method::POST,
                "v1/chats/new",
                Some(&json!({
                    "chat": {"title": "NexQ meeting", "models": [model], "history": history},
                })),
            )
            .await?;
        let id = created["id"]
            .as_str()
            .and_then(|id| Uuid::parse_str(id).ok())
            .ok_or_else(|| {
                LLMError::InvalidResponse("Open WebUI did not return a chat ID.".into())
            })?;
        session.chat_id = Some(id);
        id
    };

    for (prior_user, prior_assistant) in &session.turns {
        messages.push(json!({"role": "user", "content": prior_user}));
        messages.push(json!({"role": "assistant", "content": prior_assistant}));
    }
    messages.push(json!({"role": "user", "content": user}));
    let mut body = json!({
        "model": model, "messages": messages, "stream": true,
        "chat_id": chat_id.to_string(), "id": assistant_id.to_string(),
        "user_message": user_message, "params": {"function_calling": "native"},
        "background_tasks": {"title_generation": false, "tags_generation": false, "follow_up_generation": false},
    });
    if let Some(temperature) = params.temperature {
        body["temperature"] = json!(temperature);
    }
    if let Some(max_tokens) = params.max_tokens {
        body["max_tokens"] = json!(max_tokens);
    }
    if let Some(tool_ids) = tool_ids {
        body["tool_ids"] = tool_ids.clone();
    }
    // Without session_id the workspace tool loop blocks and persists the answer.
    // No browser socket or client-side tool declarations are needed.
    let completion = connection
        .request(Method::POST, "chat/completions", Some(&body))
        .await?;
    if completion
        .get("error")
        .is_some_and(|error| !error.is_null())
    {
        return Err(LLMError::ProviderError(
            "Open WebUI could not complete its Native tool run.".into(),
        ));
    }
    let chat = connection
        .request(Method::GET, &format!("v1/chats/{chat_id}"), None)
        .await?;
    let message = &chat["chat"]["history"]["messages"][assistant_id.to_string()];
    let answer = final_text(message)?;
    session.last_assistant = Some(assistant_id);
    session.remember(user, answer.clone());
    Ok(answer)
}

fn final_text(message: &Value) -> Result<String, LLMError> {
    let output = message["output"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default();
    let final_message = output.iter().rev().find(|item| {
        matches!(
            item["type"].as_str(),
            Some("message" | "function_call_output")
        )
    });
    let structured = final_message
        .filter(|item| item["type"] == "message")
        .and_then(|item| item["content"].as_array())
        .map(|parts| {
            parts
                .iter()
                .filter(|part| part["type"] == "output_text")
                .filter_map(|part| part["text"].as_str())
                .collect::<Vec<_>>()
                .join("\n")
        });
    let content = structured
        .as_deref()
        .or_else(|| {
            if final_message.is_none() {
                message["content"].as_str()
            } else {
                None
            }
        })
        .unwrap_or_default()
        .trim();
    if message["done"].as_bool() != Some(true)
        || !message["error"].is_null()
        || message["usage"]["incomplete"].as_bool() == Some(true)
        || content.is_empty()
        || content.contains("<function=")
        || content.contains("<function_calls>")
        || content.contains("<invoke name=")
    {
        return Err(LLMError::InvalidResponse("Open WebUI Native did not save a finished answer. Check the model's native tool calling and the user's tool access.".into()));
    }
    let mut ids = HashSet::new();
    let mut sources = Vec::new();
    for item in output
        .iter()
        .filter(|item| item["type"] == "function_call_output" && item["status"] == "completed")
    {
        for part in item["output"].as_array().into_iter().flatten() {
            let Some(result) = part["text"]
                .as_str()
                .and_then(|text| serde_json::from_str::<Value>(text).ok())
            else {
                continue;
            };
            let documents = result["results"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(std::slice::from_ref(&result));
            for document in documents {
                let Some(id) = document["document_id"].as_str().filter(|id| {
                    !id.is_empty()
                        && id.len() <= 120
                        && id
                            .bytes()
                            .all(|b| b.is_ascii_alphanumeric() || b":_-.".contains(&b))
                }) else {
                    continue;
                };
                if !content.contains(id) && ids.insert(id.to_owned()) {
                    sources.push(format!("`{id}`"));
                }
            }
        }
    }
    if sources.is_empty() {
        Ok(content.to_owned())
    } else {
        Ok(format!("{content}\n\nSources: {}", sources.join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::custom::CustomConfig;
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[test]
    fn native_settings_never_go_to_generic_endpoints() {
        let extra = json!({(NATIVE_OPTION): false, (TOOL_IDS_OPTION): ["server:knowledge-api"], "top_p": 0.9});
        assert_eq!(
            generic_options(extra.as_object().cloned()),
            json!({"top_p": 0.9}).as_object().cloned()
        );
        assert_eq!(
            api_base("https://example.com/prefix/api/v1/")
                .unwrap()
                .as_str(),
            "https://example.com/prefix/api/"
        );
        assert!(api_base("https://example.com/v1").is_err());
        assert!(
            final_text(&json!({"done": true, "content": "<function=search_knowledge>"})).is_err()
        );
    }

    #[test]
    fn renders_final_assistant_text_and_verified_document_ids() {
        let message = json!({"done": true, "content": "serialized tool trace", "output": [
            {"type": "function_call_output", "status": "completed", "output": [
                {"type": "input_text", "text": r#"{"results":[{"document_id":"v8std:std689"}]}"#}
            ]},
            {"type": "message", "content": [{"type": "output_text", "text": "The answer."}]}
        ]});
        assert_eq!(
            final_text(&message).unwrap(),
            "The answer.\n\nSources: `v8std:std689`"
        );
    }

    #[tokio::test]
    async fn uses_one_chat_per_meeting_and_replays_completed_turns() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/api/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let mut calls = Vec::new();
            let mut chat_count = 0;
            let mut message_id = String::new();
            for _ in 0..9 {
                let (socket, _) = listener.accept().await.unwrap();
                let mut stream = BufReader::new(socket);
                let mut line = String::new();
                stream.read_line(&mut line).await.unwrap();
                let path = line.split_ascii_whitespace().nth(1).unwrap().to_owned();
                let mut len = 0;
                loop {
                    line.clear();
                    stream.read_line(&mut line).await.unwrap();
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = value.trim().parse().unwrap();
                    }
                }
                let mut bytes = vec![0; len];
                stream.read_exact(&mut bytes).await.unwrap();
                let request: Value = if len == 0 {
                    Value::Null
                } else {
                    serde_json::from_slice(&bytes).unwrap()
                };
                let reply = match path.as_str() {
                    "/api/v1/chats/new" => {
                        chat_count += 1;
                        json!({"id": Uuid::from_u128(chat_count).to_string()})
                    }
                    "/api/chat/completions" => {
                        message_id = request["id"].as_str().unwrap().to_owned();
                        calls.push(request);
                        Value::Null
                    }
                    _ if len == 0 => json!({"chat": {"history": {"messages": {
                        (message_id.clone()): {"done": true, "content": "saved answer"},
                    }}}}),
                    _ => Value::Null,
                }
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            }
            (chat_count, calls)
        });
        let provider = CustomClient::new(CustomConfig {
            base_url: base,
            auth_type: CustomAuthType::Bearer,
            auth_value: Some("test-key".into()),
            auth_header: None,
        });
        let first = Uuid::new_v4().to_string();
        let second = Uuid::new_v4().to_string();
        for (meeting, question) in [
            (&first, "first question"),
            (&first, "follow-up"),
            (&second, "another meeting"),
        ] {
            let messages = vec![json!({"role": "user", "content": question})];
            let extra = json!({(TOOL_IDS_OPTION): ["server:knowledge-api"]})
                .as_object()
                .cloned();
            assert_eq!(
                complete(
                    &provider,
                    meeting,
                    "m",
                    messages,
                    &GenerationParams::default(),
                    extra
                )
                .await
                .unwrap(),
                "saved answer"
            );
        }
        let (chat_count, calls) = server.await.unwrap();
        assert_eq!(chat_count, 2);
        assert_eq!(calls[0]["chat_id"], calls[1]["chat_id"]);
        assert_ne!(calls[0]["chat_id"], calls[2]["chat_id"]);
        assert_eq!(calls[1]["user_message"]["parentId"], calls[0]["id"]);
        assert_eq!(calls[1]["messages"][0]["content"], "first question");
        assert_eq!(calls[1]["messages"][1]["content"], "saved answer");
        assert_eq!(calls[2]["messages"].as_array().unwrap().len(), 1);
        assert_eq!(calls[0]["tool_ids"], json!(["server:knowledge-api"]));
        assert!(calls[0].get("tools").is_none());
        close_native_meeting(&first);
        close_native_meeting(&second);
    }
}
