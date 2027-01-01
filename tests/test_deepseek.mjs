import assert from "node:assert/strict";
import test from "node:test";
import {installDeepSeekVoiceMode} from "../openclaw/clawsona-tools/deepseek.js";
import register from "../openclaw/clawsona-tools/index.js";

const endpoint = "https://api.deepseek.com/chat/completions";
const voice = "Этот разговор идёт голосом.";
const system = {
  role: "system",
  content: "Для поиска используй clawsona_search.\n" + voice +
    "\n# Project Context\nАктуальные сведения проверяй в интернете.",
};
const user = content => ({role: "user", content});
const send = (messages, options = {}, url = endpoint) => {
  const body = JSON.stringify({model: "deepseek-flash", messages, ...options});
  return fetch(url, {method: "POST", body});
};

globalThis.fetch = (_, init) => JSON.parse(init.body);
test("the gateway can leave provider defaults in place", () => {
  installDeepSeekVoiceMode("");
  assert.equal(send([system, user("Привет")]).thinking, undefined);
});

test("only voice completions for DeepSeek Flash opt in", () => {
  installDeepSeekVoiceMode(voice);
  const messages = [system, user("Расскажи сказку")];
  assert.equal(send(messages).thinking.type, "disabled");
  assert.equal(send([user("Привет")]).thinking, undefined);
  assert.equal(send(messages, {model: "other"}).thinking, undefined);
  assert.equal(send(messages, {}, "https://api.deepseek.com/v1/chat/completions").thinking.type, "disabled");
  assert.equal(send(messages, {}, "https://api.deepseek.com/v1/tools/search").thinking, undefined);
  assert.equal(send(messages, {thinking: {type: "enabled"}}).thinking.type, "enabled");
});

test("a request or an offer to search keeps thinking on", () => {
  installDeepSeekVoiceMode(voice);
  const offer = "Проверить в интернете расписание?";
  const context = {role: "system", content: voice + "\n" + offer};
  assert.equal(send([system, user("Какая погода в Москве?")]).thinking.type, "enabled");
  assert.equal(send([system, user("Найди расписание поездов")]).thinking.type, "enabled");
  const blocks = user([{type: "text", text: "Найди в интернете адрес музея"}]);
  assert.equal(send([system, blocks]).thinking.type, "enabled");
  assert.equal(send([context, user("Да")]).thinking.type, "enabled");
  assert.equal(send([system, user("Когда поезд?"), {role: "assistant", content: offer}, user("Да")]).thinking.type, "enabled");
});

test("tool continuations preserve reasoning and do not pin the next turn", () => {
  installDeepSeekVoiceMode(voice);
  const call = {role: "assistant", tool_calls: [{id: "1"}]};
  const result = {role: "tool", tool_call_id: "1", content: "Результат"};
  const history = [system, user("Расскажи про город"), call, result];
  const continuation = send(history);
  assert.equal(continuation.thinking.type, "enabled");
  assert.equal(continuation.messages[2].reasoning_content, "");
  const withReasoning = send([system, history[1], {...call, reasoning_content: "plan"}, result]);
  assert.equal(withReasoning.messages[2].reasoning_content, "plan");
  const answer = {role: "assistant", content: "Вот прогноз погоды."};
  assert.equal(send([...history, answer, user("Спасибо")]).thinking.type, "disabled");
});

test("fast chat can hide only session_status on ordinary voice turns", t => {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  globalThis.fetch = (_, init) => JSON.parse(init.body);
  const status = {type: "function", function: {name: "session_status"}};
  const search = {type: "function", function: {name: "clawsona_search"}};
  const tools = [status, search];
  const instructions = {
    role: "system",
    content: "- session_status: show usage/time/model state\n" +
      "If you need the current date, time, or day of week, run session_status (📊 session_status).\n" +
      system.content,
  };
  const normal = [instructions, user("Покажи пример")];
  assert.deepEqual(send(normal, {tools}).tools, tools);
  installDeepSeekVoiceMode(voice, undefined, true);
  const filtered = send(normal, {tools});
  assert.deepEqual(filtered.tools, [search]);
  assert.equal(filtered.messages[0].content, system.content);
  assert.equal(filtered.thinking.type, "disabled");
  const onlyStatus = send(normal, {tools: [status], tool_choice: "auto"});
  assert.equal(onlyStatus.tools, undefined);
  assert.equal(onlyStatus.tool_choice, undefined);
  for (const messages of [
    [user("Привет")],
    [system, user("Сколько токенов осталось?")],
    [system, user("Покажи статус")],
    [system, user("What time is it?")],
    [system, {role: "assistant", content: "Проверить лимит сессии?"}, user("Да")],
    [system, user("Поищи в интернете")],
    [system, user("Да"), {role: "tool", content: "Результат"}],
  ]) {
    assert.deepEqual(send(messages, {tools}).tools, tools);
  }
  assert.deepEqual(send(normal, {tools, tool_choice: "required"}).tools, tools);
});

test("the gateway blocks a stray status call only for the corresponding voice run", t => {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  globalThis.fetch = (_, init) => JSON.parse(init.body);
  const env = process.env;
  t.after(() => { process.env = env; });
  process.env = {...env, CLAWSONA_VOICE_PROMPT: voice, CLAWSONA_CHAT_SESSION_STATUS: "0"};
  const hooks = {};
  register({
    pluginConfig: {baseUrl: "http://127.0.0.1:1234/", token: "test"},
    on(name, callback) { hooks[name] = callback; },
    registerTool() {},
  });
  const input = {model: "deepseek-flash", systemPrompt: system.content, historyMessages: []};
  const status = runId => hooks.before_tool_call({runId, toolName: "session_status"});
  hooks.llm_input({...input, runId: "chat", prompt: "Покажи пример"});
  hooks.llm_input({...input, runId: "status", prompt: "Сколько токенов осталось?"});
  hooks.llm_input({...input, runId: "search", prompt: "Поищи в интернете"});
  assert.equal(status("chat").block, true);
  assert.equal(status("status"), undefined);
  assert.equal(status("search"), undefined);
  assert.equal(status("other"), undefined);
  hooks.before_tool_call({runId: "chat", toolName: "clawsona_search"});
  assert.equal(status("chat"), undefined);
});

test("resumed speech aborts the provider request and keeps retries cancelled", async t => {
  const previous = globalThis.fetch;
  t.after(() => { globalThis.fetch = previous; });
  const draft = "clawsona-draft:" + "a".repeat(32);
  const server = {origin: new URL("http://127.0.0.1:1234/"), token: "test"};
  const gates = [];
  globalThis.fetch = (url, init) => {
    if (url === endpoint) return {body: JSON.parse(init.body), signal: init.signal};
    gates.push({url: url.href, headers: init.headers});
    return Promise.resolve({ok: false});
  };
  installDeepSeekVoiceMode(voice, server);
  const messages = [
    {role: "system", content: system.content + "\n<!--" + draft + "-->"},
    user("Покажи пример"),
  ];
  const request = send(messages);
  assert.equal(request.signal.aborted, false);
  assert.equal(request.body.messages[0].content.trim(), system.content);
  await new Promise(setImmediate);
  assert.equal(request.signal.aborted, true);
  assert.equal(send(messages).signal.aborted, true);
  assert.deepEqual(gates, [{
    url: "http://127.0.0.1:1234/draft",
    headers: {Authorization: "Bearer test", "X-ClawSona-Draft": draft},
  }]);
  assert.equal(send([system, user("Привет")]).signal, undefined);
});
