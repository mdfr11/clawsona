import assert from "node:assert/strict";
import test from "node:test";
import {installDeepSeekVoiceMode} from "../openclaw/clawsona-tools/deepseek.js";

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
