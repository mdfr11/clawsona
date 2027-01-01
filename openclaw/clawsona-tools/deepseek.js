// OpenClaw's thinkingDefault controls its own reasoning level. The DeepSeek
// API needs a separate field on each request, including tool continuations.
const webRequest = /интернет|в\s+сети|онлайн|(?:через|в|по)\s+поиск|поищ|найди|поискать|сайт|\b(?:search|browse|online)\b/iu;
const currentInfo = /погод[аыуеой]|новост|актуальн|прогноз|(?:какой|какая|сколько|что)\s+сейчас|на\s+сегодня|\b(?:weather|news|latest|current)\b/iu;

function messageText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.filter(part => part.type === "text").map(part => part.text).join(" ");
}

function voiceRequest(body, voicePrompt) {
  if (body?.model !== "deepseek-flash" || !Array.isArray(body.messages) || body.thinking) {
    return;
  }
  const messages = body.messages;
  const system = messages.find(m => m.role === "system" &&
    typeof m.content === "string" && m.content.includes(voicePrompt));
  const user = messages.findLastIndex(m => m.role === "user");
  if (!system || user < 0) return;

  // The system prompt lists tools, even when the user just wants to talk.
  // Only the context supplied after the voice instructions can indicate a
  // pending search, e.g. a short confirmation of an earlier offer.
  const context = system.content.split(voicePrompt)[1].split("\n# Project Context")[0];
  const previous = messages.slice(0, user).findLast(m => m.role === "assistant");
  const toolTurn = messages.slice(user + 1).some(m => m.role === "tool" || m.tool_calls?.length);
  const previousText = messageText(previous?.content);
  const offer = previousText.includes("?") ? previousText : "";
  const thinking = toolTurn || [context, offer, messageText(messages[user].content)]
    .some(text => webRequest.test(text) || currentInfo.test(text));
  body.thinking = {type: thinking ? "enabled" : "disabled"};

  if (thinking) {
    // DeepSeek requires this field on tool calls even if a previous turn
    // produced the call with thinking disabled.
    for (const message of messages) {
      if (message.role === "assistant" && message.tool_calls?.length) {
        message.reasoning_content ??= "";
      }
    }
  }
  return body;
}

const installed = Symbol.for("clawsona.deepseek.voice");

export function installDeepSeekVoiceMode(voicePrompt) {
  if (!voicePrompt || globalThis.fetch[installed]) return;
  const fetch = globalThis.fetch;
  globalThis.fetch = function (input, init) {
    const url = typeof input === "string" ? input : input?.url ?? input?.href;
    if (init?.method === "POST" && typeof init.body === "string" &&
        (url === "https://api.deepseek.com/chat/completions" ||
         url === "https://api.deepseek.com/v1/chat/completions")) {
      let payload;
      try {
        payload = JSON.parse(init.body);
      } catch {
        return fetch.call(this, input, init);
      }
      const body = voiceRequest(payload, voicePrompt);
      if (body) init = {...init, body: JSON.stringify(body)};
    }
    return fetch.call(this, input, init);
  };
  globalThis.fetch[installed] = true;
}
