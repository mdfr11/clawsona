// OpenClaw's thinkingDefault controls its own reasoning level. The DeepSeek
// API needs a separate field on each request, including tool continuations.
const webRequest = /интернет|в\s+сети|онлайн|(?:через|в|по)\s+поиск|поищ|найди|поискать|сайт|\b(?:search|browse|online)\b/iu;
const currentInfo = /погод[аыуеой]|новост|актуальн|прогноз|(?:какой|какая|сколько|что)\s+сейчас|на\s+сегодня|\b(?:weather|news|latest|current)\b/iu;
const statusRequest = /session_status|статус|сесси|сеанс|токен|контекст|модел[ьи]|лимит|расход|врем[яе]|дат[ауые]|который\s+час|\b(?:session|status|usage|tokens?|model|context|limits?|time|date)\b/iu;

function messageText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content.filter(part => part.type === "text").map(part => part.text).join(" ");
}

function hideSessionStatus(body, system) {
  if (!Array.isArray(body.tools) || (body.tool_choice && body.tool_choice !== "auto")) return;
  const tools = body.tools.filter(tool => tool?.function?.name !== "session_status");
  if (tools.length === body.tools.length) return;
  // OpenClaw advertises the tool separately in its generated system instructions.
  system.content = system.content.replace(
    /^(?:- session_status:|If you need the current date, time, or day of week, run session_status\b).*\n?/gm,
    "",
  );
  if (tools.length) {
    body.tools = tools;
  } else {
    delete body.tools;
    delete body.tool_choice;
  }
}

export function voiceMode(system, history, text, voicePrompt) {
  if (!voicePrompt || !system?.includes(voicePrompt)) return;
  // The system prompt lists tools, even when the user just wants to talk.
  // Only the context supplied after the voice instructions can indicate a
  // pending search, e.g. a short confirmation of an earlier offer.
  const context = system.split(voicePrompt)[1].split("\n# Project Context")[0];
  const previous = history.findLast(m => m.role === "assistant");
  const previousText = messageText(previous?.content);
  const request = [context, previousText.includes("?") ? previousText : "", text];
  if (request.some(value => webRequest.test(value) || currentInfo.test(value))) return "search";
  return request.some(value => statusRequest.test(value)) ? "status" : "chat";
}

function voiceRequest(body, voicePrompt, skipSessionStatus) {
  if (body?.model !== "deepseek-flash" || !Array.isArray(body.messages) || body.thinking) {
    return;
  }
  const messages = body.messages;
  const system = messages.find(m => m.role === "system" &&
    typeof m.content === "string" && m.content.includes(voicePrompt));
  const user = messages.findLastIndex(m => m.role === "user");
  if (!system || user < 0) return;

  const toolTurn = messages.slice(user + 1).some(m => m.role === "tool" || m.tool_calls?.length);
  const mode = voiceMode(
    system.content, messages.slice(0, user), messageText(messages[user].content), voicePrompt,
  );
  const thinking = toolTurn || mode === "search";
  body.thinking = {type: thinking ? "enabled" : "disabled"};

  if (thinking) {
    // DeepSeek requires this field on tool calls even if a previous turn
    // produced the call with thinking disabled.
    for (const message of messages) {
      if (message.role === "assistant" && message.tool_calls?.length) {
        message.reasoning_content ??= "";
      }
    }
  } else if (skipSessionStatus && mode === "chat") {
    hideSessionStatus(body, system);
  }
  return body;
}

const installed = Symbol.for("clawsona.deepseek.voice");
const cancelledDrafts = new Set();

function draftSignal(fetch, body, server, signal) {
  if (!Array.isArray(body?.messages)) return signal;
  const system = body.messages.find(m => m.role === "system");
  if (typeof system?.content !== "string") return signal;
  const marker = system.content.match(/<!--(clawsona-draft:[a-f0-9]{32})-->/);
  if (!marker) return signal;
  system.content = system.content.replace(marker[0], "");
  const draft = marker[1];
  if (cancelledDrafts.has(draft)) return AbortSignal.abort();
  const controller = new AbortController();
  const cancel = () => {
    // The provider SDK can retry a rejected fetch. Keep these retries local.
    cancelledDrafts.add(draft);
    setTimeout(() => cancelledDrafts.delete(draft), 120000).unref();
    controller.abort();
  };
  // The HTTP gateway can continue a run after the voice client disconnects.
  // Abort its upstream request as soon as the microphone detects more speech.
  fetch(new URL("/draft", server.origin), {
    method: "POST",
    headers: {
      Authorization: `Bearer ${server.token}`,
      "X-ClawSona-Draft": draft,
    },
    signal: AbortSignal.timeout(5000),
  }).then(response => {
    if (!response.ok) cancel();
  }).catch(cancel);
  return signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
}

export function installDeepSeekVoiceMode(voicePrompt, server, skipSessionStatus = false) {
  if ((!voicePrompt && !server) || globalThis.fetch[installed]) return;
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
      const signal = server ? draftSignal(fetch, payload, server, init.signal) : init.signal;
      const body = voicePrompt && voiceRequest(payload, voicePrompt, skipSessionStatus);
      if (body || signal !== init.signal) {
        init = {...init, signal, body: JSON.stringify(payload)};
      }
    }
    return fetch.call(this, input, init);
  };
  globalThis.fetch[installed] = true;
}
