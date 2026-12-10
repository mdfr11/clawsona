"use strict";

const words = {
  ru: {
    locale: "ru-RU",
    language: "Язык интерфейса", player: "Плеер", voice: "Состояние разговора",
    connecting: "Подключаюсь", offline: "Нет связи с ClawSona",
    idle: "Жду обращения", ready: "Можно продолжить", continuous: "Готов слушать",
    listening: "Слушаю", transcribing: "Распознаю речь", thinking: "Готовлю ответ",
    speaking: "Отвечаю", stopping: "Останавливаю ответ", interrupt: "Перебить",
    muted: "Микрофон выключен", error: "Не получилось ответить",
    mute: "Выключить микрофон", unmute: "Включить микрофон",
    fullscreen: "На весь экран", exitFullscreen: "Выйти из полноэкранного режима",
    playing: "Сейчас играет", paused: "На паузе", speechPause: "Пауза на время ответа",
    pause: "Поставить на паузу", resume: "Продолжить", next: "Следующий трек",
    call: (name) => "Скажи «" + name + "»", musicHint: "Скажи «Следующий трек»",
    followHint: "Имя повторять не нужно",
    actionError: "Не удалось выполнить команду.",
    fileOpen: "Открыть", fileClose: "Скрыть"
  },
  en: {
    locale: "en-GB",
    language: "Interface language", player: "Music player", voice: "Voice status",
    connecting: "Connecting", offline: "ClawSona is offline",
    idle: "Standby", ready: "Ready for your next question", continuous: "Ready to listen",
    listening: "Listening", transcribing: "Transcribing speech", thinking: "Preparing a reply",
    speaking: "Speaking", stopping: "Stopping reply", interrupt: "Interrupt",
    muted: "Microphone off", error: "Could not reply",
    mute: "Mute microphone", unmute: "Enable microphone",
    fullscreen: "Enter fullscreen", exitFullscreen: "Exit fullscreen",
    playing: "Now playing", paused: "Paused", speechPause: "Paused during reply",
    pause: "Pause", resume: "Resume", next: "Next track",
    call: (name) => "Say “" + name + "”", musicHint: "Say “Next track”",
    followHint: "Continue without saying my name",
    actionError: "The command failed.",
    fileOpen: "Open", fileClose: "Hide"
  }
};

const find = (selector) => document.querySelector(selector);
const screen = find(".screen");
const clock = find(".clock");
const time = find("[data-time]");
const date = find("[data-date]");
const wave = find(".wave-frame");
const caption = find(".caption");
const voiceCopy = find(".voice-copy");
const label = find("[data-label]");
const detail = find("[data-detail]");
const music = find("[data-music]");
const trackState = find("[data-track-state]");
const trackTitle = find("[data-track]");
const artist = find("[data-artist]");
const cover = find("[data-cover]");
const mic = find("[data-mic]");
const interrupt = find("[data-interrupt]");
const pause = find("[data-pause]");
const next = find("[data-next]");
const fullscreen = find("[data-fullscreen]");
const notice = find("[data-notice]");
const filePanel = find("[data-file-result]");
const fileTitle = find("[data-file-title]");
const fileText = find("[data-file-text]");
const fileOpen = find("[data-file-open]");
const fileClose = find("[data-file-close]");
const languageButtons = document.querySelectorAll("[data-language]");

const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const motion = { duration: 420, easing: "cubic-bezier(.22,.72,.24,1)" };
const placements = new Map();
const busy = new Set();
const preferenceKey = "clawsona-screen-language";
let preferredLanguage;
try { preferredLanguage = localStorage.getItem(preferenceKey); } catch { /* Optional preference. */ }
let language;
let clockFormat;
let calendarFormat;
let connection = "connecting";
let snapshot = null;
let outgoingCopy;
let incomingCopy;
let outgoingMusic;
let incomingMusic;
let coverAddress;
let noticeTimer;
let fileRevision;

function setText(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function setIcon(button, name) {
  button.querySelector("use").setAttribute("href", "/assets/icons.svg#" + name);
}

function tick() {
  const now = new Date();
  const stamp = clockFormat.format(now);
  const day = calendarFormat.format(now);
  setText(time, stamp);
  time.dateTime = stamp;
  setText(date, day.charAt(0).toUpperCase() + day.slice(1));
}

function syncFullscreen() {
  fullscreen.hidden = !document.fullscreenEnabled;
  const active = Boolean(document.fullscreenElement);
  setIcon(fullscreen, active ? "minimize" : "maximize");
  fullscreen.setAttribute("aria-label", words[language][active ? "exitFullscreen" : "fullscreen"]);
}

function localize() {
  const preferred = preferredLanguage || snapshot?.language;
  const chosen = preferred === "en" ? "en" : "ru";
  if (chosen === language) return false;
  language = chosen;
  const strings = words[language];
  document.documentElement.lang = language;
  clockFormat = new Intl.DateTimeFormat(strings.locale, { hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
  calendarFormat = new Intl.DateTimeFormat(strings.locale, { weekday: "long", day: "numeric", month: "long" });
  for (const element of document.querySelectorAll("[data-aria]")) {
    element.setAttribute("aria-label", strings[element.dataset.aria]);
  }
  for (const button of languageButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.language === language));
  }
  if (!notice.hidden) setText(notice, strings.actionError);
  syncFullscreen();
  tick();
  return true;
}

function animateOut(element, to, duration) {
  const box = element.getBoundingClientRect();
  if (!box.width || !box.height) return;
  const parent = screen.getBoundingClientRect();
  const ghost = element.cloneNode(true);
  ghost.classList.add("exit-state");
  ghost.inert = true;
  ghost.setAttribute("aria-hidden", "true");
  ghost.removeAttribute("role");
  Object.assign(ghost.style, {
    left: (box.left - parent.left) + "px",
    top: (box.top - parent.top) + "px",
    width: box.width + "px",
    height: box.height + "px",
    gridArea: "auto",
    textAlign: getComputedStyle(element).textAlign
  });
  screen.append(ghost);
  const exit = ghost.animate([{ opacity: 1, transform: "none" }, to], { ...motion, duration });
  exit.onfinish = () => ghost.remove();
  return ghost;
}

function slideFrom(element, previous) {
  placements.get(element)?.cancel();
  placements.delete(element);
  const current = element.getBoundingClientRect();
  const x = previous.left - current.left;
  const y = previous.top - current.top;
  if (Math.abs(x) < 1 && Math.abs(y) < 1) return;
  const animation = element.animate(
    [{ transform: "translate(" + x + "px, " + y + "px)" }, { transform: "none" }],
    motion
  );
  placements.set(element, animation);
  animation.onfinish = () => placements.delete(element);
}

function render() {
  const languageChanged = localize();
  const strings = words[language];
  const file = snapshot?.file;
  const track = file ? null : snapshot?.music;
  const phase = snapshot?.phase || connection;
  const scene = file ? "files" : track ? "music" : "clock";
  const displayedPhase = phase === "ready" && snapshot?.activation === "continuous" ? "continuous" : phase;
  const phaseLabel = strings[displayedPhase] || strings.idle;
  let hint = snapshot?.caption || "";
  if (phase === "idle") {
    hint = snapshot?.music_shortcuts ? strings.musicHint
      : snapshot?.activation === "name" ? strings.call(snapshot.name) : "";
  } else if (displayedPhase === "ready") {
    hint = strings.followHint;
  }

  const sceneChanged = scene !== screen.dataset.screen;
  const copyChanged = label.textContent !== phaseLabel || detail.textContent !== hint;
  const animate = !languageChanged && !reduced.matches && typeof screen.animate === "function";
  const moving = sceneChanged ? [clock, wave, caption] : [wave, caption];
  const previous = animate && (sceneChanged || copyChanged)
    ? moving.map((element) => [element, element.getBoundingClientRect()]) : [];

  if (sceneChanged) {
    outgoingMusic?.remove();
    if (animate && !track) outgoingMusic = animateOut(music, { opacity: 0, transform: "translateX(14px) scale(.98)" }, 270);
    incomingMusic?.cancel();
  }
  if (copyChanged) {
    outgoingCopy?.remove();
    if (animate) outgoingCopy = animateOut(voiceCopy, { opacity: 0, transform: "translateY(-7px)" }, 160);
    incomingCopy?.cancel();
  }

  screen.dataset.screen = scene;
  screen.dataset.phase = phase;
  music.hidden = !track;
  filePanel.hidden = !file;
  setText(fileTitle, file?.title || "");
  setText(fileText, file?.text || "");
  if (file?.revision !== fileRevision) {
    fileText.scrollTop = 0;
    fileRevision = file?.revision;
  }
  fileOpen.hidden = !file?.can_open;
  fileOpen.disabled = fileClose.disabled = busy.has("file");
  setText(fileOpen, strings.fileOpen);
  setText(fileClose, strings.fileClose);
  mic.disabled = !snapshot || busy.has("mic");
  mic.setAttribute("aria-pressed", String(Boolean(snapshot?.muted)));
  mic.setAttribute("aria-label", strings[snapshot?.muted ? "unmute" : "mute"]);
  setIcon(mic, snapshot?.muted ? "mic-off" : "mic");
  interrupt.hidden = phase !== "speaking";
  interrupt.disabled = busy.has("interrupt");
  setText(interrupt, strings.interrupt);
  pause.disabled = next.disabled = !track || busy.has("music");
  setText(label, phaseLabel);
  setText(detail, hint);
  detail.hidden = !hint;

  if (track) {
    setText(trackTitle, track.title || "");
    setText(artist, track.artist || "");
    setText(trackState, strings[track.paused ? "paused" : track.paused_for_speech ? "speechPause" : "playing"]);
    setIcon(pause, track.paused ? "play" : "pause");
    pause.setAttribute("aria-label", strings[track.paused ? "resume" : "pause"]);
  }
  const address = track?.cover_url || "";
  if (address !== coverAddress) {
    coverAddress = address;
    cover.hidden = true;
    if (address) cover.src = address;
    else cover.removeAttribute("src");
  }

  if (!animate) return;
  for (const [element, box] of previous) slideFrom(element, box);
  if (copyChanged) {
    incomingCopy = voiceCopy.animate(
      [{ opacity: 0, transform: "translateY(7px)" }, { opacity: 1, transform: "none" }],
      { ...motion, duration: 265 }
    );
  }
  if (sceneChanged && track) {
    incomingMusic = music.animate(
      [{ opacity: 0, transform: "translateX(16px) scale(.98)" }, { opacity: 1, transform: "none" }],
      motion
    );
  }
}

function showError() {
  setText(notice, words[language].actionError);
  notice.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { notice.hidden = true; }, 3500);
}

async function command(group, data) {
  if (busy.has(group)) return;
  busy.add(group);
  render();
  try {
    const response = await fetch("/control", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data)
    });
    if (!response.ok) showError();
  } catch {
    showError();
  } finally {
    busy.delete(group);
    render();
  }
}

for (const button of languageButtons) {
  button.addEventListener("click", () => {
    preferredLanguage = button.dataset.language;
    try { localStorage.setItem(preferenceKey, preferredLanguage); } catch { /* Optional preference. */ }
    render();
  });
}

fullscreen.addEventListener("click", async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    showError();
  }
});
document.addEventListener("fullscreenchange", syncFullscreen);
mic.addEventListener("click", () => command("mic", { action: "microphone", muted: !snapshot.muted }));
interrupt.addEventListener("click", () => command("interrupt", { action: "interrupt" }));
pause.addEventListener("click", () => command("music", { action: snapshot.music.paused ? "resume" : "pause" }));
next.addEventListener("click", () => command("music", { action: "next" }));
fileOpen.addEventListener("click", () => command("file", { action: "file_open", revision: snapshot.file.revision }));
fileClose.addEventListener("click", () => command("file", { action: "file_close", revision: snapshot.file.revision }));
cover.addEventListener("load", () => { cover.hidden = !cover.getAttribute("src"); });
cover.addEventListener("error", () => { cover.hidden = true; });

render();
setInterval(tick, 1000);

const events = new EventSource("/events");
events.onmessage = ({ data }) => {
  snapshot = JSON.parse(data);
  render();
};
events.onerror = () => {
  snapshot = null;
  connection = "offline";
  render();
};
