"use strict";

const translations = {
  ru: {
    skip: "К содержимому",
    nav_demo: "Разговор",
    nav_display: "Экран",
    nav_how: "Как устроено",
    get_started: "Начать",
    eyebrow: "ОТКРЫТЫЙ КОД · НА ОСНОВЕ OPENCLAW",
    hero_title: "Дай своему<br>OpenClaw<br><em>голос.</em>",
    hero_description:
      "Говори с OpenClaw по-русски или по-английски. В голосовом режиме ClawSona может начать озвучку, пока OpenClaw ещё пишет ответ.",
    hear_it: "Послушать голос",
    hero_note: "Локальное распознавание речи · Имя и голос на выбор",
    visual_label: "Голос с небольшим характером.",
    you: "ТЫ",
    hero_user: "«Мира, давай поговорим».",
    hero_reply: "«Конечно. О чём думаешь?»",
    visual_caption: "Пример диалога. Имя выбираешь ты.",
    principle_1: "TinyASR слушает, пока ты говоришь",
    principle_1_text:
      "TinyASR распознаёт русскую или английскую речь на твоём устройстве уже во время записи.",
    principle_2: "Слушай ответ по частям",
    principle_2_text:
      "ClawSona может озвучивать предложения по мере поступления от OpenClaw, даже когда включён поиск.",
    principle_3: "Прерви ответ словом «Стоп»",
    principle_3_text:
      "Имя повторять не нужно. ClawSona остановит озвучку и будет ждать следующий вопрос.",
    conversation_kicker: "МЕНЬШЕ ПЕЧАТАТЬ. БОЛЬШЕ ГОВОРИТЬ.",
    conversation_title: "Позови по имени.<br>Продолжай разговор.",
    conversation_description:
      "Не нужно обращаться по имени перед каждой мыслью. Позови один раз, обсуди идею, научись новому или попроси воспользоваться подключённым инструментом.",
    tab_talk: "Поговорить",
    tab_learn: "Английский",
    tab_search: "Узнать о мире",
    tab_music: "Музыка",
    tab_files: "Конспект",
    illustration_note: "Иллюстрация диалога, без подключения к модели.",
    listen_title: "А вот голос настоящий. Послушай.",
    sample_note:
      "Примеры озвучены в ElevenLabs. По умолчанию ClawSona использует локальный Piper. Для английского можно попробовать LoudKit. Эта страница не запрашивает доступ к микрофону.",
    display_title: "Экран для мини‑ПК.",
    display_description:
      "На экране видно, когда ClawSona слушает, готовит ответ или говорит. Здесь можно перебить ответ, управлять музыкой и открыть сохранённый конспект.",
    display_start:
      "Запусти <code>uv run clawsona --display</code> и открой адрес из терминала.",
    display_caption:
      "Экран ClawSona на английском с примером конспекта и кнопкой Interrupt («Перебить»).",
    how_kicker: "МАЛЕНЬКИЙ КОМПЬЮТЕР. ПОНЯТНАЯ АРХИТЕКТУРА.",
    how_title: "Голос — ClawSona.<br>За диалогом — OpenClaw.",
    how_description:
      "ClawSona слушает и говорит. OpenClaw ведёт диалог, ищет в интернете и использует подключённые инструменты.",
    pipeline_local: "НА ТВОЁМ УСТРОЙСТВЕ",
    pipeline_1: "Твой голос",
    pipeline_1_text:
      "Silero обнаруживает речь. По умолчанию её распознаёт Whisper. TinyASR обрабатывает речь во время записи.",
    pipeline_agent: "АГЕНТ",
    pipeline_2_text:
      "В обычном диалоге DeepSeek Flash отвечает без рассуждения. Для поиска модель включает рассуждение. В обоих случаях OpenClaw может передавать ответ по частям через SSE.",
    pipeline_model: "DeepSeek Flash · SSE",
    pipeline_reply: "СНОВА В ДИНАМИКАХ",
    pipeline_3: "Ответ вслух",
    pipeline_3_text:
      "ClawSona озвучивает каждое готовое предложение выбранным голосом. Piper говорит по-русски и по-английски. Английские фразы может озвучить локальный LoudKit.",
    pause_title: "Пауза после короткой реплики",
    pause_intro:
      "В активном диалоге с TinyASR можно включить ранний ответ. Пример для фразы короче двух секунд при стандартной паузе.",
    pause_prepare: "1,2 с тишины",
    pause_prepare_text:
      "ClawSona начинает готовить ответ. Микрофон остаётся включённым.",
    pause_confirm: "1,8 с тишины",
    pause_confirm_text:
      "ClawSona подтверждает конец реплики. Теперь она может говорить и вызывать инструменты.",
    pause_resume:
      "Если ты продолжишь говорить, ClawSona отменит предварительный запрос и распознает реплику целиком.",
    data_note:
      "ClawSona распознаёт речь на твоём устройстве и отправляет текст выбранной модели. OpenClaw хранит историю сессий. При озвучке через ElevenLabs сервис получает текст ответа.",
    start_kicker: "СЛЕДУЮЩИЙ РАЗГОВОР НАЧИНАЕТСЯ ЗДЕСЬ.",
    start_title: "Возьми мини-ПК.<br>Придумай ему имя.",
    start_description:
      "Начни с локальной речи и официального API DeepSeek через OpenClaw. Дополнительная подписка на голос не нужна.",
    requirements_title: "Что понадобится",
    requirements:
      "Python 3.11–3.13, uv, OpenClaw, микрофон и динамики. Целевые платформы — Linux и macOS.",
    provider_note:
      "Код бесплатный. Облачная модель и необязательные голосовые API оплачиваются отдельно.",
    download_source: "Скачать исходники · v0.3.0",
    view_github: "Открыть GitHub",
    setup_1: "Подготовь проект",
    setup_once: "ОДИН РАЗ",
    setup_1_note:
      "Распакуй исходники и открой терминал в этой папке. Установи PortAudio: libportaudio2 на Debian/Ubuntu или brew install portaudio на macOS.",
    setup_2: "Выбери имя",
    setup_2_note:
      "Добавь свой ключ DeepSeek API в .env. Затем укажи имя и варианты написания по желанию.",
    setup_voice: "Включи TinyASR и потоковую озвучку",
    setup_voice_note:
      "Для TinyASR нужен Python 3.12 или 3.13. Подойдёт Mac с Apple Silicon и macOS 14 или новее либо компьютер с Linux и процессором x86-64.",
    setup_voice_mode:
      "Перед запуском установи эти значения в .env. В этом примере ClawSona распознаёт русскую речь. Поиск и локальный экран включены.",
    voice_settings:
      "STT_PROVIDER=tinyasr\nSTT_LANGUAGE=ru\nCLAWSONA_MODULES=search,display\nOPENCLAW_STREAMING=true",
    setup_3: "Подготовь модели. Начинай говорить.",
    setup_run: "ЗАПУСК",
    setup_3_note:
      "Установи OpenClaw по официальной инструкции. Подготовка создаст отдельный профиль и один раз скачает речевые модели.",
    setup_pause: "Попробуй ранний ответ с TinyASR",
    setup_pause_note:
      "Включи TinyASR и потоковую озвучку по инструкции выше. Добавь эти настройки в .env. Перезапусти ClawSona и её шлюз OpenClaw.",
    setup_pause_cost:
      "Даже при отмене запроса модель может успеть израсходовать токены.",
    setup_pause_cutoff:
      "Если адаптивная пауза включена, а ранний ответ выключен, <code>VAD_SHORT_SILENCE_MS=1200</code> завершает короткую реплику после 1,2 с тишины. Длинная фраза может оборваться, если ты сделаешь паузу после первых слов.",
    openclaw_install: "Инструкция по установке OpenClaw",
    copy: "Копировать",
    faq_kicker: "ПОЛЕЗНО ЗНАТЬ",
    faq_title: "Несколько честных ответов.",
    faq_1_q: "Всё работает без интернета?",
    faq_1_a:
      "Whisper, TinyASR, Piper и LoudKit работают локально после загрузки моделей. Интернет нужен для DeepSeek и веб-поиска.",
    faq_2_q: "Можно перебить ответ?",
    faq_2_a:
      "Скажи «Стоп» без имени. ClawSona фильтрует звук из динамиков и сверяет команду с текстом своей озвучки. Если она сама произносит «стоп», скажи «Подожди» или нажми «Перебить» на локальном экране. Шум может помешать распознать команду.",
    faq_stop_ru:
      "При распознавании русской речи через TinyASR отдельный детектор проверяет команду «Стоп» по звуку. Он может прервать озвучку до того, как будет готов текст.",
    faq_stream_q: "Почему иногда приходится ждать весь ответ?",
    faq_stream_a:
      "OpenClaw может выполнить поиск перед тем, как передать первое предложение. Поиск включён по умолчанию. Если отключить поиск и оставить файлы, музыку или Gmail, ClawSona будет ждать полный ответ OpenClaw. Чтобы всегда ждать полный ответ, укажи <code>OPENCLAW_STREAMING=false</code> и перезапусти ClawSona.",
    faq_direct_q: "Можно ли говорить с DeepSeek напрямую?",
    faq_direct_a:
      "Задай <code>DEEPSEEK_DIRECT_CHAT=true</code> и <code>OPENCLAW_STREAMING=true</code> в .env. Перезапусти ClawSona. В обычном диалоге ClawSona получает ответ напрямую от DeepSeek через SSE. Для поиска и работы с инструментами она обращается к OpenClaw. При выборе маршрута ClawSona учитывает текущую реплику и предыдущий обмен сообщениями.",
    faq_status_a:
      "Для обычного диалога через OpenClaw можно убрать инструмент <code>session_status</code> из запроса. При <code>DEEPSEEK_FAST_CHAT=true</code> задай <code>DEEPSEEK_CHAT_SESSION_STATUS=false</code> и перезапусти шлюз.",
    faq_loudkit_q: "Как попробовать LoudKit для английского?",
    faq_loudkit_a:
      "Задай <code>TTS_PROVIDER=loudkit</code> в .env. LoudKit озвучит английские фразы, а Piper — русские. Для моделей ONNX нужно около 2,5 ГБ на диске. Выполни команды в папке проекта.",
    faq_coreml_a:
      "На Mac с Apple Silicon можно задать <code>LOUDKIT_BACKEND=coreml</code>. При подготовке моделей и запуске используй <code>--extra loudkit-coreml</code>.",
    faq_3_q: "Подойдёт любой мини-ПК?",
    faq_3_a:
      "Важны процессор, расположение микрофона и шум. Стартовая настройка — Whisper small на четырёх потоках CPU. Проверь живой диалог на своём устройстве и подбери модель, голос и длину паузы. Одинаковая задержка на всех устройствах не обещается.",
    faq_4_q: "А музыка и другие действия?",
    faq_4_a:
      "Поиск включён по умолчанию. Добавь <code>files</code> в <code>CLAWSONA_MODULES</code>, чтобы OpenClaw мог читать и создавать локальные файлы и делать конспекты. Экспериментальная Яндекс Музыка подключается отдельно.",
    faq_5_q: "ClawSona бесплатная и открытая?",
    faq_5_a:
      "Код распространяется под GPL-3.0-or-later: его можно бесплатно использовать, изменять и распространять с соблюдением лицензии. У библиотек и голосовых моделей свои условия. Платные API и подписки оплачиваются отдельно.",
    closing: "Немного человечнее.<br>Гораздо ближе тебе.",
    footer_note:
      "Независимый проект на основе OpenClaw. Делимся открыто и продолжаем развивать.",
  },
};
const original = new Map();
document
  .querySelectorAll("[data-i18n], [data-i18n-html]")
  .forEach((el) => original.set(el, el.innerHTML));
let language = "en";
let scenario = "talk";
try {
  if (localStorage.getItem("clawsona-language") === "ru") language = "ru";
} catch {}

const scenes = {
  en: {
    talk: {
      audio: "en",
      note: "Playback stops. You can ask a new question without saying Mira’s name again.",
      messages: [
        ["user", "Mira, why is the sky blue?"],
        ["assistant", "Air scatters blue light more than red light. When sunlight reaches the atmosphere…"],
        ["follow-up", "Stop."],
      ],
    },
    learn: {
      audio: "en",
      messages: [
        ["user", "Mira, teach me a little Spanish."],
        [
          "assistant",
          "Let's start with a greeting: buenos días means good morning.",
        ],
        ["follow-up", "And how do I say thank you?"],
        ["assistant", "Gracias. Would you like to try a short conversation?"],
      ],
    },
    search: {
      audio: "en",
      messages: [
        ["user", "Mira, what's the weather in Paris?"],
        ["tool", "clawsona_search · weather in Paris"],
        ["assistant", "I'll check the current forecast."],
        ["follow-up", "Will I need an umbrella tomorrow?"],
      ],
    },
    music: {
      audio: "en",
      note: "Yandex Music is experimental and requires setup and an account.",
      messages: [
        ["user", "Mira, play some jazz."],
        ["tool", "clawsona_music · playback started"],
        ["assistant", "I've started playing jazz."],
        ["follow-up", "Pause the music."],
        ["assistant", "Paused."],
      ],
    },
    files: {
      audio: "en",
      note: "Enable the files module to give ClawSona access to local files.",
      messages: [
        ["user", "Mira, save a short summary of our conversation on my desktop and open it."],
        ["tool", "clawsona_files · summary saved and opened"],
        ["assistant", "I saved the summary to your desktop and opened it."],
      ],
    },
  },
  ru: {
    talk: {
      audio: "ru",
      note: "Озвучка остановлена. Теперь можно задать новый вопрос без имени.",
      messages: [
        ["user", "Мира, почему небо голубое?"],
        ["assistant", "Воздух рассеивает синий свет сильнее красного. Когда солнечный свет попадает в атмосферу…"],
        ["follow-up", "Стоп."],
      ],
    },
    learn: {
      audio: "en",
      messages: [
        ["user", "Mira, can we practice English?"],
        ["assistant", "Of course. Tell me about your day."],
        ["follow-up", "I went for a walk today."],
        ["assistant", "That sounds nice! Where did you go?"],
      ],
    },
    search: {
      audio: "ru",
      messages: [
        ["user", "Мира, какая погода в Париже?"],
        ["tool", "clawsona_search · погода в Париже"],
        ["assistant", "Я уточню актуальный прогноз."],
        ["follow-up", "А завтра понадобится зонт?"],
      ],
    },
    music: {
      audio: "ru",
      note: "Яндекс Музыка — экспериментальная интеграция. Нужны настройка и аккаунт.",
      messages: [
        ["user", "Мира, включи джаз."],
        ["tool", "clawsona_music · воспроизведение началось"],
        ["assistant", "Включила джаз."],
        ["follow-up", "Поставь музыку на паузу."],
        ["assistant", "Поставила на паузу."],
      ],
    },
    files: {
      audio: "ru",
      note: "Включи модуль files, чтобы дать ClawSona доступ к локальным файлам.",
      messages: [
        ["user", "Мира, сохрани короткий конспект нашего разговора на рабочий стол и открой его."],
        ["tool", "clawsona_files · конспект сохранён и открыт"],
        ["assistant", "Сохранила конспект на рабочем столе и открыла его."],
      ],
    },
  },
};

function renderScene() {
  const data = scenes[language][scenario];
  const messages = document.getElementById("messages");
  messages.replaceChildren();
  for (const [role, text] of data.messages) {
    if (role === "tool") {
      const note = document.createElement("div");
      note.className = "tool-note";
      note.textContent = text;
      messages.append(note);
      continue;
    }
    const row = document.createElement("div");
    row.className = `message ${role === "assistant" ? "assistant" : role}`;
    const avatar = document.createElement("span");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent =
      role === "assistant" ? "C" : language === "ru" ? "Т" : "Y";
    const body = document.createElement("div");
    body.className = "message-body";
    const label = document.createElement("div");
    label.className = "message-label";
    label.textContent =
      role === "assistant" ? "MIRA" : language === "ru" ? "ТЫ" : "YOU";
    if (role === "follow-up")
      label.dataset.note =
        language === "ru" ? "без повторного имени" : "no name needed";
    const content = document.createElement("p");
    content.textContent = text;
    content.lang = data.audio;
    body.append(label, content);
    row.append(avatar, body);
    messages.append(row);
  }
  document.querySelectorAll("[data-scenario]").forEach((tab) => {
    const active = tab.dataset.scenario === scenario;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
    tab.tabIndex = active ? 0 : -1;
  });
  document
    .getElementById("dialogue")
    .setAttribute("aria-labelledby", `tab-${scenario}`);
  document.getElementById("sample-language").textContent =
    data.audio === "ru" ? "РУССКИЙ" : "ENGLISH";
  const note = document.getElementById("scenario-note");
  note.hidden = !data.note;
  note.textContent = data.note ?? "";
  const voice = document.getElementById("voice-sample");
  const path = `media/hello-${data.audio}.mp3`;
  if (voice.getAttribute("src") !== path) {
    voice.pause();
    voice.setAttribute("src", path);
    voice.load();
  }
  document.getElementById("voice-description").textContent =
    language === "ru"
      ? data.audio === "ru"
        ? "ElevenLabs · Roger · русский"
        : "ElevenLabs · Roger · английский"
      : data.audio === "ru"
        ? "ElevenLabs · Roger · Russian"
        : "ElevenLabs · Roger · English";
}

function applyLanguage() {
  document.documentElement.lang = language;
  document.querySelectorAll("[data-i18n], [data-i18n-html]").forEach((el) => {
    const key = el.dataset.i18n || el.dataset.i18nHtml;
    if (language === "en") el.innerHTML = original.get(el);
    else if (translations.ru[key]) {
      if (
        el.hasAttribute("data-i18n-html") ||
        translations.ru[key].includes("<br>")
      )
        el.innerHTML = translations.ru[key];
      else el.textContent = translations.ru[key];
    }
  });
  const toggle = document.getElementById("language");
  toggle.innerHTML =
    language === "ru" ? "RU <span>/ EN</span>" : "EN <span>/ RU</span>";
  toggle.setAttribute(
    "aria-label",
    language === "ru" ? "Switch to English" : "Переключить на русский",
  );
  document.title =
    language === "ru"
      ? "ClawSona — Дай своему OpenClaw голос."
      : "ClawSona — Give your OpenClaw a voice.";
  renderScene();
}

document.getElementById("language").addEventListener("click", () => {
  language = language === "en" ? "ru" : "en";
  try {
    localStorage.setItem("clawsona-language", language);
  } catch {}
  applyLanguage();
});
document.querySelectorAll("[data-scenario]").forEach((tab) => {
  tab.addEventListener("click", () => {
    scenario = tab.dataset.scenario;
    renderScene();
  });
  tab.addEventListener("keydown", (event) => {
    const tabs = [...document.querySelectorAll("[data-scenario]")];
    const index = tabs.indexOf(tab);
    let next;
    if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
    if (event.key === "ArrowLeft")
      next = tabs[(index - 1 + tabs.length) % tabs.length];
    if (event.key === "Home") next = tabs[0];
    if (event.key === "End") next = tabs[tabs.length - 1];
    if (next) {
      event.preventDefault();
      scenario = next.dataset.scenario;
      renderScene();
      next.focus();
    }
  });
});

document.querySelectorAll("[data-copy]").forEach((button) =>
  button.addEventListener("click", async () => {
    const text = document.getElementById(button.dataset.copy).textContent;
    const message = document.getElementById("status");
    try {
      if (!navigator.clipboard) throw new Error("Clipboard unavailable");
      await navigator.clipboard.writeText(text);
      button.textContent = language === "ru" ? "Готово" : "Copied";
      message.textContent =
        language === "ru" ? "Команды скопированы." : "Commands copied.";
      setTimeout(() => {
        button.textContent = language === "ru" ? "Копировать" : "Copy";
      }, 1800);
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(document.getElementById(button.dataset.copy));
      selection.removeAllRanges();
      selection.addRange(range);
      message.textContent =
        language === "ru"
          ? "Текст выделен. Нажмите Ctrl+C или Cmd+C."
          : "Text selected. Press Ctrl+C or Cmd+C.";
    }
  }),
);

fetch("site-config.json")
  .then((response) => {
    if (!response.ok) throw new Error("No site configuration");
    return response.json();
  })
  .then((config) => {
    if (
      config.repository_url &&
      /^https:\/\/github\.com\/[\w.-]+\/[\w.-]+\/?$/.test(config.repository_url)
    ) {
      document.querySelectorAll("[data-repo-url]").forEach((link) => {
        link.href = config.repository_url;
        link.hidden = false;
      });
    }
  })
  .catch(() => {});

applyLanguage();
