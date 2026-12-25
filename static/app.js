(() => {
  "use strict";

  const SESSION_KEY = "sanjeevani_session_id";
  const sessionId = (() => {
    try {
      const existing = localStorage.getItem(SESSION_KEY);
      if (existing) return existing;
      const created = "s_" + Math.random().toString(36).slice(2, 12);
      localStorage.setItem(SESSION_KEY, created);
      return created;
    } catch {
      return "default";
    }
  })();

  const screens = {
    main: document.getElementById("screen-main"),
    chats: document.getElementById("screen-chats"),
    diagnosis: document.getElementById("screen-diagnosis"),
  };

  const chatMessages = document.getElementById("chat-messages");
  const diagMessages = document.getElementById("diag-messages");
  const chatForm = document.getElementById("chat-form");
  const diagForm = document.getElementById("diag-form");
  const chatInput = document.getElementById("chat-input");
  const diagInput = document.getElementById("diag-input");
  const chatSend = document.getElementById("chat-send");
  const diagSend = document.getElementById("diag-send");
  const greetingAudio = document.getElementById("greeting-audio");
  const audioBtnMain = document.getElementById("audio-toggle-main");
  const audioLabelMain = document.getElementById("audio-label-main");
  const statusBadgeMain = document.getElementById("status-badge-main");
  const chatModeLabel = document.getElementById("chat-mode-label");
  const diagSubLabel = document.getElementById("diag-sub-label");

  let audioPlayedOnce = false;

  function showScreen(name) {
    Object.entries(screens).forEach(([key, el]) => {
      const active = key === name;
      el.hidden = !active;
      el.classList.toggle("active", active);
    });
    if (name === "chats") {
      scrollToBottom(chatMessages);
      chatInput.focus();
    } else if (name === "diagnosis") {
      scrollToBottom(diagMessages);
      diagInput.focus();
    }
  }

  function playGreeting(force = false) {
    if (!greetingAudio) return;
    if (!force && audioPlayedOnce) return;
    audioPlayedOnce = true;
    greetingAudio.currentTime = 0;
    greetingAudio.play().then(() => {
      audioLabelMain.textContent = "Playing…";
    }).catch(() => {
      audioLabelMain.textContent = "Greeting";
    });
  }

  greetingAudio.addEventListener("ended", () => {
    audioLabelMain.textContent = "Replay";
  });

  audioBtnMain.addEventListener("click", () => {
    if (!greetingAudio.paused) {
      greetingAudio.pause();
      greetingAudio.currentTime = 0;
      audioLabelMain.textContent = "Greeting";
      return;
    }
    playGreeting(true);
  });

  function scrollToBottom(container) {
    requestAnimationFrame(() => {
      container.scrollTop = container.scrollHeight;
    });
  }

  function appendUserMessage(container, text) {
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    container.appendChild(row);
    scrollToBottom(container);
  }

  function createBotRow(isError = false) {
    const row = document.createElement("div");
    row.className = "msg-row bot";
    const avatar = document.createElement("img");
    avatar.className = "msg-avatar";
    avatar.src = "/assets/logo.webp";
    avatar.alt = "";
    const bubble = document.createElement("div");
    bubble.className = isError ? "bubble error" : "bubble";
    row.appendChild(avatar);
    row.appendChild(bubble);
    return { row, bubble };
  }

  function appendTyping(container) {
    const { row, bubble } = createBotRow();
    const dots = document.createElement("div");
    dots.className = "typing-dots";
    dots.setAttribute("aria-label", "Thinking");
    for (let i = 0; i < 3; i++) {
      dots.appendChild(document.createElement("span"));
    }
    bubble.appendChild(dots);
    container.appendChild(row);
    scrollToBottom(container);
    return row;
  }

  function appendRedFlags(bubble, flags) {
    if (!Array.isArray(flags) || flags.length === 0) return;
    const box = document.createElement("div");
    box.className = "alert-box";
    const title = document.createElement("strong");
    title.textContent = "Urgent Warning";
    box.appendChild(title);
    flags.forEach((flag) => {
      const p = document.createElement("div");
      p.textContent = "• " + flag;
      box.appendChild(p);
    });
    bubble.appendChild(box);
  }

  function buildDiagnosisCard(result, showJumpButton = false) {
    const card = document.createElement("div");
    card.className = "diag-card";

    const header = document.createElement("div");
    header.className = "diag-header";
    const nameEl = document.createElement("span");
    nameEl.className = result.is_unknown ? "diag-name unknown" : "diag-name";
    nameEl.textContent = result.is_unknown ? "Needs More Detail (Unknown)" : result.disease;
    const confEl = document.createElement("span");
    confEl.className = "diag-conf";
    confEl.textContent = result.is_unknown ? "Low confidence" : `Match score ${result.confidence}`;
    header.appendChild(nameEl);
    header.appendChild(confEl);
    card.appendChild(header);

    const bodyText = result.is_unknown ? result.message : result.overview;
    if (bodyText) {
      const p = document.createElement("p");
      p.className = "diag-overview";
      p.textContent = bodyText;
      card.appendChild(p);
    }

    if (Array.isArray(result.top_predictions) && result.top_predictions.length > 0 && !result.is_unknown) {
      const diffList = document.createElement("div");
      diffList.className = "diff-list";
      result.top_predictions.forEach((pred, idx) => {
        const item = document.createElement("div");
        item.className = "diff-item";
        const meta = document.createElement("div");
        meta.className = "diff-meta";
        const label = document.createElement("span");
        label.textContent = `${idx + 1}. ${pred.disease}`;
        const pct = document.createElement("span");
        pct.textContent = `${pred.probability}`;
        meta.appendChild(label);
        meta.appendChild(pct);

        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className = idx === 0 ? "bar-fill" : "bar-fill secondary";
        fill.style.width = `${Math.max(4, Math.min(100, pred.probability))}%`;
        track.appendChild(fill);

        item.appendChild(meta);
        item.appendChild(track);
        diffList.appendChild(item);
      });
      card.appendChild(diffList);
    }

    if (showJumpButton) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "inline-action";
      btn.textContent = "Open full Diagnosis tab →";
      btn.addEventListener("click", () => showScreen("diagnosis"));
      card.appendChild(btn);
    }

    if (result.disclaimer) {
      const disc = document.createElement("p");
      disc.className = "diag-disclaimer";
      disc.textContent = result.disclaimer;
      card.appendChild(disc);
    }

    return card;
  }

  function renderFormattedText(bubble, text) {
    // Minimal safe bold rendering (**text**) without innerHTML.
    const parts = String(text || "").split(/(\*\*[^*]+\*\*)/g);
    parts.forEach((part) => {
      if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
        const strong = document.createElement("strong");
        strong.textContent = part.slice(2, -2);
        bubble.appendChild(strong);
      } else {
        bubble.appendChild(document.createTextNode(part));
      }
    });
  }

  function appendChatWelcome() {
    chatMessages.innerHTML = "";
    const { row, bubble } = createBotRow();
    bubble.textContent =
      "Hi! I'm Sanjeevani. You can chat with me about health questions, ask about any of the 34 supported conditions, or describe symptoms directly for a quick screening.";
    chatMessages.appendChild(row);
  }

  function appendDiagWelcome() {
    diagMessages.innerHTML = "";
    const { row, bubble } = createBotRow();
    bubble.textContent =
      "Describe your symptoms in plain language (include location, duration, and severity). I'll show the top matching possibilities, match scores (not probabilities), and any urgent red-flag warnings.";
    diagMessages.appendChild(row);
  }

  async function sendChat(text) {
    const clean = text.trim();
    if (!clean) return;
    chatInput.value = "";
    chatSend.disabled = true;
    appendUserMessage(chatMessages, clean);
    const typingRow = appendTyping(chatMessages);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: clean, session_id: sessionId }),
      });
      const data = await res.json();
      typingRow.remove();

      if (!res.ok) {
        const { row, bubble } = createBotRow(true);
        bubble.textContent = data.error || "Sorry, something went wrong.";
        chatMessages.appendChild(row);
      } else {
        const { row, bubble } = createBotRow();
        renderFormattedText(bubble, data.reply);
        appendRedFlags(bubble, data.red_flags);
        if (data.diagnosis && !data.diagnosis.is_unknown) {
          bubble.appendChild(buildDiagnosisCard(data.diagnosis, true));
        }
        if (data.provider) {
          chatModeLabel.textContent =
            data.provider === "offline"
              ? "Offline mode"
              : `${data.provider.toUpperCase()} connected`;
        }
        chatMessages.appendChild(row);
      }
    } catch {
      typingRow.remove();
      const { row, bubble } = createBotRow(true);
      bubble.textContent = "Could not reach the local server. Make sure app.py is running.";
      chatMessages.appendChild(row);
    } finally {
      chatSend.disabled = false;
      scrollToBottom(chatMessages);
      chatInput.focus();
    }
  }

  async function sendDiagnosis(text) {
    const clean = text.trim();
    if (!clean) return;
    diagInput.value = "";
    diagSend.disabled = true;
    appendUserMessage(diagMessages, clean);
    const typingRow = appendTyping(diagMessages);

    try {
      const res = await fetch("/api/diagnose", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ symptoms: clean }),
      });
      const data = await res.json();
      typingRow.remove();

      if (!res.ok) {
        const { row, bubble } = createBotRow(true);
        bubble.textContent = data.error || "Sorry, failed to analyze symptoms.";
        diagMessages.appendChild(row);
      } else {
        const { row, bubble } = createBotRow();
        bubble.textContent = data.is_unknown
          ? "I couldn't make a confident match yet:"
          : "Here is your preliminary symptom screening:";
        appendRedFlags(bubble, data.red_flags);
        bubble.appendChild(buildDiagnosisCard(data, false));
        diagMessages.appendChild(row);
      }
    } catch {
      typingRow.remove();
      const { row, bubble } = createBotRow(true);
      bubble.textContent = "Could not reach the local server. Make sure app.py is running.";
      diagMessages.appendChild(row);
    } finally {
      diagSend.disabled = false;
      scrollToBottom(diagMessages);
      diagInput.focus();
    }
  }

  document.getElementById("btn-start-chat").addEventListener("click", () => {
    playGreeting(false);
    showScreen("chats");
  });

  document.getElementById("btn-start-diagnosis").addEventListener("click", () => {
    playGreeting(false);
    showScreen("diagnosis");
  });

  document.querySelectorAll("[data-nav]").forEach((btn) => {
    btn.addEventListener("click", () => showScreen(btn.dataset.nav));
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const text = chip.dataset.text || "";
      if (chip.dataset.target === "chat") {
        sendChat(text);
      } else {
        sendDiagnosis(text);
      }
    });
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat(chatInput.value);
  });

  diagForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendDiagnosis(diagInput.value);
  });

  document.getElementById("btn-reset-chat").addEventListener("click", async () => {
    try {
      await fetch("/api/reset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId }),
      });
    } catch {
      // Ignore network hiccup during local reset.
    }
    appendChatWelcome();
  });

  document.getElementById("btn-reset-diag").addEventListener("click", () => {
    appendDiagWelcome();
  });

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) return;
      const data = await res.json();
      const count = data.diseases_count || 34;
      const mode =
        data.chat_provider && data.chat_provider !== "offline"
          ? data.chat_provider.toUpperCase()
          : "Offline";
      statusBadgeMain.textContent = `${mode} · ${count} conditions`;
      chatModeLabel.textContent = `${mode} mode`;
      if (data.metrics && typeof data.metrics.ensemble_top1 === "number") {
        diagSubLabel.textContent = `${count} conditions · ${(data.metrics.ensemble_top1 * 100).toFixed(1)}% CV top-1`;
      } else {
        diagSubLabel.textContent = `${count} supported conditions`;
      }
    } catch {
      // Keep default labels if offline check fails.
    }
  }

  appendChatWelcome();
  appendDiagWelcome();
  loadHealth();
})();
