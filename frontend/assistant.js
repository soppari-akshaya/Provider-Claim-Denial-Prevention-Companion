(() => {
  "use strict";

  // ============================================================
  // CLAIMY - CLAIMGUARD AI ASSISTANT
  // Optimized frontend (streaming)
  // ============================================================

  const base = (
    window.CLAIMGUARD_API_BASE || ""
  ).replace(/\/$/, "");

  // ------------------------------------------------------------
  // DOM
  // ------------------------------------------------------------

  const panel = document.getElementById("claimyPanel");
  const fab = document.getElementById("claimyFab");
  const closeButton = document.getElementById("claimyClose");
  const messages = document.getElementById("claimyMessages");
  const form = document.getElementById("claimyForm");
  const input = document.getElementById("claimyInput");
  const bubble = document.getElementById("claimyBubble");
  const robot = document.querySelector(".claimy-robot");

  // If Claimy isn't present on this page, stop safely.
  if (
    !panel ||
    !fab ||
    !form ||
    !messages
  ) {
    return;
  }

  // ============================================================
  // STATE
  // ============================================================

  function getSessionStorageKey() {
    try {
      const u = JSON.parse(localStorage.getItem("claimguard_user") || "null");
      return u && u.id ? `claimy_session_${u.id}` : "claimy_session";
    } catch (_) {
      return "claimy_session";
    }
  }

  let sessionId =
    localStorage.getItem(getSessionStorageKey()) || "";

  let isSending = false;

  let currentController = null;

  let speakingTimer = null;

  let bubbleTimer = null;

  let idleTimer = null;

  // ============================================================
  // CONFIG
  // ============================================================

  const REQUEST_TIMEOUT = 30000;

  const idleLines = [
    "Hi! I'm Claimy 👋",
    "Need help with a claim?",
    "I can spot denial risks 🤖",
    "Ask me about your claim!",
    "I'm watching for risky details 👀"
  ];

  // ============================================================
  // HELPERS
  // ============================================================

  function apiUrl(path) {
    return `${base}${path}`;
  }

  function currentClaim() {
    return window.currentClaim || null;
  }

  function scrollMessages() {
    messages.scrollTop = messages.scrollHeight;
  }

  // ============================================================
  // MESSAGE CREATION
  // ============================================================

  function addMessage(
    text,
    who = "bot",
    extraClass = ""
  ) {
    const message = document.createElement("div");

    message.className =
      `claimy-msg ${who} ${extraClass}`.trim();

    message.textContent = text;

    messages.appendChild(message);

    scrollMessages();

    return message;
  }

  // ============================================================
  // TYPING INDICATOR
  // ============================================================

  function createTypingMessage() {
    const message = document.createElement("div");

    message.className =
      "claimy-msg bot claimy-typing";

    message.innerHTML = `
      <span>Claimy is checking</span>
      <span class="claimy-dots" aria-hidden="true">
        <i></i><i></i><i></i>
      </span>
    `;

    messages.appendChild(message);

    scrollMessages();

    return message;
  }

  // ============================================================
  // ROBOT SPEAKING STATE
  // ============================================================

  function setSpeaking(on) {
    if (!robot) return;

    robot.classList.toggle(
      "is-speaking",
      Boolean(on)
    );
  }

  // ============================================================
  // ROBOT SPEECH BUBBLE
  // ============================================================

  function say(
    text,
    duration = 3500
  ) {
    if (!bubble) return;

    bubble.textContent = text;

    bubble.classList.add("show");

    clearTimeout(bubbleTimer);

    bubbleTimer = setTimeout(() => {
      bubble.classList.remove("show");
    }, duration);
  }

  // ============================================================
  // OPEN
  // ============================================================

  function openClaimy() {
    panel.classList.add("open");

    panel.setAttribute(
      "aria-hidden",
      "false"
    );

    fab.classList.add("active");

    say(
      "Ask me anything about this claim",
      2800
    );

    setTimeout(() => {
      if (input) {
        input.focus();
      }
    }, 50);
  }

  // ============================================================
  // CLOSE
  // ============================================================

  function closeClaimy() {
    panel.classList.remove("open");

    panel.setAttribute(
      "aria-hidden",
      "true"
    );

    fab.classList.remove("active");
  }

  // ============================================================
  // OPEN / CLOSE EVENTS
  // ============================================================

  fab.addEventListener(
    "click",
    openClaimy
  );

  if (closeButton) {
    closeButton.addEventListener(
      "click",
      closeClaimy
    );
  }

  // ============================================================
  // SUGGESTION BUTTONS
  // ============================================================

  document
    .querySelectorAll(
      ".claimy-suggestions button"
    )
    .forEach(button => {

      button.addEventListener(
        "click",
        () => {

          if (isSending) {
            return;
          }

          const question =
            button.dataset.q || "";

          if (!question) {
            return;
          }

          input.value = question;

          form.requestSubmit();
        }
      );
    });

  // ============================================================
  // REQUEST TIMEOUT
  // ============================================================

  function createTimeoutController() {

    const controller =
      new AbortController();

    const timeout =
      setTimeout(() => {
        controller.abort();
      }, REQUEST_TIMEOUT);

    return {
      controller,
      clear: () => clearTimeout(timeout)
    };
  }

  // ============================================================
  // SSE LINE PARSING
  // ============================================================
  // Splits a raw text buffer into complete "data: {...}" events,
  // returning parsed objects plus whatever incomplete text is left
  // over (to be prepended to the next chunk read from the stream).
  // ============================================================

  function parseSseBuffer(buffer) {

    const events = [];

    const parts = buffer.split("\n\n");

    // The last part may be incomplete (stream cut mid-event) - keep it.
    const remainder = parts.pop();

    for (const part of parts) {

      const line = part
        .split("\n")
        .find(l => l.startsWith("data:"));

      if (!line) {
        continue;
      }

      const jsonText = line.slice(5).trim();

      try {
        events.push(JSON.parse(jsonText));
      } catch (_) {
        // Ignore malformed event.
      }
    }

    return { events, remainder };
  }

  // ============================================================
  // SEND MESSAGE (STREAMING)
  // ============================================================

  async function sendMessage(text) {

    if (isSending) {
      return;
    }

    const cleanText =
      String(text || "").trim();

    if (!cleanText) {
      return;
    }

    // ----------------------------------------------------------
    // Lock input
    // ----------------------------------------------------------

    isSending = true;

    if (input) {
      input.disabled = true;
    }

    const sendButton =
      form.querySelector(
        'button[type="submit"]'
      );

    if (sendButton) {
      sendButton.disabled = true;
    }

    // ----------------------------------------------------------
    // User message appears immediately
    // ----------------------------------------------------------

    addMessage(
      cleanText,
      "user"
    );

    // ----------------------------------------------------------
    // Robot starts talking
    // ----------------------------------------------------------

    setSpeaking(true);

    say(
      "Checking the claim…",
      3000
    );

    // ----------------------------------------------------------
    // Typing indicator - removed once the first chunk arrives
    // ----------------------------------------------------------

    let typing = createTypingMessage();

    let botMessage = null;
    let botText = "";

    // ----------------------------------------------------------
    // Abort previous request if somehow still active
    // ----------------------------------------------------------

    if (currentController) {
      try {
        currentController.abort();
      } catch (_) {}
    }

    const timeout =
      createTimeoutController();

    currentController =
      timeout.controller;

    let streamFailed = false;

    try {

      const token = localStorage.getItem("claimguard_token") || "";
      const headers = { "Content-Type": "application/json" };
      if (token) headers.Authorization = `Bearer ${token}`;

      const response = await fetch(
        apiUrl("/api/chat/stream"),
        {
          method: "POST",
          credentials: "include",
          headers,
          body: JSON.stringify({
            message: cleanText,
            session_id: sessionId,
            claim: currentClaim()
          }),
          signal: currentController.signal
        }
      );

      if (!response.ok || !response.body) {

        let detail = `HTTP ${response.status}`;

        try {
          const errJson = await response.json();
          detail = errJson.detail || detail;
        } catch (_) {}

        throw new Error(detail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();

      let buffer = "";

      while (true) {

        const { value, done } = await reader.read();

        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });

        const { events, remainder } = parseSseBuffer(buffer);

        buffer = remainder;

        for (const event of events) {

          if (event.type === "start") {

            if (event.session_id) {
              sessionId = event.session_id;
              localStorage.setItem(getSessionStorageKey(), sessionId);
            }

          } else if (event.type === "chunk") {

            if (typing) {
              typing.remove();
              typing = null;
            }

            if (!botMessage) {
              botMessage = addMessage("", "bot");
              say("Here is what I found.", 3200);
            }

            botText += event.text || "";
            botMessage.textContent = botText;
            scrollMessages();

          } else if (event.type === "error") {

            streamFailed = true;

            if (typing) {
              typing.remove();
              typing = null;
            }

            if (!botMessage || !botText) {
              addMessage(
                event.detail
                  ? `Claimy hit an error: ${event.detail}`
                  : "I couldn't generate an answer right now.",
                "bot"
              );
              say("Hmm… I need another look 🤖", 3000);
            }

          } else if (event.type === "done") {

            if (typing) {
              typing.remove();
              typing = null;
            }

            if (!botMessage || !botText) {
              addMessage(
                "I couldn't generate an answer right now.",
                "bot"
              );
              say("Hmm… I need another look 🤖", 3000);
            }
          }
        }
      }

      if (typing) {
        typing.remove();
        typing = null;
      }

      if (!botMessage && !streamFailed) {
        addMessage(
          "I couldn't generate an answer right now.",
          "bot"
        );
        say("Hmm… I need another look 🤖", 3000);
      }

    } catch (error) {

      if (typing) {
        typing.remove();
      }

      if (error && error.name === "AbortError") {

        addMessage(
          "Claimy is taking longer than expected. Please make sure Ollama is running and try again.",
          "bot"
        );

        say("Still working…", 3500);

      } else {

        console.error("Claimy error:", error);

        addMessage(
          "I can't reach the ClaimGuard AI service right now. Please check FastAPI and Ollama.",
          "bot"
        );

        say("Please check the AI service.", 3500);
      }

    } finally {

      timeout.clear();

      currentController = null;

      isSending = false;

      if (input) {
        input.disabled = false;
        input.focus();
      }

      if (sendButton) {
        sendButton.disabled = false;
      }

      clearTimeout(speakingTimer);

      speakingTimer = setTimeout(() => {
        setSpeaking(false);
      }, 250);
    }
  }

  // ============================================================
  // FORM SUBMIT
  // ============================================================

  form.addEventListener(
    "submit",
    event => {

      event.preventDefault();

      if (isSending) {
        return;
      }

      const text =
        input.value.trim();

      if (!text) {
        return;
      }

      input.value = "";

      sendMessage(text);
    }
  );

  // ============================================================
  // ENTER KEY
  // ============================================================

  if (input) {

    input.addEventListener(
      "keydown",
      event => {

        if (
          event.key === "Enter" &&
          !event.shiftKey
        ) {

          event.preventDefault();

          if (!isSending) {
            form.requestSubmit();
          }
        }
      }
    );
  }

  // ============================================================
  // IDLE PERSONALITY
  // ============================================================

  function startIdlePersonality() {

    clearInterval(idleTimer);

    idleTimer =
      setInterval(() => {

        if (
          panel.classList.contains("open")
        ) {
          return;
        }

        if (isSending) {
          return;
        }

        if (Math.random() < 0.7) {

          const index =
            Math.floor(
              Math.random() * idleLines.length
            );

          say(idleLines[index], 2800);
        }

      }, 8500);
  }

  startIdlePersonality();

  // ============================================================
  // FIRST GREETING
  // ============================================================

  setTimeout(() => {

    if (!panel.classList.contains("open")) {

      say("Hi! I'm Claimy 👋", 3000);
    }

  }, 1200);

  // ============================================================
  // GLOBAL API
  // ============================================================

  window.openClaimy = openClaimy;
  window.closeClaimy = closeClaimy;

})();