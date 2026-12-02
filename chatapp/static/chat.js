const storageKey = "assistente-ia-sessoes";
const activeStorageKey = `${storageKey}-ativa`;
const defaultModel = document.body.dataset.defaultModel;
const form = document.querySelector("#chat-form");
const messageInput = document.querySelector("#message");
const systemPromptInput = document.querySelector("#system-prompt");
const count = document.querySelector("#char-count");
const modelSelect = document.querySelector("#model-select");
const submitButton = document.querySelector("#submit-button");
const stopButton = document.querySelector("#stop-button");
const newSessionButton = document.querySelector("#new-session");
const sessionList = document.querySelector("#session-list");
const messagesElement = document.querySelector("#messages");
const status = document.querySelector("#status");
let isSending = false;
let activeRequestController = null;
let availableModels = [];

function showStatus(text) {
  status.textContent = text;
  status.hidden = false;
}

function createSession() {
  return {
    id: crypto.randomUUID(),
    title: "Nova conversa",
    messages: [],
    model: defaultModel,
    systemPrompt: ""
  };
}

function loadSessions() {
  const saved = localStorage.getItem(storageKey);
  if (!saved) return [];
  try {
    const parsed = JSON.parse(saved);
    if (!Array.isArray(parsed)) throw new Error("Formato de sessões inválido.");
    return parsed
      .filter((session) =>
        session &&
        typeof session.id === "string" &&
        typeof session.title === "string" &&
        Array.isArray(session.messages) &&
        session.messages.every((item) =>
          item &&
          ["user", "assistant"].includes(item.role) &&
          typeof item.content === "string"
        )
      )
      .map((session) => ({
        ...session,
        model: typeof session.model === "string" ? session.model : defaultModel,
        systemPrompt: typeof session.systemPrompt === "string" ? session.systemPrompt : ""
      }));
  } catch (error) {
    console.error("Não foi possível carregar as conversas salvas.", error);
    showStatus("Não foi possível carregar as conversas salvas neste navegador.");
    return [];
  }
}

let sessions = loadSessions();
if (sessions.length === 0) sessions = [createSession()];
const savedActiveSessionId = localStorage.getItem(activeStorageKey);
let activeSessionId = sessions.some((session) => session.id === savedActiveSessionId)
  ? savedActiveSessionId
  : sessions[0].id;

function saveSessions() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(sessions));
    localStorage.setItem(activeStorageKey, activeSessionId);
  } catch (error) {
    console.error("Não foi possível salvar as conversas.", error);
    showStatus("Não foi possível salvar as conversas neste navegador.");
  }
}

function activeSession() {
  return sessions.find((session) => session.id === activeSessionId);
}

function selectSessionModel(session) {
  if (availableModels.length > 0 && !availableModels.includes(session.model)) {
    session.model = availableModels.includes(defaultModel) ? defaultModel : availableModels[0];
    saveSessions();
  }
  modelSelect.value = session.model;
  systemPromptInput.value = session.systemPrompt;
}

function setSending(sending) {
  isSending = sending;
  messageInput.disabled = sending;
  systemPromptInput.disabled = sending;
  modelSelect.disabled = sending || availableModels.length === 0;
  submitButton.hidden = sending;
  submitButton.disabled = sending;
  stopButton.hidden = !sending;
  newSessionButton.disabled = sending;
  sessionList.querySelectorAll("button").forEach((button) => {
    button.disabled = sending;
  });
}

function renderSessions() {
  sessionList.replaceChildren();
  sessions.forEach((session) => {
    const row = document.createElement("div");
    row.className = "session-row";

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className = "session-item";
    selectButton.textContent = session.title;
    if (session.id === activeSessionId) selectButton.setAttribute("aria-current", "page");
    selectButton.disabled = isSending;
    selectButton.addEventListener("click", () => {
      activeSessionId = session.id;
      status.hidden = true;
      saveSessions();
      selectSessionModel(session);
      renderSessions();
      renderMessages();
    });

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "session-delete";
    deleteButton.textContent = "×";
    deleteButton.setAttribute("aria-label", `Excluir conversa: ${session.title}`);
    deleteButton.title = "Excluir conversa";
    deleteButton.disabled = isSending;
    deleteButton.addEventListener("click", () => {
      if (!window.confirm(`Excluir a conversa "${session.title}"? Essa ação não pode ser desfeita.`)) {
        return;
      }
      sessions = sessions.filter((item) => item.id !== session.id);
      if (sessions.length === 0) sessions = [createSession()];
      if (activeSessionId === session.id) activeSessionId = sessions[0].id;
      status.hidden = true;
      saveSessions();
      selectSessionModel(activeSession());
      renderSessions();
      renderMessages();
    });

    row.append(selectButton, deleteButton);
    sessionList.append(row);
  });
}

function addMessage(role, content, extraClass = "") {
  const bubble = document.createElement("article");
  bubble.className = `message ${role} ${extraClass}`.trim();
  if (role === "assistant") {
    renderMarkdown(bubble, content);
  } else {
    bubble.textContent = content;
  }
  messagesElement.append(bubble);
  messagesElement.scrollTop = messagesElement.scrollHeight;
  return bubble;
}

function appendInlineMarkdown(element, text) {
  const pattern = /(`([^`]+)`|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*]+)\*|_([^_]+)_|\[([^\]]+)\]\((https?:\/\/[^ )]+|mailto:[^ )]+)\))/g;
  let lastIndex = 0;
  for (const match of text.matchAll(pattern)) {
    element.append(document.createTextNode(text.slice(lastIndex, match.index)));
    let node;
    if (match[2] !== undefined) {
      node = document.createElement("code");
      node.textContent = match[2];
    } else if (match[3] !== undefined || match[4] !== undefined) {
      node = document.createElement("strong");
      node.textContent = match[3] || match[4];
    } else if (match[5] !== undefined || match[6] !== undefined) {
      node = document.createElement("em");
      node.textContent = match[5] || match[6];
    } else {
      node = document.createElement("a");
      node.href = match[8];
      node.textContent = match[7];
      node.rel = "noopener noreferrer";
    }
    element.append(node);
    lastIndex = match.index + match[0].length;
  }
  element.append(document.createTextNode(text.slice(lastIndex)));
}

function renderMarkdown(element, markdown) {
  element.replaceChildren();
  const lines = markdown.split(/\r?\n/);
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(/^```([a-zA-Z0-9_-]*)\s*$/);
    if (fence) {
      const codeLines = [];
      index += 1;
      while (index < lines.length && !/^```\s*$/.test(lines[index])) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      if (fence[1]) code.className = `language-${fence[1]}`;
      code.textContent = codeLines.join("\n");
      pre.append(code);
      element.append(pre);
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const headingElement = document.createElement(`h${heading[1].length}`);
      appendInlineMarkdown(headingElement, heading[2]);
      element.append(headingElement);
      index += 1;
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
      const ordered = /^\s*\d+\.\s+/.test(line);
      const list = document.createElement(ordered ? "ol" : "ul");
      while (
        index < lines.length &&
        (ordered ? /^\s*\d+\.\s+/ : /^\s*[-*+]\s+/).test(lines[index])
      ) {
        const item = document.createElement("li");
        appendInlineMarkdown(item, lines[index].replace(/^\s*(?:[-*+]|\d+\.)\s+/, ""));
        list.append(item);
        index += 1;
      }
      element.append(list);
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quote = document.createElement("blockquote");
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        const paragraph = document.createElement("p");
        appendInlineMarkdown(paragraph, lines[index].replace(/^>\s?/, ""));
        quote.append(paragraph);
        index += 1;
      }
      element.append(quote);
      continue;
    }

    const paragraph = document.createElement("p");
    appendInlineMarkdown(paragraph, line);
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(?:```|#{1,6}\s|>|[-*+]\s|\d+\.\s)/.test(lines[index])
    ) {
      paragraph.append(document.createElement("br"));
      appendInlineMarkdown(paragraph, lines[index]);
      index += 1;
    }
    element.append(paragraph);
  }
}

function renderMessages() {
  const session = activeSession();
  messagesElement.replaceChildren();
  if (session.messages.length === 0) {
    const emptyState = document.createElement("p");
    emptyState.className = "empty-state";
    emptyState.textContent = "Sua conversa aparecerá aqui.";
    messagesElement.append(emptyState);
    return;
  }
  session.messages.forEach((item) => addMessage(item.role, item.content));
}

function processServerEvent(block, onToken) {
  const data = block
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trim())
    .join("\n");
  if (!data) return false;

  let event;
  try {
    event = JSON.parse(data);
  } catch (error) {
    throw new Error("O servidor enviou um evento de streaming inválido.", { cause: error });
  }
  if (event.type === "token" && typeof event.content === "string") {
    onToken(event.content);
  } else if (event.type === "error") {
    throw new Error(event.error || "O modelo não conseguiu gerar uma resposta.");
  }
  return event.type === "done";
}

async function consumeEventStream(response, onToken) {
  if (!response.body) throw new Error("O navegador não conseguiu abrir o fluxo de resposta.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed = false;

  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done }).replace(/\r\n/g, "\n");
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        completed = processServerEvent(buffer.slice(0, boundary), onToken) || completed;
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
      }
      if (done) {
        if (buffer.trim()) completed = processServerEvent(buffer, onToken) || completed;
        break;
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (!completed) throw new Error("A conexão foi encerrada antes do fim da resposta.");
}

async function loadModels() {
  try {
    const response = await fetch("/api/models");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Não foi possível carregar os modelos.");
    if (!Array.isArray(data.models) || data.models.length === 0) {
      throw new Error("Nenhum modelo local está instalado no Ollama.");
    }

    availableModels = data.models;
    modelSelect.replaceChildren();
    availableModels.forEach((model) => {
      const option = document.createElement("option");
      option.value = model;
      option.textContent = model;
      modelSelect.append(option);
    });
    selectSessionModel(activeSession());
    modelSelect.disabled = isSending;
  } catch (error) {
    showStatus(error.message);
    modelSelect.disabled = true;
  }
}

newSessionButton.addEventListener("click", () => {
  const session = createSession();
  sessions.unshift(session);
  activeSessionId = session.id;
  status.hidden = true;
  saveSessions();
  selectSessionModel(session);
  renderSessions();
  renderMessages();
  messageInput.focus();
});

modelSelect.addEventListener("change", () => {
  activeSession().model = modelSelect.value;
  saveSessions();
});

systemPromptInput.addEventListener("input", () => {
  activeSession().systemPrompt = systemPromptInput.value;
  saveSessions();
});

messageInput.addEventListener("input", () => {
  count.textContent = `${messageInput.value.length} / 4000`;
});

stopButton.addEventListener("click", () => activeRequestController?.abort());

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (isSending) return;
  const text = messageInput.value.trim();
  if (!text) return;

  const session = activeSession();
  session.messages.push({ role: "user", content: text });
  if (session.title === "Nova conversa") {
    const title = text.replace(/\s+/g, " ").slice(0, 32);
    session.title = title.length < text.length ? `${title}…` : title;
  }
  messageInput.value = "";
  count.textContent = "0 / 4000";
  status.hidden = true;
  saveSessions();
  renderSessions();
  renderMessages();
  const responseBubble = addMessage("assistant", "Gerando resposta...", "loading");
  setSending(true);
  activeRequestController = new AbortController();
  let assistantText = "";
  let receivedToken = false;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: activeRequestController.signal,
      body: JSON.stringify({
        messages: session.messages.slice(-20),
        model: session.model,
        system_prompt: session.systemPrompt
      })
    });
    if (!response.ok) {
      const data = await response.json();
      throw new Error(data.error || "Não foi possível gerar a resposta.");
    }

    await consumeEventStream(response, (token) => {
      if (!receivedToken) {
        responseBubble.textContent = "";
        responseBubble.classList.remove("loading");
        receivedToken = true;
      }
      assistantText += token;
      responseBubble.textContent = assistantText;
      messagesElement.scrollTop = messagesElement.scrollHeight;
    });
    if (!assistantText.trim()) throw new Error("O modelo não retornou uma resposta.");
  } catch (error) {
    if (error.name !== "AbortError") showStatus(error.message);
  } finally {
    if (assistantText.trim()) {
      renderMarkdown(responseBubble, assistantText);
      session.messages.push({ role: "assistant", content: assistantText });
      saveSessions();
    } else {
      responseBubble.remove();
    }
    activeRequestController = null;
    setSending(false);
    renderSessions();
    renderMessages();
    messageInput.focus();
  }
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

renderSessions();
selectSessionModel(activeSession());
renderMessages();
loadModels();
