"use client";

import {
  memo,
  type FormEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";

type Role = "user" | "assistant";

type Message = {
  role: Role;
  content: string;
};

type TrainingExample = {
  id: string;
  question: string;
  answer: string;
};

type Session = {
  id: string;
  title: string;
  messages: Message[];
  model: string;
  systemPrompt: string;
  trainingExamples: TrainingExample[];
};

type TrainingJob = {
  id: string;
  sessionId: string;
};

const storageKey = "assistente-ia-sessoes";
const activeStorageKey = `${storageKey}-ativa`;
const trainingJobStorageKey = `${storageKey}-treinamento`;
const maxMessageLength = 4000;
const maxTrainingExamples = 20;

function createSession(defaultModel = ""): Session {
  return {
    id: crypto.randomUUID(),
    title: "Nova conversa",
    messages: [],
    model: defaultModel,
    systemPrompt: "",
    trainingExamples: [],
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isMessage(value: unknown): value is Message {
  return (
    isRecord(value) &&
    (value.role === "user" || value.role === "assistant") &&
    typeof value.content === "string"
  );
}

function isTrainingExample(value: unknown): value is TrainingExample {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.question === "string" &&
    typeof value.answer === "string"
  );
}

function isTrainingJob(value: unknown): value is TrainingJob {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.sessionId === "string"
  );
}

function isSavedSession(
  value: unknown,
): value is Record<string, unknown> & {
  id: string;
  title: string;
  messages: Message[];
} {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.title === "string" &&
    Array.isArray(value.messages) &&
    value.messages.every(isMessage)
  );
}

function getErrorMessage(error: unknown, fallback: string): string {
  return error instanceof Error ? error.message : fallback;
}

function getApiError(value: unknown, fallback: string): string {
  return isRecord(value) && typeof value.error === "string"
    ? value.error
    : fallback;
}

function appendInlineMarkdown(text: string, keyPrefix: string): ReactNode[] {
  const pattern =
    /(`([^`]+)`|\*\*([^*]+)\*\*|__([^_]+)__|\*([^*]+)\*|_([^_]+)_|\[([^\]]+)\]\((https?:\/\/[^ )]+|mailto:[^ )]+)\))/g;
  const nodes: ReactNode[] = [];
  let lastIndex = 0;
  let key = 0;

  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0;
    nodes.push(text.slice(lastIndex, start));
    if (match[2] !== undefined) {
      nodes.push(<code key={`${keyPrefix}-${key++}`}>{match[2]}</code>);
    } else if (match[3] !== undefined || match[4] !== undefined) {
      nodes.push(
        <strong key={`${keyPrefix}-${key++}`}>{match[3] || match[4]}</strong>,
      );
    } else if (match[5] !== undefined || match[6] !== undefined) {
      nodes.push(
        <em key={`${keyPrefix}-${key++}`}>{match[5] || match[6]}</em>,
      );
    } else {
      nodes.push(
        <a
          href={match[8]}
          key={`${keyPrefix}-${key++}`}
          rel="noopener noreferrer"
        >
          {match[7]}
        </a>,
      );
    }
    lastIndex = start + match[0].length;
  }

  nodes.push(text.slice(lastIndex));
  return nodes;
}

const MarkdownMessage = memo(function MarkdownMessage({
  content,
}: {
  content: string;
}) {
  const lines = content.split(/\r?\n/);
  const blocks: ReactNode[] = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const fence = line.match(/^```([a-zA-Z0-9_-]*)\s*$/);
    if (fence) {
      const codeLines: string[] = [];
      index += 1;
      while (index < lines.length && !/^```\s*$/.test(lines[index])) {
        codeLines.push(lines[index]);
        index += 1;
      }
      if (index < lines.length) index += 1;
      blocks.push(
        <pre key={`block-${blocks.length}`}>
          <code className={fence[1] ? `language-${fence[1]}` : undefined}>
            {codeLines.join("\n")}
          </code>
        </pre>,
      );
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const Heading = `h${heading[1].length}` as
        | "h1"
        | "h2"
        | "h3"
        | "h4"
        | "h5"
        | "h6";
      blocks.push(
        <Heading key={`block-${blocks.length}`}>
          {appendInlineMarkdown(heading[2], `heading-${blocks.length}`)}
        </Heading>,
      );
      index += 1;
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line) || /^\s*\d+\.\s+/.test(line)) {
      const ordered = /^\s*\d+\.\s+/.test(line);
      const items: ReactNode[] = [];
      while (
        index < lines.length &&
        (ordered ? /^\s*\d+\.\s+/ : /^\s*[-*+]\s+/).test(lines[index])
      ) {
        items.push(
          <li key={`item-${items.length}`}>
            {appendInlineMarkdown(
              lines[index].replace(/^\s*(?:[-*+]|\d+\.)\s+/, ""),
              `list-${blocks.length}-${items.length}`,
            )}
          </li>,
        );
        index += 1;
      }
      blocks.push(
        ordered ? (
          <ol key={`block-${blocks.length}`}>{items}</ol>
        ) : (
          <ul key={`block-${blocks.length}`}>{items}</ul>
        ),
      );
      continue;
    }

    if (/^>\s?/.test(line)) {
      const quotes: ReactNode[] = [];
      while (index < lines.length && /^>\s?/.test(lines[index])) {
        quotes.push(
          <p key={`quote-${quotes.length}`}>
            {appendInlineMarkdown(
              lines[index].replace(/^>\s?/, ""),
              `quote-${blocks.length}-${quotes.length}`,
            )}
          </p>,
        );
        index += 1;
      }
      blocks.push(
        <blockquote key={`block-${blocks.length}`}>{quotes}</blockquote>,
      );
      continue;
    }

    const paragraph: ReactNode[] = [
      ...appendInlineMarkdown(line, `paragraph-${blocks.length}-0`),
    ];
    index += 1;
    let paragraphLine = 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(?:```|#{1,6}\s|>|[-*+]\s|\d+\.\s)/.test(lines[index])
    ) {
      paragraph.push(<br key={`break-${paragraphLine}`} />);
      paragraph.push(
        ...appendInlineMarkdown(
          lines[index],
          `paragraph-${blocks.length}-${paragraphLine++}`,
        ),
      );
      index += 1;
    }
    blocks.push(<p key={`block-${blocks.length}`}>{paragraph}</p>);
  }

  return <>{blocks}</>;
});

function processServerEvent(
  block: string,
  onToken: (token: string) => void,
): boolean {
  const data = block
    .split("\n")
    .filter((line) => line.startsWith("data:"))
    .map((line) => line.slice(5).trim())
    .join("\n");
  if (!data) return false;

  let event: unknown;
  try {
    event = JSON.parse(data);
  } catch (error) {
    throw new Error("O servidor enviou um evento de streaming inválido.", {
      cause: error,
    });
  }
  if (!isRecord(event) || typeof event.type !== "string") {
    throw new Error("O servidor enviou um evento de streaming inválido.");
  }
  if (event.type === "token" && typeof event.content === "string") {
    onToken(event.content);
  } else if (event.type === "error") {
    throw new Error(
      typeof event.error === "string"
        ? event.error
        : "O modelo não conseguiu gerar uma resposta.",
    );
  }
  return event.type === "done";
}

async function consumeEventStream(
  response: Response,
  onToken: (token: string) => void,
) {
  if (!response.body) {
    throw new Error("O navegador não conseguiu abrir o fluxo de resposta.");
  }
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
        completed =
          processServerEvent(buffer.slice(0, boundary), onToken) || completed;
        buffer = buffer.slice(boundary + 2);
        boundary = buffer.indexOf("\n\n");
      }
      if (done) {
        if (buffer.trim()) {
          completed = processServerEvent(buffer, onToken) || completed;
        }
        break;
      }
    }
  } finally {
    reader.releaseLock();
  }

  if (!completed) {
    throw new Error("A conexão foi encerrada antes do fim da resposta.");
  }
}

export default function Chat() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSessionId, setActiveSessionId] = useState("");
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [trainableModels, setTrainableModels] = useState<string[]>([]);
  const [defaultModel, setDefaultModel] = useState("");
  const [messageInput, setMessageInput] = useState("");
  const [trainingQuestion, setTrainingQuestion] = useState("");
  const [trainingAnswer, setTrainingAnswer] = useState("");
  const [status, setStatus] = useState("");
  const [trainingStatus, setTrainingStatus] = useState("");
  const [trainingJob, setTrainingJob] = useState<TrainingJob | null>(null);
  const [isSending, setIsSending] = useState(false);
  const [assistantDraft, setAssistantDraft] = useState("");
  const [isWaitingForToken, setIsWaitingForToken] = useState(false);
  const [ready, setReady] = useState(false);
  const [sessionToDelete, setSessionToDelete] = useState<Session | null>(null);
  const activeRequestController = useRef<AbortController | null>(null);
  const messageInputRef = useRef<HTMLTextAreaElement>(null);
  const messagesRef = useRef<HTMLDivElement>(null);
  const deleteDialogRef = useRef<HTMLDialogElement>(null);

  const activeSession =
    sessions.find((session) => session.id === activeSessionId) ?? sessions[0];

  useEffect(() => {
    let initialSessions: Session[] = [];
    let initialActiveSessionId = "";
    try {
      const saved = localStorage.getItem(storageKey);
      if (saved) {
        const parsed: unknown = JSON.parse(saved);
        if (!Array.isArray(parsed)) {
          throw new Error("Formato de sessões inválido.");
        }
        initialSessions = parsed.filter(isSavedSession).map((session) => ({
          id: session.id,
          title: session.title,
          messages: session.messages,
          model: typeof session.model === "string" ? session.model : "",
          systemPrompt:
            typeof session.systemPrompt === "string" ? session.systemPrompt : "",
          trainingExamples: Array.isArray(session.trainingExamples)
            ? session.trainingExamples.filter(isTrainingExample)
            : [],
        }));
      }
      if (initialSessions.length === 0) {
        initialSessions = [createSession()];
      }
      const savedActiveSessionId = localStorage.getItem(activeStorageKey);
      initialActiveSessionId = initialSessions.some(
        (session) => session.id === savedActiveSessionId,
      )
        ? savedActiveSessionId ?? initialSessions[0].id
        : initialSessions[0].id;
      try {
        const savedTrainingJob = localStorage.getItem(trainingJobStorageKey);
        if (savedTrainingJob) {
          const parsedJob: unknown = JSON.parse(savedTrainingJob);
          if (isTrainingJob(parsedJob)) setTrainingJob(parsedJob);
        }
      } catch (error) {
        console.warn("Não foi possível restaurar o treinamento em andamento.", error);
        localStorage.removeItem(trainingJobStorageKey);
      }
    } catch (error) {
      console.error("Não foi possível carregar as conversas salvas.", error);
      setStatus("Não foi possível carregar as conversas salvas neste navegador.");
      initialSessions = [createSession()];
      initialActiveSessionId = initialSessions[0].id;
    }
    setSessions(initialSessions);
    setActiveSessionId(initialActiveSessionId);
    setReady(true);
  }, []);

  useEffect(() => {
    if (!ready) return;
    try {
      if (trainingJob) {
        localStorage.setItem(trainingJobStorageKey, JSON.stringify(trainingJob));
      } else {
        localStorage.removeItem(trainingJobStorageKey);
      }
    } catch (error) {
      console.error("Não foi possível salvar o treinamento em andamento.", error);
      setTrainingStatus("Não foi possível salvar o status do treinamento.");
    }
  }, [ready, trainingJob]);

  useEffect(() => {
    if (!ready) return;
    try {
      localStorage.setItem(storageKey, JSON.stringify(sessions));
      localStorage.setItem(activeStorageKey, activeSessionId);
    } catch (error) {
      console.error("Não foi possível salvar as conversas.", error);
      setStatus("Não foi possível salvar as conversas neste navegador.");
    }
  }, [activeSessionId, ready, sessions]);

  useEffect(() => {
    const controller = new AbortController();
    async function loadModels() {
      try {
        const response = await fetch("/api/models", {
          signal: controller.signal,
        });
        const data: unknown = await response.json();
        if (!response.ok) {
          throw new Error(
            getApiError(data, "Não foi possível carregar os modelos."),
          );
        }
        if (!isRecord(data) || !Array.isArray(data.models)) {
          throw new Error("Nenhum modelo local está instalado no Ollama.");
        }
        const models = data.models.filter(
          (model): model is string => typeof model === "string",
        );
        if (models.length === 0) {
          throw new Error("Nenhum modelo local está instalado no Ollama.");
        }

        const configuredDefault =
          typeof data.default_model === "string" ? data.default_model : "";
        const trainingModels = Array.isArray(data.trainable_models)
          ? data.trainable_models.filter(
              (model): model is string => typeof model === "string",
            )
          : [];
        setAvailableModels(models);
        setTrainableModels(trainingModels);
        setDefaultModel(configuredDefault);
        setSessions((currentSessions) =>
          currentSessions.map((session) => ({
            ...session,
            model: models.includes(session.model)
              ? session.model
              : models.includes(configuredDefault)
                ? configuredDefault
                : models[0],
          })),
        );
      } catch (error) {
        if (!controller.signal.aborted) {
          setStatus(
            getErrorMessage(error, "Não foi possível carregar os modelos."),
          );
        }
      }
    }
    void loadModels();
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const job = trainingJob;
    if (!job) return;
    const jobId = job.id;
    const sessionId = job.sessionId;
    let cancelled = false;
    let timeout: ReturnType<typeof setTimeout> | undefined;

    async function checkTrainingJob() {
      try {
        const response = await fetch(`/api/training/jobs/${jobId}`);
        const data: unknown = await response.json();
        if (!response.ok) {
          throw new Error(
            getApiError(data, "Não foi possível consultar o treinamento."),
          );
        }
        if (!isRecord(data) || typeof data.status !== "string") {
          throw new Error("O servidor retornou um status de treinamento inválido.");
        }

        if (data.status === "completed") {
          if (typeof data.model !== "string") {
            throw new Error("O servidor concluiu o treino sem informar o modelo.");
          }
          const trainedModel = data.model;
          setSessions((currentSessions) =>
            currentSessions.map((session) =>
              session.id === sessionId
                ? { ...session, model: trainedModel }
                : session,
            ),
          );
          setAvailableModels((currentModels) =>
            currentModels.includes(trainedModel)
              ? currentModels
              : [...currentModels, trainedModel],
          );
          setTrainingStatus(
            `Especialista criado. O modelo ${trainedModel} foi selecionado nesta conversa.`,
          );
          setTrainingJob(null);
          return;
        }
        if (data.status === "failed") {
          setTrainingStatus(
            typeof data.error === "string"
              ? data.error
              : "O treinamento não foi concluído.",
          );
          setTrainingJob(null);
          return;
        }
        if (data.status !== "queued" && data.status !== "running") {
          throw new Error("O servidor retornou um estado de treinamento inválido.");
        }

        setTrainingStatus(
          "Treinamento em andamento. Isso pode levar alguns minutos.",
        );
        timeout = setTimeout(() => {
          if (!cancelled) void checkTrainingJob();
        }, 2000);
      } catch (error) {
        if (!cancelled) {
          setTrainingStatus(
            getErrorMessage(error, "Não foi possível consultar o treinamento."),
          );
          setTrainingJob(null);
        }
      }
    }

    void checkTrainingJob();
    return () => {
      cancelled = true;
      if (timeout) clearTimeout(timeout);
    };
  }, [trainingJob]);

  useEffect(() => {
    const messages = messagesRef.current;
    if (messages) messages.scrollTop = messages.scrollHeight;
  }, [activeSession?.messages, assistantDraft, isWaitingForToken]);

  useEffect(() => {
    const dialog = deleteDialogRef.current;
    if (!sessionToDelete || !dialog || dialog.open) return;

    dialog.showModal();
    return () => {
      if (dialog.open) dialog.close();
    };
  }, [sessionToDelete]);

  function updateActiveSession(update: Partial<Session>) {
    if (!activeSession) return;
    setSessions((currentSessions) =>
      currentSessions.map((session) =>
        session.id === activeSession.id ? { ...session, ...update } : session,
      ),
    );
  }

  function createNewSession() {
    const session = createSession(defaultModel);
    setSessions((currentSessions) => [session, ...currentSessions]);
    setActiveSessionId(session.id);
    setStatus("");
    messageInputRef.current?.focus();
  }

  function deleteSession(session: Session) {
    const remainingSessions = sessions.filter((item) => item.id !== session.id);
    const nextSessions =
      remainingSessions.length > 0
        ? remainingSessions
        : [createSession(defaultModel)];
    setSessions(nextSessions);
    if (activeSessionId === session.id) {
      setActiveSessionId(nextSessions[0].id);
    }
    setStatus("");
  }

  function confirmSessionDeletion() {
    if (!sessionToDelete) return;
    deleteSession(sessionToDelete);
    setSessionToDelete(null);
  }

  function addTrainingExample() {
    if (!activeSession) return;
    const question = trainingQuestion.trim();
    const answer = trainingAnswer.trim();
    if (
      !question ||
      !answer ||
      activeSession.trainingExamples.length >= maxTrainingExamples
    ) {
      return;
    }
    updateActiveSession({
      trainingExamples: [
        ...activeSession.trainingExamples,
        { id: crypto.randomUUID(), question, answer },
      ],
    });
    setTrainingQuestion("");
    setTrainingAnswer("");
    setTrainingStatus("");
  }

  function removeTrainingExample(exampleId: string) {
    if (!activeSession) return;
    updateActiveSession({
      trainingExamples: activeSession.trainingExamples.filter(
        (example) => example.id !== exampleId,
      ),
    });
  }

  async function trainExpert() {
    if (!activeSession || trainingJob) return;
    setTrainingStatus("");
    try {
      const response = await fetch("/api/training", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeSession.id,
          model: activeSession.model,
          system_prompt: activeSession.systemPrompt,
          examples: activeSession.trainingExamples.map(
            ({ question, answer }) => ({ question, answer }),
          ),
        }),
      });
      const data: unknown = await response.json();
      if (!response.ok) {
        throw new Error(
          getApiError(data, "Não foi possível iniciar o treinamento."),
        );
      }
      if (!isRecord(data) || typeof data.id !== "string") {
        throw new Error("O servidor retornou um treinamento inválido.");
      }
      setTrainingJob({ id: data.id, sessionId: activeSession.id });
      setTrainingStatus("Preparando o treinamento...");
    } catch (error) {
      setTrainingStatus(
        getErrorMessage(error, "Não foi possível iniciar o treinamento."),
      );
    }
  }

  async function submitMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isSending || !activeSession) return;
    const text = messageInput.trim();
    if (!text) return;

    const session = activeSession;
    const userMessage: Message = { role: "user", content: text };
    const nextMessages = [...session.messages, userMessage];
    const title =
      session.title === "Nova conversa"
        ? (() => {
            const shortTitle = text.replace(/\s+/g, " ").slice(0, 32);
            return shortTitle.length < text.length
              ? `${shortTitle}…`
              : shortTitle;
          })()
        : session.title;
    setSessions((currentSessions) =>
      currentSessions.map((item) =>
        item.id === session.id
          ? { ...item, title, messages: nextMessages }
          : item,
      ),
    );
    setMessageInput("");
    setStatus("");
    setAssistantDraft("");
    setIsWaitingForToken(true);
    setIsSending(true);

    const controller = new AbortController();
    activeRequestController.current = controller;
    let assistantText = "";
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          messages: nextMessages.slice(-20),
          model: session.model,
          system_prompt: session.systemPrompt,
        }),
      });
      if (!response.ok) {
        const data: unknown = await response.json();
        throw new Error(
          getApiError(data, "Não foi possível gerar a resposta."),
        );
      }

      await consumeEventStream(response, (token) => {
        assistantText += token;
        setAssistantDraft(assistantText);
        setIsWaitingForToken(false);
      });
      if (!assistantText.trim()) {
        throw new Error("O modelo não retornou uma resposta.");
      }
    } catch (error) {
      if (!(error instanceof Error && error.name === "AbortError")) {
        setStatus(getErrorMessage(error, "Não foi possível gerar a resposta."));
      }
    } finally {
      if (assistantText.trim()) {
        setSessions((currentSessions) =>
          currentSessions.map((item) =>
            item.id === session.id
              ? {
                  ...item,
                  messages: [
                    ...item.messages,
                    { role: "assistant", content: assistantText },
                  ],
                }
              : item,
          ),
        );
      }
      setAssistantDraft("");
      setIsWaitingForToken(false);
      setIsSending(false);
      activeRequestController.current = null;
      messageInputRef.current?.focus();
    }
  }

  return (
    <div className="panel chat-layout">
      <aside className="session-sidebar" aria-label="Sessões de conversa">
        <div className="side-brand">
          <span className="brand-icon" aria-hidden="true">
            IA
          </span>
          <div>
            <strong>Assistente</strong>
            <span>CHAT LOCAL</span>
          </div>
        </div>
        <button
          className="new-session"
          disabled={isSending}
          onClick={createNewSession}
          type="button"
        >
          <span className="new-session-icon" aria-hidden="true">
            +
          </span>
          Nova conversa
        </button>
        <p className="sidebar-label">Conversas</p>
        <nav className="session-list" aria-label="Conversas">
          {sessions.map((session) => (
            <div
              className={`session-row${session.id === activeSession?.id ? " active" : ""}`}
              key={session.id}
            >
              <button
                aria-current={
                  session.id === activeSession?.id ? "page" : undefined
                }
                className="session-item"
                disabled={isSending}
                onClick={() => {
                  setActiveSessionId(session.id);
                  setStatus("");
                }}
                type="button"
              >
                {session.title}
              </button>
              <button
                aria-label={`Excluir conversa: ${session.title}`}
                className="session-delete"
                disabled={
                  isSending || trainingJob?.sessionId === session.id
                }
                onClick={() => setSessionToDelete(session)}
                title="Excluir conversa"
                type="button"
              >
                <svg
                  aria-hidden="true"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                >
                  <path d="M10 11v6" />
                  <path d="M14 11v6" />
                  <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
                  <path d="M3 6h18" />
                  <path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
                </svg>
              </button>
            </div>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="online-dot" />
          Modelo executado localmente
        </div>
      </aside>

      <section className="chat-main">
        <header className="chat-header">
          <div>
            <h1>Assistente IA</h1>
          </div>
          <div className="model-badge">
            <span className="online-dot" />
            <label className="visually-hidden" htmlFor="model-select">
              Modelo local
            </label>
            <select
              disabled={isSending || availableModels.length === 0}
              id="model-select"
              onChange={(event) =>
                updateActiveSession({ model: event.target.value })
              }
              value={activeSession?.model ?? ""}
            >
              {availableModels.length === 0 ? (
                <option value="">Carregando modelos...</option>
              ) : (
                availableModels.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))
              )}
            </select>
          </div>
        </header>

        <section className="conversation" aria-label="Conversa com o assistente">
          <div
            aria-live="polite"
            aria-relevant="additions"
            className="messages"
            ref={messagesRef}
            role="log"
          >
            {activeSession?.messages.length === 0 && !assistantDraft && (
              <div className="welcome-state">
                <span className="welcome-icon" aria-hidden="true">
                  ✦
                </span>
                <h2>Como posso ajudar?</h2>
                <p>
                  Converse com seu assistente local. Suas conversas ficam
                  salvas neste navegador.
                </p>
              </div>
            )}
            {activeSession?.messages.map((message, index) => (
              <article
                className={`message ${message.role}`}
                key={`${activeSession.id}-${index}`}
              >
                {message.role === "assistant" ? (
                  <MarkdownMessage content={message.content} />
                ) : (
                  message.content
                )}
              </article>
            ))}
            {(assistantDraft || isWaitingForToken) && (
              <article
                className={`message assistant${isWaitingForToken ? " loading" : ""}`}
              >
                {assistantDraft ? (
                  <MarkdownMessage content={assistantDraft} />
                ) : (
                  "Gerando resposta..."
                )}
              </article>
            )}
          </div>
          {status && (
            <p className="status" role="alert">
              {status}
            </p>
          )}

          <form onSubmit={submitMessage}>
            <details className="training-settings">
              <summary>Ensinar esta conversa</summary>
              <p className="training-description">
                Adicione de 3 a {maxTrainingExamples} exemplos de pergunta e
                resposta. O ajuste é feito no modelo local com uma GPU NVIDIA.
                Llama também exige acesso aos pesos e HF_TOKEN configurado no
                arquivo .env local.
              </p>
              <label className="visually-hidden" htmlFor="training-question">
                Pergunta de exemplo
              </label>
              <textarea
                id="training-question"
                maxLength={maxMessageLength}
                onChange={(event) => setTrainingQuestion(event.target.value)}
                placeholder="Pergunta que a IA deve aprender..."
                rows={2}
                value={trainingQuestion}
              />
              <label className="visually-hidden" htmlFor="training-answer">
                Resposta ideal
              </label>
              <textarea
                id="training-answer"
                maxLength={maxMessageLength}
                onChange={(event) => setTrainingAnswer(event.target.value)}
                placeholder="Resposta que um especialista daria..."
                rows={2}
                value={trainingAnswer}
              />
              <div className="training-editor-actions">
                <span>
                  {activeSession?.trainingExamples.length ?? 0}/
                  {maxTrainingExamples} exemplos
                </span>
                <button
                  className="training-add-button"
                  disabled={
                    !trainingQuestion.trim() ||
                    !trainingAnswer.trim() ||
                    (activeSession?.trainingExamples.length ?? 0) >=
                      maxTrainingExamples
                  }
                  onClick={addTrainingExample}
                  type="button"
                >
                  Adicionar exemplo
                </button>
              </div>
              {(activeSession?.trainingExamples.length ?? 0) > 0 && (
                <ol className="training-example-list">
                  {activeSession?.trainingExamples.map((example, index) => (
                    <li key={example.id}>
                      <div>
                        <strong>Exemplo {index + 1}</strong>
                        <p>{example.question}</p>
                        <p>{example.answer}</p>
                      </div>
                      <button
                        aria-label={`Remover exemplo ${index + 1}`}
                        className="training-remove-button"
                        onClick={() => removeTrainingExample(example.id)}
                        type="button"
                      >
                        Remover
                      </button>
                    </li>
                  ))}
                </ol>
              )}
              <div className="training-footer">
                <span>
                  {activeSession &&
                  trainableModels.includes(activeSession.model)
                    ? `Base: ${activeSession.model}`
                    : "Selecione Qwen 2.5 ou Llama 3.2 para treinar"}
                </span>
                <button
                  className="training-start-button"
                  disabled={
                    isSending ||
                    trainingJob !== null ||
                    !activeSession ||
                    !trainableModels.includes(activeSession.model) ||
                    activeSession.trainingExamples.length < 3
                  }
                  onClick={() => void trainExpert()}
                  type="button"
                >
                  {trainingJob ? "Treinando..." : "Treinar especialista"}
                </button>
              </div>
              {trainingStatus && (
                <p className="training-status" role="status">
                  {trainingStatus}
                </p>
              )}
            </details>
            <details className="system-prompt-settings">
              <summary>Instruções para esta conversa</summary>
              <label className="visually-hidden" htmlFor="system-prompt">
                Instruções do sistema
              </label>
              <textarea
                disabled={isSending}
                id="system-prompt"
                maxLength={maxMessageLength}
                onChange={(event) =>
                  updateActiveSession({ systemPrompt: event.target.value })
                }
                placeholder="Ex.: Responda em português e seja objetivo."
                rows={2}
                value={activeSession?.systemPrompt ?? ""}
              />
            </details>
            <label className="visually-hidden" htmlFor="message">
              Sua mensagem
            </label>
            <div className="message-composer">
              <div className="message-composer-row">
                <textarea
                  disabled={isSending}
                  id="message"
                  maxLength={maxMessageLength}
                  name="message"
                  onChange={(event) => setMessageInput(event.target.value)}
                  placeholder="Escreva sua mensagem..."
                  ref={messageInputRef}
                  required
                  rows={2}
                  value={messageInput}
                />
                <div className="chat-actions">
                  {isSending && (
                    <button
                      className="stop-button"
                      onClick={() => activeRequestController.current?.abort()}
                      type="button"
                    >
                      Parar
                    </button>
                  )}
                  {!isSending && (
                    <button
                      aria-label="Enviar mensagem"
                      className="send-button"
                      disabled={!messageInput.trim()}
                      type="submit"
                    >
                      <span className="visually-hidden">Enviar</span>
                      <svg
                        aria-hidden="true"
                        viewBox="0 0 24 24"
                        fill="none"
                      >
                        <path
                          d="M12 19V5m0 0 6 6m-6-6-6 6"
                          stroke="currentColor"
                          strokeWidth="2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      </svg>
                    </button>
                  )}
                </div>
              </div>
              <div className="form-footer">
                <span id="char-count">
                  {messageInput.length} / {maxMessageLength}
                </span>
              </div>
            </div>
          </form>
        </section>
      </section>
      {sessionToDelete && (
        <dialog
          aria-describedby="delete-dialog-description"
          aria-labelledby="delete-dialog-title"
          aria-modal="true"
          className="delete-dialog"
          onCancel={(event) => {
            event.preventDefault();
            setSessionToDelete(null);
          }}
          onClick={(event) => {
            if (event.target === event.currentTarget) {
              setSessionToDelete(null);
            }
          }}
          ref={deleteDialogRef}
        >
          <div className="delete-dialog-icon" aria-hidden="true">
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M10 11v6" />
              <path d="M14 11v6" />
              <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" />
              <path d="M3 6h18" />
              <path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" />
            </svg>
          </div>
          <h2 id="delete-dialog-title">Excluir conversa?</h2>
          <p id="delete-dialog-description">
            A conversa <strong>{sessionToDelete.title}</strong> será removida
            deste navegador. Esta ação não pode ser desfeita.
          </p>
          <div className="delete-dialog-actions">
            <button
              autoFocus
              className="delete-cancel"
              onClick={() => setSessionToDelete(null)}
              type="button"
            >
              Cancelar
            </button>
            <button
              className="delete-confirm"
              onClick={confirmSessionDeletion}
              type="button"
            >
              Excluir conversa
            </button>
          </div>
        </dialog>
      )}
    </div>
  );
}
