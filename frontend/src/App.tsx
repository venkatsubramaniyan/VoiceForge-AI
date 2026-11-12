import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { beginCapture, isAudioMessage, SequentialPcmPlayer } from "./audio";
import { control } from "./protocol";

type Connection = "disconnected" | "connecting" | "connected" | "reconnecting";
type Credential = { session_id: string; connection_token: string; resume_token: string };
const MAX_RECONNECT_ATTEMPTS = 5;
const REQUEST_TIMEOUT_MS = 10_000;
class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly transient = [409, 500, 502, 503, 504].includes(status),
  ) {
    super(message);
  }
}
type WireMessage = {
  type: string;
  session_id?: string;
  turn_id?: string;
  nonce?: string;
  status?: string;
  text?: string;
  message?: string;
  code?: string;
  segment_id?: number;
  sample_rate_hz?: number;
  channels?: number;
  heartbeat_seconds?: number;
}

const api = async (path: string, init?: RequestInit): Promise<unknown> => {
  const controller = new AbortController();
  const abort = () => controller.abort();
  init?.signal?.addEventListener("abort", abort, { once: true });
  if (init?.signal?.aborted) controller.abort();
  const timer = window.setTimeout(abort, REQUEST_TIMEOUT_MS);
  try {
    const response = await fetch(path, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
    const text = await response.text();
    let body: unknown;
    try {
      body = text.trim() ? JSON.parse(text) : null;
    } catch {
      body = null;
    }
    if (!response.ok) {
      const message = typeof body === "object" && body !== null && "error" in body
        && typeof body.error === "string" && body.error.trim()
        ? body.error
        : `The voice session request failed (HTTP ${response.status}).`;
      throw new ApiError(message, response.status);
    }
    if (body === null && response.status !== 204) {
      throw new ApiError("The server returned an empty or invalid session response.", response.status);
    }
    return body;
  } catch (cause) {
    if (cause instanceof ApiError) throw cause;
    if (cause instanceof TypeError || controller.signal.aborted) {
      throw new ApiError(
        controller.signal.aborted
          ? "The voice server request was cancelled or timed out."
          : "The voice server is temporarily unreachable.",
        0,
        true,
      );
    }
    throw cause;
  } finally {
    window.clearTimeout(timer);
    init?.signal?.removeEventListener("abort", abort);
  }
};

const credentials = (body: unknown): Credential => {
  if (typeof body !== "object" || body === null
      || !("session_id" in body) || typeof body.session_id !== "string" || !body.session_id
      || !("connection_token" in body) || typeof body.connection_token !== "string" || !body.connection_token
      || !("resume_token" in body) || typeof body.resume_token !== "string" || !body.resume_token) {
    throw new ApiError("The server returned invalid session credentials.", 200);
  }
  return {
    session_id: body.session_id,
    connection_token: body.connection_token,
    resume_token: body.resume_token,
  };
};

export function App() {
  const [connection, setConnection] = useState<Connection>("disconnected");
  const [listening, setListening] = useState(false);
  const [captureStarting, setCaptureStarting] = useState(false);
  const [sttStatus, setSttStatus] = useState("Speech recognition is not connected.");
  const [status, setStatus] = useState("Connect to start a local voice session.");
  const [error, setError] = useState("");
  const [userCaption, setUserCaption] = useState("");
  const [aiCaption, setAiCaption] = useState("");
  const [text, setText] = useState("");
  const [muted, setMuted] = useState(false);
  const [heartbeatSeconds, setHeartbeatSeconds] = useState(20);
  const socketRef = useRef<WebSocket | null>(null);
  const credentialRef = useRef<Credential | null>(null);
  const captureStopRef = useRef<(() => void) | null>(null);
  const playerRef = useRef<SequentialPcmPlayer>();
  const outputSampleRate = useRef(24_000);
  const outputChannels = useRef(1);
  const pendingCaptions = useRef(new Map<string, string>());
  const activeTurn = useRef("");
  const reconnectAttempts = useRef(0);
  const reconnectTimer = useRef<number | undefined>();
  const handshakeTimer = useRef<number | undefined>();
  const requestRef = useRef<AbortController | null>(null);
  const lifecycle = useRef(0);
  const socketReady = useRef(false);
  const captureGeneration = useRef(0);
  const capturePending = useRef(false);
  const intentionalClose = useRef(false);
  const resumeMicrophoneRef = useRef(false);
  const speakingTurn = useRef("");

  if (!playerRef.current) {
    playerRef.current = new SequentialPcmPlayer(
      () => setStatus("Audio buffer underrun; continuing playback."),
      (turnId, sequence) => {
        const socket = socketRef.current;
        if (socket?.readyState === WebSocket.OPEN) {
          try {
            socket.send(control("audio.played", { turn_id: turnId, sequence }));
          } catch (cause) {
            setError(cause instanceof Error
              ? cause.message
              : "Playback acknowledgement failed; reconnecting.");
            socket.close();
          }
        }
      },
      (turnId) => {
        if (speakingTurn.current !== turnId) return;
        speakingTurn.current = "";
        if (activeTurn.current === turnId) setStatus("Response complete.");
      },
    );
  }

  const stopCapture = useCallback(() => {
    captureGeneration.current++;
    capturePending.current = false;
    captureStopRef.current?.();
    captureStopRef.current = null;
    setListening(false);
    setCaptureStarting(false);
  }, []);

  const startCapture = useCallback(async (socket: WebSocket, restoring: boolean) => {
    if (capturePending.current || captureStopRef.current || !socketReady.current) return;
    const generation = ++captureGeneration.current;
    const current = () => generation === captureGeneration.current
      && socketRef.current === socket && socketReady.current;
    capturePending.current = true;
    resumeMicrophoneRef.current = true;
    setCaptureStarting(true);
    try {
      const stop = await beginCapture(
        socket,
        (active) => { if (current()) setListening(active); },
        (message) => { if (current()) setError(message); },
      );
      if (!current()) {
        stop();
        return;
      }
      captureStopRef.current = stop;
      setStatus(restoring
        ? "Reconnected. Listening; speak naturally."
        : "Listening. Speak naturally; finalized phrases are sent for a response.");
    } catch (cause) {
      if (current()) {
        resumeMicrophoneRef.current = false;
        setListening(false);
        const detail = cause instanceof Error ? cause.message : "Microphone could not start.";
        setError(`${restoring ? "Microphone could not resume. " : ""}${detail} Use Start microphone to retry.`);
      }
    } finally {
      if (current()) {
        capturePending.current = false;
        setCaptureStarting(false);
      }
    }
  }, []);

  const disconnect = useCallback(async () => {
    const generation = ++lifecycle.current;
    intentionalClose.current = true;
    resumeMicrophoneRef.current = false;
    window.clearTimeout(reconnectTimer.current);
    reconnectTimer.current = undefined;
    window.clearTimeout(handshakeTimer.current);
    requestRef.current?.abort();
    requestRef.current = null;
    socketReady.current = false;
    stopCapture();
    playerRef.current?.clear();
    const socket = socketRef.current;
    const credential = credentialRef.current;
    socketRef.current = null;
    credentialRef.current = null;
    activeTurn.current = "";
    speakingTurn.current = "";
    pendingCaptions.current.clear();
    setConnection("disconnected");
    setStatus("Disconnected.");
    const socketOwnsSessionEnd = socket?.readyState === WebSocket.OPEN;
    if (socketOwnsSessionEnd) {
      socket.send(control("session.end", {}));
      socket.close(1000, "User disconnected");
    } else if (socket && socket.readyState === WebSocket.CONNECTING) {
      socket.close(1000, "User disconnected");
    }
    if (credential && !socketOwnsSessionEnd) {
      try {
        await api(`/api/sessions/${credential.session_id}`, {
          method: "DELETE", body: JSON.stringify({ resume_token: credential.resume_token }),
        });
      } catch (cause) {
        if (generation === lifecycle.current) {
          setError(cause instanceof Error ? cause.message : "The session could not be ended.");
        }
      }
    }
  }, [stopCapture]);

  const openSocket = useCallback((credential: Credential, reconnecting: boolean) => {
    const generation = lifecycle.current;
    socketReady.current = false;
    setConnection(reconnecting ? "reconnecting" : "connecting");
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${scheme}//${window.location.host}/api/realtime`);
    socket.binaryType = "arraybuffer";
    socketRef.current = socket;
    const current = () => lifecycle.current === generation
      && socketRef.current === socket && !intentionalClose.current;
    handshakeTimer.current = window.setTimeout(() => {
      if (current() && !socketReady.current) socket.close(4000, "Session readiness timed out");
    }, REQUEST_TIMEOUT_MS);

    socket.onopen = () => {
      if (!current()) return;
      socket.send(control("auth", {
        session_id: credential.session_id, token: credential.connection_token,
      }));
    };

    socket.onmessage = (event: MessageEvent) => {
      if (!current()) return;
      if (isAudioMessage(event.data)) {
        const turnId = activeTurn.current;
        const caption = pendingCaptions.current.get(turnId);
        if (caption) {
          setAiCaption(caption);
          pendingCaptions.current.delete(turnId);
        }
        void playerRef.current?.push(
          event.data, turnId, outputSampleRate.current, outputChannels.current,
        )
          .catch((cause: unknown) => {
            if (!current() || activeTurn.current !== turnId) return;
            setError(cause instanceof Error ? cause.message : "Audio playback failed.");
            if (socket.readyState === WebSocket.OPEN && turnId) {
              socket.send(control("turn.interrupt", { turn_id: turnId }));
            }
          });
        return;
      }
      let message: WireMessage;
      try {
        message = JSON.parse(String(event.data)) as WireMessage;
      } catch {
        setError("The server sent an invalid protocol message.");
        return;
      }
      switch (message.type) {
        case "session.ready":
          if (socketReady.current) break;
          socketReady.current = true;
          window.clearTimeout(handshakeTimer.current);
          reconnectAttempts.current = 0;
          setHeartbeatSeconds(message.heartbeat_seconds ?? 20);
          setError("");
          setConnection("connected");
          setStatus(reconnecting
            ? "Reconnected. Microphone and text input are available."
            : "Connected. Microphone and text input are available.");
          if (reconnecting && resumeMicrophoneRef.current) {
            void startCapture(socket, true);
          }
          break;
        case "stt.status":
          setSttStatus(message.message ?? `Speech recognition ${message.status ?? "status unknown"}.`);
          break;
        case "transcript.partial":
          setUserCaption(message.text ?? "");
          break;
        case "transcript.final":
          activeTurn.current = message.turn_id ?? "";
          setUserCaption(message.text ?? "");
          setStatus("Processing your request…");
          break;
        case "turn.started":
          activeTurn.current = message.turn_id ?? "";
          setStatus("VoiceForge is responding…");
          break;
        case "ai.caption":
          if (message.turn_id === activeTurn.current) {
            pendingCaptions.current.set(message.turn_id, message.text ?? "");
          }
          break;
        case "audio.start":
          if (message.turn_id) playerRef.current?.begin(message.turn_id);
          outputSampleRate.current = message.sample_rate_hz ?? 24_000;
          outputChannels.current = message.channels ?? 1;
          speakingTurn.current = message.turn_id ?? "";
          setStatus("VoiceForge is speaking.");
          break;
        case "audio.end":
          if (message.turn_id) playerRef.current?.end(message.turn_id);
          else setStatus("Response complete.");
          break;
        case "turn.completed":
          if (speakingTurn.current === message.turn_id) {
            setStatus("Finishing response playback…");
          } else {
            setStatus("Response complete.");
          }
          break;
        case "turn.interrupted":
          playerRef.current?.clear();
          pendingCaptions.current.clear();
          speakingTurn.current = "";
          activeTurn.current = "";
          setStatus("Response interrupted.");
          break;
        case "heartbeat":
          break;
        case "session.closed":
          intentionalClose.current = true;
          resumeMicrophoneRef.current = false;
          socketReady.current = false;
          stopCapture();
          playerRef.current?.clear();
          activeTurn.current = "";
          speakingTurn.current = "";
          pendingCaptions.current.clear();
          credentialRef.current = null;
          socket.close(1000, "Session ended");
          setConnection("disconnected");
          setStatus("Session ended. Click Connect to start a new session.");
          break;
        case "error":
          setError(message.message ?? `Request failed (${message.code ?? "unknown"}).`);
          break;
      }
    };

    socket.onerror = () => {
      if (current()) setError("Connection lost. Waiting for the voice server.");
    };
    socket.onclose = (event: CloseEvent) => {
      if (socketRef.current !== socket) return;
      window.clearTimeout(handshakeTimer.current);
      socketRef.current = null;
      socketReady.current = false;
      stopCapture();
      playerRef.current?.clear();
      activeTurn.current = "";
      speakingTurn.current = "";
      pendingCaptions.current.clear();
      setAiCaption("");
      setSttStatus("Speech recognition is not connected.");
      if (intentionalClose.current || !credentialRef.current) {
        setConnection("disconnected");
        return;
      }
      const stopRecovery = (message: string) => {
        resumeMicrophoneRef.current = false;
        credentialRef.current = null;
        setConnection("disconnected");
        setStatus("Automatic reconnection stopped. Click Connect to start a new session.");
        setError(message);
      };
      if (event.code === 4401 || event.code === 4403) {
        stopRecovery("Session authorization failed. Click Connect, then Start microphone if needed.");
        return;
      }
      const scheduleRecovery = () => {
        if (generation !== lifecycle.current || intentionalClose.current
            || reconnectTimer.current !== undefined) return;
        if (reconnectAttempts.current >= MAX_RECONNECT_ATTEMPTS) {
          stopRecovery("Reconnect limit reached (5 attempts). Check the backend, then click Connect and Start microphone.");
          return;
        }
        const attempt = ++reconnectAttempts.current;
        const delay = Math.min(8000, 400 * 2 ** (attempt - 1))
          * (0.75 + Math.random() * 0.5);
        setConnection("reconnecting");
        setStatus(`Reconnecting (${attempt}/${MAX_RECONNECT_ATTEMPTS})…`);
        reconnectTimer.current = window.setTimeout(async () => {
          reconnectTimer.current = undefined;
          const previous = credentialRef.current;
          if (!previous || generation !== lifecycle.current || intentionalClose.current) return;
          const controller = new AbortController();
          requestRef.current = controller;
          try {
            const renewed = credentials(await api(`/api/sessions/${previous.session_id}/resume`, {
              method: "POST", body: JSON.stringify({ resume_token: previous.resume_token }),
              signal: controller.signal,
            }));
            if (generation !== lifecycle.current || intentionalClose.current) return;
            if (renewed.session_id !== previous.session_id) {
              throw new ApiError("The server returned a different session during recovery.", 200);
            }
            credentialRef.current = renewed;
            openSocket(renewed, true);
          } catch (cause) {
            if (generation !== lifecycle.current || intentionalClose.current) return;
            if (cause instanceof ApiError && cause.transient) {
              setError(`${cause.message} Retrying automatically.`);
              scheduleRecovery();
            } else {
              const detail = cause instanceof Error ? cause.message : "Session reauthorization failed.";
              stopRecovery(`${detail} The session may have been lost after a backend restart. Click Connect to start a new session, then Start microphone.`);
            }
          } finally {
            if (requestRef.current === controller) requestRef.current = null;
          }
        }, delay);
      };
      scheduleRecovery();
    };
  }, [startCapture, stopCapture]);

  const connect = useCallback(async () => {
    if (socketRef.current || requestRef.current || reconnectTimer.current !== undefined) return;
    const generation = ++lifecycle.current;
    const controller = new AbortController();
    requestRef.current = controller;
    setConnection("connecting");
    setStatus("Connecting to the voice server…");
    setError("");
    intentionalClose.current = false;
    resumeMicrophoneRef.current = false;
    reconnectAttempts.current = 0;
    void playerRef.current?.resume().catch((cause: unknown) => {
      if (generation === lifecycle.current) {
        setError(cause instanceof Error ? cause.message : "Browser audio is unavailable.");
      }
    });
    try {
      const credential = credentials(await api("/api/sessions", {
        method: "POST", body: "{}", signal: controller.signal,
      }));
      if (generation !== lifecycle.current || intentionalClose.current) return;
      credentialRef.current = credential;
      openSocket(credential, false);
    } catch (cause) {
      if (generation === lifecycle.current && !intentionalClose.current) {
        setError(cause instanceof Error ? cause.message : "Could not create a session.");
        setConnection("disconnected");
        setStatus("Connection failed. Check the backend and click Connect.");
      }
    } finally {
      if (requestRef.current === controller) requestRef.current = null;
    }
  }, [openSocket]);

  const startMicrophone = useCallback(async () => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !socketReady.current) {
      setError("Connect before enabling the microphone.");
      return;
    }
    setError("");
    await startCapture(socket, false);
  }, [startCapture]);

  const submitText = useCallback((event: FormEvent) => {
    event.preventDefault();
    const socket = socketRef.current;
    const message = text.trim();
    if (!message) return;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setError("Connect before sending a message.");
      return;
    }
    const turnId = crypto.randomUUID();
    activeTurn.current = turnId;
    setUserCaption(message);
    setText("");
    setError("");
    socket.send(control("text.submit", { turn_id: turnId, text: message }));
  }, [text]);

  const interrupt = useCallback(() => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN || !activeTurn.current) return;
    socket.send(control("turn.interrupt", { turn_id: activeTurn.current }));
    playerRef.current?.clear();
    pendingCaptions.current.clear();
    speakingTurn.current = "";
  }, []);

  useEffect(() => {
    if (connection !== "connected") return;
    const timer = window.setInterval(() => {
      const socket = socketRef.current;
      if (socket?.readyState === WebSocket.OPEN) {
        socket.send(control("heartbeat", { nonce: crypto.randomUUID() }));
      }
    }, Math.max(1000, heartbeatSeconds * 500));
    return () => window.clearInterval(timer);
  }, [connection, heartbeatSeconds]);

  useEffect(() => {
    return () => {
      lifecycle.current++;
      intentionalClose.current = true;
      resumeMicrophoneRef.current = false;
      window.clearTimeout(reconnectTimer.current);
      reconnectTimer.current = undefined;
      window.clearTimeout(handshakeTimer.current);
      requestRef.current?.abort();
      requestRef.current = null;
      socketReady.current = false;
      stopCapture();
      playerRef.current?.dispose();
      const socket = socketRef.current;
      socketRef.current = null;
      socket?.close(1000, "Page closed");
    };
  }, [stopCapture]);

  return (
    <main className="shell">
      <header>
        <p className="eyebrow">VOICE SUPPORT • LOCAL DEVELOPMENT</p>
        <h1>VoiceForge AI</h1>
        <p className="subtitle">A browser voice session with readable captions and text fallback.</p>
      </header>

      <section className="panel" aria-labelledby="session-heading">
        <h2 id="session-heading">Session</h2>
        <p role="status" aria-live="polite" className="status">{status}</p>
        <p className="muted">{sttStatus}</p>
        {error && <p role="alert" className="error">{error}</p>}
        <div className="controls">
          {connection === "disconnected" ? (
            <button onClick={() => void connect()}>Connect</button>
          ) : (
            <button className="secondary" onClick={() => void disconnect()}>Disconnect</button>
          )}
          <button disabled={connection !== "connected" || listening || captureStarting || sttStatus.toLowerCase().includes("unavailable")} onClick={() => void startMicrophone()}>
            Start microphone
          </button>
          <button className="secondary" disabled={!listening && !captureStarting} onClick={() => {
            resumeMicrophoneRef.current = false;
            stopCapture();
          }}>Stop microphone</button>
          <button className="secondary" disabled={connection !== "connected" || !activeTurn.current} onClick={interrupt}>
            Interrupt response
          </button>
          {import.meta.env.DEV && (
            <button className="secondary" disabled={connection !== "connected"} onClick={() => {
              const socket = socketRef.current;
              if (socket?.readyState === WebSocket.OPEN && socketReady.current) {
                socket.close(4000, "Development connection drop");
              }
            }}>
              Simulate connection drop
            </button>
          )}
          <label className="toggle">
            <input type="checkbox" checked={muted} onChange={(event) => {
              const nextMuted = event.target.checked;
              setMuted(nextMuted);
              playerRef.current?.setMuted(nextMuted);
            }} />
            Mute audio
          </label>
        </div>
      </section>

      <section className="captions" aria-label="Conversation captions">
        <article className="panel caption" aria-live="polite">
          <h2>You</h2>
          <p>{userCaption || "Your partial and finalized speech captions will appear here."}</p>
        </article>
        <article className="panel caption" aria-live="polite">
          <h2>VoiceForge AI</h2>
          <p>{aiCaption || "AI captions appear as their audio segments enter playback."}</p>
        </article>
      </section>

      <section className="panel" aria-labelledby="text-heading">
        <h2 id="text-heading">Text mode</h2>
        <p className="muted">Use text if microphone or speech recognition is unavailable.</p>
        <form onSubmit={submitText}>
          <label htmlFor="message">Your message</label>
          <textarea id="message" rows={3} maxLength={4096} value={text}
            onChange={(event) => setText(event.target.value)} />
          <button disabled={!text.trim() || connection !== "connected"}>Send message</button>
        </form>
      </section>
      <footer>Local development only. No microphone is enabled until you choose Start microphone.</footer>
    </main>
  );
}
