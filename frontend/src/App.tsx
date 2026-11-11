import { useCallback, useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { beginCapture, isAudioMessage, SequentialPcmPlayer } from "./audio";
import { control } from "./protocol";

type Connection = "disconnected" | "connecting" | "connected" | "reconnecting";
type Credential = { session_id: string; connection_token: string; resume_token: string };
class ApiError extends Error {
  constructor(message: string, readonly status: number) {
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
};

const api = async (path: string, init?: RequestInit) => {
  const response = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await response.json();
  if (!response.ok) {
    throw new ApiError(body.error ?? "The voice session request failed.", response.status);
  }
  return body;
};

export function App() {
  const [connection, setConnection] = useState<Connection>("disconnected");
  const [listening, setListening] = useState(false);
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
  const intentionalClose = useRef(false);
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
    );
  }

  const stopCapture = useCallback(() => {
    captureStopRef.current?.();
    captureStopRef.current = null;
    setListening(false);
  }, []);

  const disconnect = useCallback(async () => {
    intentionalClose.current = true;
    window.clearTimeout(reconnectTimer.current);
    stopCapture();
    playerRef.current?.clear();
    const socket = socketRef.current;
    const credential = credentialRef.current;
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
        setError(cause instanceof Error ? cause.message : "The session could not be ended.");
      }
    }
    socketRef.current = null;
    credentialRef.current = null;
    activeTurn.current = "";
    pendingCaptions.current.clear();
    setConnection("disconnected");
    setStatus("Disconnected.");
  }, [stopCapture]);

  const openSocket = useCallback((credential: Credential, reconnecting: boolean) => {
    setConnection(reconnecting ? "reconnecting" : "connecting");
    const scheme = window.location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(`${scheme}//${window.location.host}/api/realtime`);
    socket.binaryType = "arraybuffer";
    socketRef.current = socket;

    socket.onopen = () => {
      socket.send(control("auth", {
        session_id: credential.session_id, token: credential.connection_token,
      }));
    };

    socket.onmessage = (event: MessageEvent) => {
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
          reconnectAttempts.current = 0;
          setHeartbeatSeconds(message.heartbeat_seconds ?? 20);
          setError("");
          setConnection("connected");
          setStatus("Connected. Microphone and text input are available.");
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
        case "turn.completed":
          speakingTurn.current = "";
          setStatus("Response complete.");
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
          setConnection("disconnected");
          break;
        case "error":
          setError(message.message ?? `Request failed (${message.code ?? "unknown"}).`);
          break;
      }
    };

    socket.onerror = () => setError("Connection error. Check the backend and try reconnecting.");
    socket.onclose = () => {
      if (socketRef.current === socket) socketRef.current = null;
      stopCapture();
      playerRef.current?.clear();
      if (intentionalClose.current || !credentialRef.current) {
        setConnection("disconnected");
        return;
      }
      if (reconnectAttempts.current >= 5) {
        setConnection("disconnected");
        setError("Reconnect limit reached. Start a new session.");
        return;
      }
      const attempt = ++reconnectAttempts.current;
      setConnection("reconnecting");
      setStatus(`Reconnecting (${attempt}/5)…`);
      const resume = async () => {
        try {
          const current = credentialRef.current;
          if (!current) return;
          const renewed = await api(`/api/sessions/${current.session_id}/resume`, {
            method: "POST", body: JSON.stringify({ resume_token: current.resume_token }),
          }) as Credential;
          credentialRef.current = renewed;
          openSocket(renewed, true);
        } catch (cause) {
          if (cause instanceof ApiError && cause.status === 409
              && reconnectAttempts.current < 5) {
            const retry = ++reconnectAttempts.current;
            const delay = Math.min(8000, 400 * 2 ** (retry - 1))
              * (0.75 + Math.random() * 0.5);
            setStatus(`Waiting for the previous connection to close (${retry}/5)…`);
            reconnectTimer.current = window.setTimeout(() => void resume(), delay);
            return;
          }
          setError(cause instanceof Error ? cause.message : "Session reauthorization failed.");
          setConnection("disconnected");
        }
      };
      const delay = Math.min(8000, 400 * 2 ** (attempt - 1)) * (0.75 + Math.random() * 0.5);
      reconnectTimer.current = window.setTimeout(() => void resume(), delay);
    };
  }, [stopCapture]);

  const connect = useCallback(async () => {
    setError("");
    intentionalClose.current = false;
    void playerRef.current?.resume().catch((cause: unknown) => {
      setError(cause instanceof Error ? cause.message : "Browser audio is unavailable.");
    });
    try {
      const credential = await api("/api/sessions", { method: "POST", body: "{}" }) as Credential;
      credentialRef.current = credential;
      openSocket(credential, false);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not create a session.");
    }
  }, [openSocket]);

  const startMicrophone = useCallback(async () => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setError("Connect before enabling the microphone.");
      return;
    }
    setError("");
    try {
      captureStopRef.current = await beginCapture(
        socket, setListening, (message) => setError(message),
      );
      setStatus("Listening. Speak naturally; finalized phrases are sent for a response.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Microphone could not start.");
    }
  }, []);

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
      window.clearTimeout(reconnectTimer.current);
      stopCapture();
      playerRef.current?.dispose();
      socketRef.current?.close(1000, "Page closed");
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
          <button disabled={connection !== "connected" || listening || sttStatus.toLowerCase().includes("unavailable")} onClick={() => void startMicrophone()}>
            Start microphone
          </button>
          <button className="secondary" disabled={!listening} onClick={stopCapture}>Stop microphone</button>
          <button className="secondary" disabled={connection !== "connected" || !activeTurn.current} onClick={interrupt}>
            Interrupt response
          </button>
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
