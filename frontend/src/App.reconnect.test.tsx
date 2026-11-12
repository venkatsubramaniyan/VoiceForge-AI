import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const audio = vi.hoisted(() => ({
  begin: vi.fn(),
  stopped: vi.fn(),
  clear: vi.fn(),
  dispose: vi.fn(),
  push: vi.fn(async () => undefined),
}));

vi.mock("./audio", () => ({
  beginCapture: audio.begin,
  isAudioMessage: (data: unknown) => data instanceof ArrayBuffer,
  SequentialPcmPlayer: class {
    resume = vi.fn(async () => undefined);
    clear = audio.clear;
    dispose = audio.dispose;
    push = audio.push;
    begin = vi.fn();
    setMuted = vi.fn();
  },
}));

import { App } from "./App";

class ReconnectSocket {
  static OPEN = 1;
  readyState = 0;
  binaryType = "";
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onclose: ((event: CloseEvent) => void) | null = null;
  onerror: (() => void) | null = null;
  sent: string[] = [];

  constructor(_url: string) {}

  open() {
    this.readyState = 1;
    this.onopen?.();
  }

  message(body: object) {
    this.onmessage?.({ data: JSON.stringify(body) } as MessageEvent);
  }

  send(value: string) {
    this.sent.push(value);
  }

  close(code = 1006) {
    this.readyState = 3;
    this.onclose?.({ code } as CloseEvent);
  }
}

const credential = {
  session_id: "s".repeat(32),
  connection_token: "c".repeat(40),
  resume_token: "r".repeat(40),
};
const renewed = { ...credential, connection_token: "d".repeat(40), resume_token: "n".repeat(40) };
const response = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status });
const advance = async (ms = 400) => {
  await act(async () => { await vi.advanceTimersByTimeAsync(ms); });
};
const ready = async (socket: ReconnectSocket) => {
  await act(async () => {
    socket.open();
    socket.message({ type: "session.ready" });
  });
};

function setup() {
  const sockets: ReconnectSocket[] = [];
  vi.stubGlobal("WebSocket", class extends ReconnectSocket {
    constructor(url: string) {
      super(url);
      sockets.push(this);
    }
  });
  const fetchMock = vi.fn<typeof fetch>()
    .mockImplementation(async (input) =>
      response(String(input).endsWith("/resume") ? renewed : credential));
  vi.stubGlobal("fetch", fetchMock);
  const view = render(<App />);
  const connect = async () => {
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Connect" })); });
    await ready(sockets[sockets.length - 1]);
  };
  const microphone = async () => {
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Start microphone" }));
    });
  };
  return { ...view, sockets, fetchMock, connect, microphone };
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(Math, "random").mockReturnValue(0.5);
  audio.begin.mockImplementation(async (_socket, onState) => {
    onState(true);
    return audio.stopped;
  });
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
  vi.clearAllMocks();
});

describe("realtime reconnect", () => {
  it("simulates a drop through normal authenticated recovery and restores active capture only after readiness", async () => {
    vi.stubEnv("DEV", true);
    const { connect, microphone, sockets, fetchMock } = setup();
    expect(screen.getByRole("button", { name: "Simulate connection drop" })).toBeDisabled();
    await connect();
    await microphone();
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: "Simulate connection drop" }));
    });
    expect(sockets[0].readyState).toBe(3);
    expect(sockets[0].sent.map((value) => JSON.parse(value).type)).toEqual(["auth"]);
    expect(audio.stopped).toHaveBeenCalledOnce();
    expect(audio.clear).toHaveBeenCalledOnce();
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (1/5)");
    expect(screen.getByRole("button", { name: "Simulate connection drop" })).toBeDisabled();
    await advance();
    expect(fetchMock.mock.calls[1][0]).toBe(`/api/sessions/${credential.session_id}/resume`);
    expect(JSON.parse(String(fetchMock.mock.calls[1][1]?.body))).toEqual({
      resume_token: credential.resume_token,
    });
    expect(audio.begin).toHaveBeenCalledTimes(1);
    act(() => sockets[1].open());
    expect(JSON.parse(sockets[1].sent[0])).toMatchObject({
      type: "auth", session_id: credential.session_id, token: renewed.connection_token,
    });
    expect(audio.begin).toHaveBeenCalledTimes(1);
    await act(async () => { sockets[1].message({ type: "session.ready" }); });
    expect(audio.begin).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnected. Listening");
    expect(screen.getByRole("button", { name: "Simulate connection drop" })).toBeEnabled();
    expect(fetchMock.mock.calls.map(([url]) => url)).toEqual([
      "/api/sessions", `/api/sessions/${credential.session_id}/resume`,
    ]);
  });

  it("does not force successful recovery when the simulated drop receives an authorization rejection", async () => {
    vi.stubEnv("DEV", true);
    const { connect, microphone, sockets, fetchMock } = setup();
    await connect();
    await microphone();
    fetchMock.mockResolvedValueOnce(response({ error: "Resume denied" }, 403));
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: "Simulate connection drop" }));
    });
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent("Resume denied");
    expect(sockets).toHaveLength(1);
    expect(audio.begin).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Connect" })).toBeEnabled();
  });

  it("returns to ready without starting an inactive microphone after a simulated drop", async () => {
    vi.stubEnv("DEV", true);
    const { connect, sockets } = setup();
    await connect();
    act(() => {
      fireEvent.click(screen.getByRole("button", { name: "Simulate connection drop" }));
    });
    await advance();
    await ready(sockets[1]);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnected. Microphone and text input are available.");
    expect(audio.begin).not.toHaveBeenCalled();
  });

  it("does not render the simulation control outside development mode", () => {
    vi.stubEnv("DEV", false);
    setup();
    expect(screen.queryByRole("button", { name: "Simulate connection drop" })).toBeNull();
  });

  it("stops old capture/audio, waits for session.ready, resumes once and ignores stale events", async () => {
    const { connect, microphone, sockets, fetchMock } = setup();
    await connect();
    await microphone();
    act(() => {
      sockets[0].message({ type: "transcript.final", turn_id: "obsolete", text: "Old question" });
      sockets[0].message({ type: "ai.caption", turn_id: "obsolete", text: "Old answer" });
      sockets[0].close();
      sockets[0].onclose?.({ code: 1006 } as CloseEvent);
    });
    expect(audio.stopped).toHaveBeenCalledOnce();
    expect(audio.clear).toHaveBeenCalledOnce();
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (1/5)");
    await advance();
    expect(sockets).toHaveLength(2);
    expect(audio.begin).toHaveBeenCalledTimes(1);
    await ready(sockets[1]);
    expect(audio.begin).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnected. Listening");
    act(() => {
      sockets[1].message({ type: "session.ready" });
      sockets[0].message({ type: "session.closed" });
      sockets[0].onerror?.();
      sockets[0].onmessage?.({ data: new ArrayBuffer(15) } as MessageEvent);
    });
    expect(audio.begin).toHaveBeenCalledTimes(2);
    expect(audio.push).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(sockets[1].sent.map((value) => JSON.parse(value).type)).toEqual(["auth"]);
  });

  it("retries a network failure and automatically resumes the same session", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    fetchMock.mockRejectedValueOnce(new TypeError("Failed to fetch"));
    act(() => sockets[0].close());
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent("temporarily unreachable");
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (2/5)");
    await advance(800);
    await ready(sockets[1]);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnected");
    expect(screen.queryByRole("alert")).toBeNull();
    expect(fetchMock.mock.calls[2][0]).toBe(`/api/sessions/${credential.session_id}/resume`);
    expect(audio.begin).not.toHaveBeenCalled();
  });

  it.each([[0, 300], [1, 500]])("applies bounded jitter (%s) before the first retry", async (random, delay) => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    vi.mocked(Math.random).mockReturnValue(random);
    act(() => sockets[0].close());
    await advance(delay - 1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await advance(1);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it.each([409, 500, 502, 503, 504])("retries HTTP %i with bounded backoff", async (status) => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    fetchMock.mockResolvedValueOnce(response({ error: `Temporary ${status}` }, status));
    act(() => sockets[0].close());
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent(`Temporary ${status}`);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (2/5)");
    await advance(799);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await advance(1);
    expect(sockets).toHaveLength(2);
    await ready(sockets[1]);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnected");
  });

  it.each(["", "<html>proxy unavailable</html>", "{"])(
    "sanitizes non-JSON temporary responses (%j) without losing retryable status",
    async (body) => {
      const { connect, sockets, fetchMock } = setup();
      await connect();
      fetchMock.mockResolvedValueOnce(new Response(body, { status: 503 }));
      act(() => sockets[0].close());
      await advance();
      expect(screen.getByRole("alert")).toHaveTextContent("HTTP 503");
      expect(screen.getByRole("alert").textContent).not.toMatch(/JSON|html|Unexpected/);
      await advance(800);
      await ready(sockets[1]);
      expect(screen.queryByRole("alert")).toBeNull();
    },
  );

  it.each(["", "{", "null", "{}"])(
    "rejects malformed successful recovery responses (%j), never opening an unauthenticated socket",
    async (body) => {
      const { connect, sockets, fetchMock } = setup();
      await connect();
      fetchMock.mockResolvedValueOnce(new Response(body, { status: 200 }));
      act(() => sockets[0].close());
      await advance();
      expect(screen.getByRole("alert")).toHaveTextContent(/invalid session/);
      expect(screen.getByRole("alert").textContent).not.toContain("Unexpected");
      expect(screen.getByRole("button", { name: "Connect" })).toBeEnabled();
      await advance(60_000);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(sockets).toHaveLength(1);
    },
  );

  it.each([401, 403])("does not retry HTTP %i or silently create a replacement session", async (status) => {
    const { connect, microphone, sockets, fetchMock } = setup();
    await connect();
    await microphone();
    fetchMock.mockResolvedValueOnce(response({ error: "Session is unavailable or not owned by this identity" }, status));
    act(() => sockets[0].close());
    await advance();
    expect(screen.getByRole("alert")).toHaveTextContent("Session is unavailable");
    expect(screen.getByRole("alert")).toHaveTextContent("backend restart");
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(sockets).toHaveLength(1);
    await connect();
    expect(fetchMock.mock.calls[2][0]).toBe("/api/sessions");
    expect(audio.begin).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Start microphone" })).toBeEnabled();
  });

  it("never auto-resumes microphone after intentional Disconnect followed by Connect", async () => {
    const { connect, microphone, sockets, fetchMock } = setup();
    await connect();
    await microphone();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    });
    expect(audio.stopped).toHaveBeenCalledOnce();
    expect(sockets[0].sent.map((value) => JSON.parse(value).type)).toContain("session.end");
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await connect();
    expect(audio.begin).toHaveBeenCalledTimes(1);
    await microphone();
    expect(audio.begin).toHaveBeenCalledTimes(2);
  });

  it("reports restoration failure and permits a manual microphone retry", async () => {
    const { connect, microphone, sockets } = setup();
    await connect();
    await microphone();
    audio.begin.mockRejectedValueOnce(new Error("Microphone permission was denied."));
    act(() => sockets[0].close());
    await advance();
    await ready(sockets[1]);
    expect(screen.getByRole("alert")).toHaveTextContent("Microphone could not resume");
    expect(screen.getByRole("button", { name: "Start microphone" })).toBeEnabled();
    await microphone();
    expect(audio.begin).toHaveBeenCalledTimes(3);
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("exhausts exactly five attempts with a useful terminal message", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    act(() => sockets[0].close());
    for (const delay of [400, 800, 1600, 3200, 6400]) await advance(delay);
    expect(fetchMock).toHaveBeenCalledTimes(6);
    expect(screen.getByRole("alert")).toHaveTextContent("Reconnect limit reached (5 attempts)");
    expect(screen.getByRole("status")).toHaveTextContent("Automatic reconnection stopped");
    expect(screen.getByRole("button", { name: "Connect" })).toBeEnabled();
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(6);
  });

  it("counts pre-ready socket failures without resetting the retry budget or microphone intent", async () => {
    const { connect, microphone, sockets } = setup();
    await connect();
    await microphone();
    act(() => sockets[0].close());
    await advance();
    act(() => sockets[1].close());
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (2/5)");
    await advance(800);
    await ready(sockets[2]);
    expect(audio.begin).toHaveBeenCalledTimes(2);
    act(() => sockets[2].close());
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (1/5)");
  });

  it("stops on WebSocket authorization rejection", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    act(() => sockets[0].close(4401));
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("alert")).toHaveTextContent("Session authorization failed");
  });

  it("times out stalled HTTP recovery and retries without overlapping requests", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    fetchMock.mockImplementationOnce((_input, init) => new Promise((_resolve, reject) => {
      init?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")));
    }));
    act(() => sockets[0].close());
    await advance();
    await advance(9999);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    await advance(1);
    expect(screen.getByRole("alert")).toHaveTextContent("timed out");
    await advance(800);
    expect(sockets).toHaveLength(2);
  });

  it("times out a socket that never becomes ready without resuming capture", async () => {
    const { connect, microphone, sockets } = setup();
    await connect();
    await microphone();
    act(() => sockets[0].close());
    await advance();
    await advance(10_000);
    expect(sockets[1].readyState).toBe(3);
    expect(screen.getByRole("status")).toHaveTextContent("Reconnecting (2/5)");
    expect(audio.begin).toHaveBeenCalledTimes(1);
  });

  it("cancels a scheduled retry on Disconnect and does not restore microphone on the next Connect", async () => {
    const { connect, microphone, sockets, fetchMock } = setup();
    await connect();
    await microphone();
    act(() => sockets[0].close());
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    });
    await advance(60_000);
    expect(fetchMock.mock.calls.map(([url]) => url)).not.toContain(`/api/sessions/${credential.session_id}/resume`);
    await connect();
    expect(audio.begin).toHaveBeenCalledTimes(1);
  });

  it("aborts pending recovery on unmount and ignores its late success", async () => {
    const { connect, microphone, sockets, fetchMock, unmount } = setup();
    await connect();
    await microphone();
    let resolve: ((response: Response) => void) | undefined;
    fetchMock.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    act(() => sockets[0].close());
    await advance();
    const signal = fetchMock.mock.calls[1][1]?.signal;
    unmount();
    expect(signal?.aborted).toBe(true);
    await act(async () => { resolve?.(response(renewed)); });
    await advance(60_000);
    expect(sockets).toHaveLength(1);
    expect(audio.stopped).toHaveBeenCalledOnce();
    expect(audio.dispose).toHaveBeenCalledOnce();
  });

  it("cancels the retry timer on unmount", async () => {
    const { connect, sockets, fetchMock, unmount } = setup();
    await connect();
    act(() => sockets[0].close());
    unmount();
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(vi.getTimerCount()).toBe(0);
  });

  it("ignores a recovery response arriving after Disconnect and a new Connect", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    let resolve: ((response: Response) => void) | undefined;
    fetchMock.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    act(() => sockets[0].close());
    await advance();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    });
    await connect();
    expect(sockets).toHaveLength(2);
    await act(async () => { resolve?.(response(renewed)); });
    expect(sockets).toHaveLength(2);
    expect(screen.getByRole("status")).toHaveTextContent("Connected");
  });

  it("closes the live socket on unmount without scheduling recovery", async () => {
    const { connect, sockets, fetchMock, unmount } = setup();
    await connect();
    unmount();
    expect(sockets[0].readyState).toBe(3);
    await advance(60_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("stops a capture that finishes opening after intentional Disconnect", async () => {
    const { connect, microphone } = setup();
    await connect();
    let resolve: ((stop: () => void) => void) | undefined;
    audio.begin.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await microphone();
    expect(screen.getByRole("button", { name: "Start microphone" })).toBeDisabled();
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Disconnect" }));
    });
    const staleStop = vi.fn();
    await act(async () => { resolve?.(staleStop); });
    expect(staleStop).toHaveBeenCalledOnce();
    await connect();
    expect(audio.begin).toHaveBeenCalledTimes(1);
  });

  it("sanitizes invalid JSON on initial Connect without accepting credentials", async () => {
    const { fetchMock, sockets } = setup();
    fetchMock.mockResolvedValueOnce(new Response("{", { status: 200 }));
    await act(async () => { fireEvent.click(screen.getByRole("button", { name: "Connect" })); });
    expect(screen.getByRole("alert")).toHaveTextContent("empty or invalid session response");
    expect(sockets).toHaveLength(0);
    expect(screen.getByRole("button", { name: "Connect" })).toBeEnabled();
  });

  it("rejects recovery credentials for a different session", async () => {
    const { connect, sockets, fetchMock } = setup();
    await connect();
    fetchMock.mockResolvedValueOnce(response({ ...renewed, session_id: "different" }));
    act(() => sockets[0].close());
    await advance();
    expect(sockets).toHaveLength(1);
    expect(screen.getByRole("alert")).toHaveTextContent("different session during recovery");
  });
});
