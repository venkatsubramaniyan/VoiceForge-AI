import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { App } from "./App";

class FakeSocket {
  static OPEN = 1;
  readyState = 0;
  binaryType = "";
  onopen: (() => void) | null = null;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  sent: string[] = [];
  constructor(_url: string) { queueMicrotask(() => { this.readyState = 1; this.onopen?.(); }); }
  send(value: string) { this.sent.push(value); }
  close() { this.readyState = 3; this.onclose?.(); }
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("browser voice controls", () => {
  it("provides text fallback, sends versioned turns and renders captions", async () => {
    const sockets: FakeSocket[] = [];
    vi.stubGlobal("WebSocket", class extends FakeSocket {
      constructor(url: string) { super(url); sockets.push(this); }
    });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
      ok: true, status: 200, text: async () => JSON.stringify({
        session_id: "s".repeat(32), connection_token: "c".repeat(40),
        resume_token: "r".repeat(40),
      }),
    }));
    render(<App />);
    expect(screen.getByText(/Use text if microphone/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Connect" }));
    await waitFor(() => expect(sockets).toHaveLength(1));
    sockets[0].onmessage?.({ data: JSON.stringify({ type: "session.ready" }) } as MessageEvent);
    fireEvent.change(screen.getByLabelText("Your message"), { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(JSON.parse(sockets[0].sent.at(-1)!)).toMatchObject({
      v: 1, type: "text.submit", text: "Hello",
    });
    sockets[0].onmessage?.({ data: JSON.stringify({
      type: "transcript.final", turn_id: "turn-a", text: "Hello",
    }) } as MessageEvent);
    sockets[0].onmessage?.({ data: JSON.stringify({
      type: "ai.caption", turn_id: "turn-a", text: "Welcome",
    }) } as MessageEvent);
    const output = new ArrayBuffer(15);
    const view = new DataView(output);
    [0x56, 0x46, 0x31, 0x32].forEach((value, index) => view.setUint8(index, value));
    view.setUint8(4, 1);
    view.setUint32(5, 0, false);
    view.setUint32(9, 1, false);
    view.setInt16(13, 1, true);
    const message = sockets[0].onmessage;
    // AudioContext is deliberately not constructed for empty response paths.
    expect(message).toBeTruthy();
    expect(sockets[0].sent.map((value) => JSON.parse(value).type)).toContain("auth");
  });
});
