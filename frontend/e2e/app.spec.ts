import { expect, test } from "@playwright/test";

test("connects, shows speech status and supports text fallback", async ({ page }) => {
  await page.route("**/api/sessions", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        session_id: "a".repeat(32),
        connection_token: "b".repeat(40),
        resume_token: "c".repeat(40),
      }),
    });
  });
  await page.routeWebSocket("**/api/realtime", (socket) => {
    socket.onMessage((data) => {
      if (typeof data !== "string") return;
      const request = JSON.parse(data) as { type: string };
      if (request.type === "auth") {
        socket.send(JSON.stringify({ v: 1, type: "session.ready" }));
        socket.send(JSON.stringify({
          v: 1, type: "stt.status", status: "unavailable",
          message: "Speech recognition is unavailable. Text input is available.",
        }));
      } else if (request.type === "text.submit") {
        socket.send(JSON.stringify({
          v: 1, type: "transcript.final", turn_id: "turn-e2e", text: "Test question",
        }));
        socket.send(JSON.stringify({
          v: 1, type: "error", code: "llm_unavailable",
          message: "AI responses are not configured. You can continue in text mode.",
        }));
      }
    });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Connected");
  await expect(page.getByText(/Speech recognition is unavailable/)).toBeVisible();
  await page.getByLabel("Your message").fill("Test question");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByRole("alert")).toContainText("text mode");
  await expect(page.getByText("Test question")).toBeVisible();
});

test("acknowledges audio only after browser playback completes", async ({ page }) => {
  let playbackAck: { type: string; turn_id: string; sequence: number } | undefined;
  let submittedTurnId = "";
  await page.route("**/api/sessions", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        session_id: "a".repeat(32),
        connection_token: "b".repeat(40),
        resume_token: "c".repeat(40),
      }),
    });
  });
  await page.routeWebSocket("**/api/realtime", (socket) => {
    socket.onMessage((data) => {
      if (typeof data !== "string") return;
      const request = JSON.parse(data) as {
        type: string;
        turn_id?: string;
        sequence?: number;
      };
      if (request.type === "auth") {
        socket.send(JSON.stringify({ v: 1, type: "session.ready" }));
      } else if (request.type === "text.submit") {
        submittedTurnId = request.turn_id ?? "";
        socket.send(JSON.stringify({
          v: 1, type: "transcript.final", turn_id: request.turn_id, text: "Test question",
        }));
        socket.send(JSON.stringify({
          v: 1, type: "audio.start", turn_id: request.turn_id,
          sample_rate_hz: 24_000, channels: 1, sample_width_bytes: 2,
        }));
        const frame = Buffer.alloc(15);
        frame.set([0x56, 0x46, 0x31, 0x32, 1]);
        frame.writeUInt32BE(0, 5);
        frame.writeUInt32BE(1, 9);
        frame.writeInt16LE(1, 13);
        socket.send(frame);
      } else if (request.type === "audio.played") {
        playbackAck = {
          type: request.type,
          turn_id: request.turn_id ?? "",
          sequence: request.sequence ?? -1,
        };
        socket.send(JSON.stringify({
          v: 1, type: "audio.end", turn_id: request.turn_id,
        }));
      }
    });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("Connected");
  await page.getByLabel("Your message").fill("Test question");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByRole("status")).toContainText("Response complete.");
  expect(playbackAck).toEqual({
    type: "audio.played", turn_id: submittedTurnId, sequence: 0,
  });
});
