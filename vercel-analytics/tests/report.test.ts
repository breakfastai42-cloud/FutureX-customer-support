import assert from "node:assert/strict";
import test from "node:test";
import { collectWeeklyData, generateWeeklyBrief } from "../src/server/report.ts";
import { reportFailure } from "../src/server/report-errors.ts";
import { databaseErrorMessage, errorStatus, getSql } from "../src/server/db.ts";

const reportData: Parameters<typeof generateWeeklyBrief>[2] = {
  weekStart: "2026-11-23",
  weekEnd: "2026-11-29",
  totals: { total_questions: 2, unique_students: 2, open_questions: 1 },
  groups: [{
    question_group: "registration",
    representative_question: "How do I register?",
    ask_count: 2,
  }],
  topics: [{ topic_category: "Registration", count: 2 }],
  hourly: [{ day_of_week: 1, hour_of_day: 9, count: 2 }],
  unanswered: [{ question_text: "How do I register?", topic_category: "Registration" }],
};

test("skips detail queries when the reporting week has no questions", async () => {
  let queryCount = 0;
  const sql = (async (_strings: TemplateStringsArray, ..._values: unknown[]) => {
    queryCount += 1;
    return [{ total_questions: 0, unique_students: 0, open_questions: 0 }];
  }) as unknown as ReturnType<typeof getSql>;

  const data = await collectWeeklyData(sql, new Date("2026-12-02T00:00:00.000Z"));

  assert.equal(queryCount, 1);
  assert.equal(data.totals.total_questions, 0);
  assert.deepEqual(data.groups, []);
});

function successResponse() {
  return new Response(JSON.stringify({
    candidates: [{
      content: {
        parts: [{
          text: JSON.stringify({
            executive_summary: "Two registration questions were asked.",
            top_struggles: ["Registration"],
            activity_patterns: ["Monday morning"],
            recommendations: ["Clarify registration steps."],
          }),
        }],
      },
    }],
  }), { status: 200, headers: { "Content-Type": "application/json" } });
}

test("rotates API keys before trying the next Gemini model on quota exhaustion", async () => {
  const originalFetch = globalThis.fetch;
  const attempts: Array<{ key: string | null; model: string }> = [];
  globalThis.fetch = async (input, init) => {
    const url = new URL(String(input));
    const key = new Headers(init?.headers).get("x-goog-api-key");
    const model = url.pathname.split("/models/")[1].split(":")[0];
    attempts.push({ key, model });
    if (model === "gemini-3.8-flash") {
      return new Response('{"error":{"status":"RESOURCE_EXHAUSTED"}}', { status: 429 });
    }
    return successResponse();
  };

  try {
    const brief = await generateWeeklyBrief(
      ["primary-key", "backup-key"],
      ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
      reportData,
    );

    assert.equal(brief.executive_summary, "Two registration questions were asked.");
    assert.deepEqual(attempts, [
      { key: "primary-key", model: "gemini-3.8-flash" },
      { key: "backup-key", model: "gemini-3.8-flash" },
      { key: "primary-key", model: "gemini-3.5-flash-lite" },
    ]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("does not hide non-quota Gemini errors by switching keys", async () => {
  const originalFetch = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = async () => {
    attempts += 1;
    return new Response('{"error":{"status":"PERMISSION_DENIED"}}', { status: 403 });
  };

  try {
    await assert.rejects(
      generateWeeklyBrief(["primary-key", "backup-key"], ["gemini-3.8-flash"], reportData),
      /Gemini report request failed \(403\)/,
    );
    assert.equal(attempts, 1);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("tries fallback Gemini models after a transient server error", async () => {
  const originalFetch = globalThis.fetch;
  const attempts: string[] = [];
  globalThis.fetch = async (input) => {
    const model = new URL(String(input)).pathname.split("/models/")[1].split(":")[0];
    attempts.push(model);
    if (model === "gemini-3.8-flash") {
      return new Response('{"error":{"status":"UNAVAILABLE"}}', { status: 503 });
    }
    return successResponse();
  };

  try {
    const brief = await generateWeeklyBrief(
      ["primary-key"],
      ["gemini-3.8-flash", "gemini-3.5-flash-lite"],
      reportData,
    );

    assert.equal(brief.executive_summary, "Two registration questions were asked.");
    assert.deepEqual(attempts, ["gemini-3.8-flash", "gemini-3.5-flash-lite"]);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("keeps Gemini retries within the report function time budget", async () => {
  const originalFetch = globalThis.fetch;
  const originalNow = Date.now;
  let now = 0;
  let attempts = 0;
  Date.now = () => now;
  globalThis.fetch = async () => {
    attempts += 1;
    now += 6_000;
    return new Response('{"error":{"status":"UNAVAILABLE"}}', { status: 503 });
  };

  try {
    await assert.rejects(
      generateWeeklyBrief(
        ["primary-key"],
        ["model-a", "model-b", "model-c", "model-d"],
        reportData,
      ),
      (error: unknown) => error instanceof Error && error.name === "GeminiUnavailableError",
    );
    assert.equal(attempts, 3);
  } finally {
    Date.now = originalNow;
    globalThis.fetch = originalFetch;
  }
});

test("does not call Gemini or fabricate a weekly report when there is no data", async () => {
  const originalFetch = globalThis.fetch;
  let attempts = 0;
  globalThis.fetch = async () => {
    attempts += 1;
    return successResponse();
  };

  try {
    await assert.rejects(
      generateWeeklyBrief(
        ["primary-key"],
        ["gemini-3.8-flash"],
        {
          ...reportData,
          totals: { total_questions: 0, unique_students: 0, open_questions: 0 },
          groups: [],
          topics: [],
          hourly: [],
          unanswered: [],
        },
      ),
      (error: unknown) => error instanceof Error && error.name === "NoReportDataError",
    );
    assert.equal(attempts, 0);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("returns actionable report errors for missing data and Gemini outages", () => {
  const noData = reportFailure(
    Object.assign(new Error("No report data"), { name: "NoReportDataError" }),
    "Unexpected failure",
  );
  assert.equal(noData.status, 409);
  assert.match(noData.message, /No student questions were recorded/);

  const unavailable = reportFailure(
    Object.assign(new Error("Gemini failed"), { name: "GeminiUnavailableError" }),
    "Unexpected failure",
  );
  assert.equal(unavailable.status, 503);
  assert.match(unavailable.message, /temporarily unavailable or its quota is exhausted/);

  const missingTable = Object.assign(new Error('relation "student_questions" does not exist'), { code: "42P01" });
  assert.equal(errorStatus(missingTable), 503);
  assert.match(databaseErrorMessage(missingTable, "fallback"), /schema\.sql/);
  assert.equal(reportFailure(missingTable, "fallback").status, 503);
});

test("collectWeeklyData supports current-week fallback when weekOffsetDays is 0", async () => {
  const capturedBounds: string[] = [];
  const sql = (async (_strings: TemplateStringsArray, ...values: unknown[]) => {
    capturedBounds.push(String(values[0]), String(values[1]));
    return [{ total_questions: 0, unique_students: 0, open_questions: 0 }];
  }) as unknown as ReturnType<typeof getSql>;

  const data = await collectWeeklyData(sql, new Date("2026-12-09T10:00:00.000Z"), { weekOffsetDays: 0 });
  assert.equal(data.weekStart, "2026-12-07");
  assert.equal(data.weekEnd, "2026-12-13");
  assert.equal(capturedBounds[0], "2026-12-07T00:00:00.000Z");
  assert.equal(capturedBounds[1], "2026-12-14T00:00:00.000Z");
});
