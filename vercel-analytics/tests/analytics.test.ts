import assert from "node:assert/strict";
import test from "node:test";
import {
  buildQuestionGroup,
  classifyTopicCategory,
  csvCell,
  normalizeQuestion,
  resolveDateRange,
  startOfIsoWeek,
} from "../src/analytics.ts";

test("groups equivalent phrasing using number and intent synonyms", () => {
  assert.equal(
    buildQuestionGroup("How do I register for Grade 9?", "Registration"),
    buildQuestionGroup("How can I sign up for grade nine?", "Registration"),
  );
  assert.equal(normalizeQuestion("What is the course fee?"), "course price");
});

test("resolves rolling and inclusive custom date ranges in UTC", () => {
  const now = new Date("2026-11-30T18:43:00.000Z");
  const lastWeek = resolveDateRange(now, "7");
  assert.equal(lastWeek.startDate, "2026-11-24");
  assert.equal(lastWeek.endDate, "2026-11-30");
  assert.equal(lastWeek.days, 7);
  const custom = resolveDateRange(now, undefined, "2026-11-01", "2026-11-30");
  assert.equal(custom.days, 30);
  assert.equal(custom.endExclusive.toISOString(), "2026-12-01T00:00:00.000Z");
});

test("rejects invalid and oversized custom ranges", () => {
  assert.throws(() => resolveDateRange(new Date(), undefined, "2026-02-30", "2026-03-01"), /valid date/);
  assert.throws(() => resolveDateRange(new Date(), undefined, "2025-01-01", "2026-03-01"), /366 days/);
  assert.throws(() => resolveDateRange(new Date(), undefined, "2026-01-01"), /both from and to/);
  assert.throws(() => resolveDateRange(new Date(), "90"), /period must be 7, 14, or 30/);
});

test("calculates Monday as the start of an ISO week", () => {
  assert.equal(startOfIsoWeek(new Date("2026-11-30T18:00:00Z")).toISOString(), "2026-11-30T00:00:00.000Z");
  assert.equal(startOfIsoWeek(new Date("2026-11-29T18:00:00Z")).toISOString(), "2026-11-23T00:00:00.000Z");
});

test("escapes quotes and neutralizes spreadsheet formulas in CSV cells", () => {
  assert.equal(csvCell('Question "with quotes"'), '"Question ""with quotes"""');
  assert.equal(csvCell("=HYPERLINK(\"https://example.test\")"), '"\'=HYPERLINK(""https://example.test"")"');
});

test("classifies questions instead of defaulting to Uncategorized", () => {
  assert.equal(classifyTopicCategory("How much is Grade 11?"), "Pricing");
  assert.equal(classifyTopicCategory("How do I register for Grade 9?"), "Registration");
  assert.equal(classifyTopicCategory("I paid via Telebirr but my course is locked"), "Payments");
  assert.equal(classifyTopicCategory("The video lesson is not loading"), "Technical support");
  assert.equal(classifyTopicCategory("Do you have Grade 10 biology lessons?"), "Courses");
  assert.equal(classifyTopicCategory("Where can I see my exam results?"), "Exams");
  assert.equal(classifyTopicCategory("I forgot my password"), "Account access");
  assert.equal(classifyTopicCategory("Can I download lessons offline?"), "App features");
  assert.equal(classifyTopicCategory("Hello there", "Uncategorized"), "General");
  assert.equal(classifyTopicCategory("Anything", "Pricing"), "Pricing");
});
