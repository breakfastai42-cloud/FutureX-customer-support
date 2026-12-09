import type { VercelRequest, VercelResponse } from "@vercel/node";
import { z } from "zod";
import { authorize, methodNotAllowed } from "../src/server/auth.js";
import { databaseErrorMessage, errorStatus, getSql } from "../src/server/db.js";
import { buildQuestionGroup, classifyTopicCategory, csvCell, resolveDateRange } from "../src/analytics.js";
import { backfillUncategorizedQuestions } from "../src/server/backfill-categories.js";

const questionInput = z.object({
  student_id: z.string().trim().max(200).nullable().optional(),
  question_text: z.string().trim().min(1).max(10_000),
  topic_category: z.string().trim().min(1).max(120).optional(),
  ai_answer_summary: z.string().trim().max(5_000).nullable().optional(),
  is_answered: z.boolean().optional(),
  is_flagged: z.boolean().optional(),
  source_message_id: z.string().trim().max(250).nullable().optional(),
});
const resolutionInput = z.object({
  student_id: z.string().trim().min(1).max(200),
  answer_summary: z.string().trim().min(1).max(5_000),
});

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  try {
    if (request.method === "POST") {
      if (!authorize(request, response, process.env.ANALYTICS_INGEST_TOKEN)) return;
      if (request.query.action === "resolve") {
        const parsedResolution = resolutionInput.safeParse(request.body);
        if (!parsedResolution.success) {
          return response.status(400).json({ error: "Invalid resolution payload", details: parsedResolution.error.issues });
        }
        const resolution = parsedResolution.data;
        const sql = getSql();
        const updated = await sql`
          WITH latest_open AS (
            SELECT id FROM student_questions
            WHERE student_id = ${resolution.student_id} AND is_answered = FALSE
            ORDER BY created_at DESC, id DESC LIMIT 1
          )
          UPDATE student_questions q
          SET is_answered = TRUE, is_flagged = FALSE, ai_answer_summary = ${resolution.answer_summary}
          FROM latest_open WHERE q.id = latest_open.id
          RETURNING q.id
        `;
        return response.status(200).json({ resolved: updated.length > 0 });
      }
      const parsed = questionInput.safeParse(request.body);
      if (!parsed.success) {
        return response.status(400).json({ error: "Invalid question payload", details: parsed.error.issues });
      }
      const question = parsed.data;
      const category = classifyTopicCategory(question.question_text, question.topic_category);
      const sql = getSql();
      const rows = await sql`
        INSERT INTO student_questions
          (student_id, question_text, topic_category, ai_answer_summary,
           is_answered, is_flagged, question_group, source_message_id)
        VALUES
          (${question.student_id?.trim() || null}, ${question.question_text}, ${category},
           ${question.ai_answer_summary ?? null}, ${question.is_answered ?? false},
           ${question.is_flagged ?? false}, ${buildQuestionGroup(question.question_text, category)},
           ${question.source_message_id ?? null})
        ON CONFLICT (source_message_id) DO NOTHING
        RETURNING id, created_at
      `;
      if (!rows.length) {
        return response.status(200).json({ duplicate: true });
      }
      return response.status(201).json({ question: rows[0], duplicate: false });
    }

    if (request.method !== "GET") return methodNotAllowed(response, ["GET", "POST"]);
    if (!authorize(request, response, process.env.ANALYTICS_API_TOKEN)) return;

    const params = request.query;
    const range = resolveDateRange(
      new Date(),
      typeof params.period === "string" ? params.period : "30",
      typeof params.from === "string" ? params.from : undefined,
      typeof params.to === "string" ? params.to : undefined,
    );
    const page = Math.floor(Math.max(1, Math.min(100_000, Number(params.page) || 1)));
    const exportCsv = params.format === "csv";
    const limit = exportCsv ? 5_000 : Math.floor(Math.max(1, Math.min(100, Number(params.limit) || 25)));
    const offset = (page - 1) * limit;
    const category = typeof params.category === "string" && params.category ? params.category : null;
    const unanswered = params.unanswered === "true";
    const search = typeof params.q === "string" ? params.q.trim().slice(0, 200) : "";

    const sql = getSql();
    await backfillUncategorizedQuestions(sql);
    const rows = await sql`
      SELECT id, student_id, question_text, topic_category, ai_answer_summary,
             is_answered, is_flagged, created_at
      FROM student_questions
      WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
        AND (${category}::text IS NULL OR topic_category = ${category})
        AND (${!unanswered}::boolean OR is_answered = FALSE OR is_flagged = TRUE)
        AND (${search}::text = '' OR search_document @@ plainto_tsquery('simple', ${search}))
      ORDER BY created_at DESC, id DESC
      LIMIT ${limit} OFFSET ${offset}
    `;
    const totals = await sql`
      SELECT COUNT(*)::int AS total
      FROM student_questions
      WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
        AND (${category}::text IS NULL OR topic_category = ${category})
        AND (${!unanswered}::boolean OR is_answered = FALSE OR is_flagged = TRUE)
        AND (${search}::text = '' OR search_document @@ plainto_tsquery('simple', ${search}))
    `;

    if (exportCsv) {
      const headings = ["id", "student_id", "question_text", "topic_category", "ai_answer_summary", "is_answered", "is_flagged", "created_at"];
      const csv = [
        headings.map(csvCell).join(","),
        ...rows.map((row) => headings.map((key) => csvCell(row[key])).join(",")),
      ].join("\r\n");
      response.setHeader("Content-Type", "text/csv; charset=utf-8");
      response.setHeader("Content-Disposition", `attachment; filename="student-questions-${range.startDate}-to-${range.endDate}.csv"`);
      return response.status(200).send(`\uFEFF${csv}`);
    }
    return response.status(200).json({
      items: rows,
      page,
      limit,
      total: Number(totals[0]?.total ?? 0),
      pages: Math.ceil(Number(totals[0]?.total ?? 0) / limit),
      range: { from: range.startDate, to: range.endDate },
    });
  } catch (error) {
    console.error("Student questions API failed", error);
    const status = error instanceof RangeError ? 400 : errorStatus(error);
    return response.status(status).json({
      error: error instanceof RangeError
        ? error.message
        : databaseErrorMessage(error, "Could not load student questions"),
    });
  }
}
