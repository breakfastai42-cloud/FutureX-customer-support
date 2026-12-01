import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../../src/server/auth.js";
import { errorStatus, getSql } from "../../src/server/db.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "GET") return methodNotAllowed(response, ["GET"]);
  if (!authorize(request, response, process.env.ANALYTICS_API_TOKEN)) return;
  const id = Number(request.query.id);
  if (!Number.isSafeInteger(id) || id < 1) {
    return response.status(400).json({ error: "Question ID must be a positive integer" });
  }
  try {
    const sql = getSql();
    const rows = await sql`
      SELECT id, student_id, question_text, topic_category, ai_answer_summary,
             is_answered, is_flagged, created_at
      FROM student_questions WHERE id = ${id} LIMIT 1
    `;
    if (!rows.length) return response.status(404).json({ error: "Question not found" });
    return response.status(200).json({ question: rows[0] });
  } catch (error) {
    console.error("Student question detail API failed", error);
    const configuredError = error instanceof Error && error.name === "DatabaseNotConfiguredError";
    return response.status(errorStatus(error)).json({
      error: configuredError ? "DATABASE_URL is not configured" : "Could not load question details",
    });
  }
}
