import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../src/server/auth.js";
import { errorStatus, getSql } from "../src/server/db.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "GET") return methodNotAllowed(response, ["GET"]);
  if (!authorize(request, response, process.env.ANALYTICS_API_TOKEN)) return;
  try {
    const sql = getSql();
    const weekStart = typeof request.query.week_start === "string" ? request.query.week_start : null;
    if (weekStart && !/^\d{4}-\d{2}-\d{2}$/.test(weekStart)) {
      return response.status(400).json({ error: "week_start must use YYYY-MM-DD format" });
    }
    if (weekStart) {
      const parsedDate = new Date(`${weekStart}T00:00:00.000Z`);
      if (Number.isNaN(parsedDate.valueOf()) || parsedDate.toISOString().slice(0, 10) !== weekStart) {
        return response.status(400).json({ error: "week_start is not a valid date" });
      }
    }
    const reports = weekStart
      ? await sql`
          SELECT id, week_start, week_end, total_questions, unique_students,
                 top_questions_json, ai_summary, insights_and_recommendations, created_at
          FROM weekly_reports WHERE week_start = ${weekStart}::date LIMIT 1
        `
      : await sql`
          SELECT id, week_start, week_end, total_questions, unique_students,
                 top_questions_json, ai_summary, insights_and_recommendations, created_at
          FROM weekly_reports ORDER BY week_start DESC LIMIT 12
        `;
    return response.status(200).json({ reports });
  } catch (error) {
    console.error("Weekly reports API failed", error);
    const configuredError = error instanceof Error && error.name === "DatabaseNotConfiguredError";
    return response.status(errorStatus(error)).json({
      error: configuredError ? "DATABASE_URL is not configured" : "Could not load weekly reports",
    });
  }
}
