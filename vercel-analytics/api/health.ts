import type { VercelRequest, VercelResponse } from "@vercel/node";
import { methodNotAllowed } from "../src/server/auth.js";
import { getSql } from "../src/server/db.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "GET") return methodNotAllowed(response, ["GET"]);

  const configured = Boolean(process.env.DATABASE_URL);
  const status = {
    configured,
    databaseReady: false,
    schemaReady: false,
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    dashboardAuthConfigured: Boolean(process.env.ANALYTICS_API_TOKEN),
  };
  if (!configured) return response.status(200).json(status);

  try {
    const sql = getSql();
    const tables = await sql`
      SELECT to_regclass('public.student_questions') IS NOT NULL AS student_questions,
             to_regclass('public.weekly_reports') IS NOT NULL AS weekly_reports
    `;
    status.databaseReady = true;
    status.schemaReady = Boolean(tables[0]?.student_questions && tables[0]?.weekly_reports);
    return response.status(200).json(status);
  } catch (error) {
    console.error("Analytics health check failed", error);
    return response.status(503).json(status);
  }
}
