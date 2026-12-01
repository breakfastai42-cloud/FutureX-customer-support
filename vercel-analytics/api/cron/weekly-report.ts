import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../../src/server/auth.js";
import { errorStatus } from "../../src/server/db.js";
import { generateAndSaveWeeklyReport } from "../../src/server/generate-report.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "GET" && request.method !== "POST") {
    return methodNotAllowed(response, ["GET", "POST"]);
  }
  if (!authorize(request, response, process.env.CRON_SECRET)) return;
  try {
    const report = await generateAndSaveWeeklyReport();
    return response.status(200).json({ generated: true, report });
  } catch (error) {
    console.error("Scheduled weekly report failed", error);
    const missingGemini = error instanceof Error && error.name === "GeminiNotConfiguredError";
    const missingDatabase = error instanceof Error && error.name === "DatabaseNotConfiguredError";
    const status = missingGemini ? 503 : errorStatus(error);
    return response.status(status).json({
      error: missingGemini
        ? "Configure at least one Gemini API key (GEMINI_API_KEY through GEMINI_API_KEY5)"
        : missingDatabase ? "DATABASE_URL is not configured" : "Scheduled weekly report failed",
    });
  }
}
