import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../../src/server/auth.js";
import { generateAndSaveWeeklyReport } from "../../src/server/generate-report.js";
import { reportFailure } from "../../src/server/report-errors.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "POST") return methodNotAllowed(response, ["POST"]);
  if (!authorize(request, response, process.env.ANALYTICS_API_TOKEN)) return;
  try {
    const report = await generateAndSaveWeeklyReport({ allowCurrentWeekFallback: true });
    return response.status(200).json({ report });
  } catch (error) {
    console.error("Weekly report generation failed", error);
    const failure = reportFailure(error, "Weekly report generation failed");
    return response.status(failure.status).json({ error: failure.message });
  }
}
