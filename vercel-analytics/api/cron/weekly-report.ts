import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../../src/server/auth.js";
import { generateAndSaveWeeklyReport } from "../../src/server/generate-report.js";
import { reportFailure } from "../../src/server/report-errors.js";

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
    const failure = reportFailure(error, "Scheduled weekly report failed");
    return response.status(failure.status).json({ error: failure.message });
  }
}
