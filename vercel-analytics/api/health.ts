import type { VercelRequest, VercelResponse } from "@vercel/node";

export default function handler(_request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  response.status(200).json({
    configured: Boolean(process.env.DATABASE_URL),
    geminiConfigured: Boolean(process.env.GEMINI_API_KEY),
    dashboardAuthConfigured: Boolean(process.env.ANALYTICS_API_TOKEN),
  });
}
