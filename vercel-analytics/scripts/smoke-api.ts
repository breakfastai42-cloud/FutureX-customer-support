import { config } from "dotenv";

config({ path: ".env.local" });
const baseUrl = process.env.SMOKE_API_URL || "http://localhost:3000";
const token = process.env.ANALYTICS_API_TOKEN;
if (!token) throw new Error("ANALYTICS_API_TOKEN is required to smoke-test protected APIs");

async function get(path: string) {
  const response = await fetch(new URL(path, baseUrl), {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!response.ok) throw new Error(`${path} returned ${response.status}: ${await response.text()}`);
  return response.json() as Promise<Record<string, any>>;
}

const [analytics, questions, reports] = await Promise.all([
  get("/api/analytics?period=7"),
  get("/api/questions?period=7&limit=5"),
  get("/api/reports"),
]);

if (analytics.activity?.length !== 7) throw new Error("Expected seven daily activity buckets");
if (!Number.isInteger(analytics.kpis?.totalQuestions)) throw new Error("Missing total question KPI");
if (!Array.isArray(analytics.leaderboard) || analytics.leaderboard.length === 0) {
  throw new Error("No ranked questions returned; run npm run db:seed before this check");
}
if (!questions.items?.length || questions.total < questions.items.length) {
  throw new Error("Seeded question explorer data did not load");
}
if (!Array.isArray(reports.reports)) throw new Error("Weekly reports API did not return a report list");

console.log(JSON.stringify({
  dailyBuckets: analytics.activity.length,
  totalQuestions: analytics.kpis.totalQuestions,
  rankedQuestionGroups: analytics.leaderboard.length,
  questionRows: questions.items.length,
  savedReports: reports.reports.length,
}, null, 2));
