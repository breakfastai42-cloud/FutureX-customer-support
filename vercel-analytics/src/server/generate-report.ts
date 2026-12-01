import { getSql } from "./db.js";
import { collectWeeklyData, generateWeeklyBrief } from "./report.js";

export async function generateAndSaveWeeklyReport() {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    const error = new Error("GEMINI_API_KEY is not configured");
    error.name = "GeminiNotConfiguredError";
    throw error;
  }
  const sql = getSql();
  const data = await collectWeeklyData(sql, new Date());
  const brief = await generateWeeklyBrief(
    apiKey,
    process.env.GEMINI_MODEL || "gemini-2.5-flash",
    data,
  );
  const insights = {
    top_struggles: brief.top_struggles,
    activity_patterns: brief.activity_patterns,
    recommendations: brief.recommendations,
    generated_week: { from: data.weekStart, to: data.weekEnd },
  };
  const saved = await sql`
    INSERT INTO weekly_reports
      (week_start, week_end, total_questions, unique_students, top_questions_json,
       ai_summary, insights_and_recommendations)
    VALUES
      (${data.weekStart}::date, ${data.weekEnd}::date,
       ${Number(data.totals.total_questions)}, ${Number(data.totals.unique_students)},
       ${JSON.stringify(data.groups)}::jsonb, ${brief.executive_summary},
       ${JSON.stringify(insights)}::jsonb)
    ON CONFLICT (week_start) DO UPDATE SET
      week_end = EXCLUDED.week_end,
      total_questions = EXCLUDED.total_questions,
      unique_students = EXCLUDED.unique_students,
      top_questions_json = EXCLUDED.top_questions_json,
      ai_summary = EXCLUDED.ai_summary,
      insights_and_recommendations = EXCLUDED.insights_and_recommendations,
      created_at = NOW()
    RETURNING id, week_start, week_end, total_questions, unique_students,
              top_questions_json, ai_summary, insights_and_recommendations, created_at
  `;
  return saved[0];
}
