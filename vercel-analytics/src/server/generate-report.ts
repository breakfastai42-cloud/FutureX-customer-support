import { getSql } from "./db.js";
import { collectWeeklyData, generateWeeklyBrief } from "./report.js";

export async function generateAndSaveWeeklyReport(
  options: { allowCurrentWeekFallback?: boolean } = {},
) {
  const apiKeys = [
    process.env.GEMINI_API_KEY,
    process.env.GEMINI_API_KEY2,
    process.env.GEMINI_API_KEY3,
    process.env.GEMINI_API_KEY4,
    process.env.GEMINI_API_KEY5,
  ].filter((key): key is string => Boolean(key?.trim()));
  if (apiKeys.length === 0) {
    const error = new Error("At least one GEMINI_API_KEY is not configured");
    error.name = "GeminiNotConfiguredError";
    throw error;
  }
  const defaultModels = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
  ];
  const models = (process.env.GEMINI_MODELS || [
    process.env.GEMINI_MODEL || defaultModels[0],
    ...defaultModels.slice(1),
  ].join(","))
    .split(",")
    .map((model) => model.trim())
    .filter(Boolean);
  const sql = getSql();
  const now = new Date();
  let data = await collectWeeklyData(sql, now);
  if (options.allowCurrentWeekFallback && Number(data.totals.total_questions ?? 0) === 0) {
    const currentWeekData = await collectWeeklyData(sql, now, { weekOffsetDays: 0 });
    if (Number(currentWeekData.totals.total_questions ?? 0) > 0) {
      data = currentWeekData;
    }
  }
  const brief = await generateWeeklyBrief(
    apiKeys,
    models,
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
