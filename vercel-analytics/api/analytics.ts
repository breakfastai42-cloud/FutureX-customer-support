import type { VercelRequest, VercelResponse } from "@vercel/node";
import { authorize, methodNotAllowed } from "../src/server/auth.js";
import { databaseErrorMessage, errorStatus, getSql } from "../src/server/db.js";
import { resolveDateRange } from "../src/analytics.js";
import { backfillUncategorizedQuestions } from "../src/server/backfill-categories.js";

export default async function handler(request: VercelRequest, response: VercelResponse) {
  response.setHeader("Cache-Control", "no-store");
  if (request.method !== "GET") return methodNotAllowed(response, ["GET"]);
  if (!authorize(request, response, process.env.ANALYTICS_API_TOKEN)) return;
  try {
    const range = resolveDateRange(
      new Date(),
      typeof request.query.period === "string" ? request.query.period : "7",
      typeof request.query.from === "string" ? request.query.from : undefined,
      typeof request.query.to === "string" ? request.query.to : undefined,
    );
    const previousStart = new Date(range.start);
    previousStart.setUTCDate(previousStart.getUTCDate() - range.days);
    const today = new Date();
    const todayStart = new Date(Date.UTC(today.getUTCFullYear(), today.getUTCMonth(), today.getUTCDate()));
    const weekStart = new Date(todayStart);
    weekStart.setUTCDate(weekStart.getUTCDate() - 6);
    const sql = getSql();
    await backfillUncategorizedQuestions(sql);

    const [activity, currentTotals, previousTotals, todayTotals, leaderboard, topics, heatmap, openQuestions] = await Promise.all([
      sql`
        WITH days AS (
          SELECT generate_series(
            ${range.startDate}::date, ${range.endDate}::date, INTERVAL '1 day'
          )::date AS day
        ), daily AS (
          SELECT (created_at AT TIME ZONE 'UTC')::date AS day,
                 COUNT(*)::int AS questions,
                 COUNT(DISTINCT COALESCE(student_id, 'anonymous:' || id::text))::int AS students
          FROM student_questions
          WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
          GROUP BY day
        )
        SELECT days.day::text AS date, COALESCE(daily.questions, 0)::int AS questions,
               COALESCE(daily.students, 0)::int AS students
        FROM days LEFT JOIN daily USING (day) ORDER BY days.day
      `,
      sql`
        SELECT COUNT(*)::int AS total_questions,
               COUNT(DISTINCT COALESCE(student_id, 'anonymous:' || id::text))::int AS unique_students
        FROM student_questions
        WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
      `,
      sql`
        SELECT COUNT(*)::int AS total_questions
        FROM student_questions
        WHERE created_at >= ${previousStart.toISOString()} AND created_at < ${range.start.toISOString()}
      `,
      sql`
        SELECT COUNT(DISTINCT COALESCE(student_id, 'anonymous:' || id::text))::int AS active_students
        FROM student_questions
        WHERE created_at >= ${todayStart.toISOString()} AND created_at < ${new Date(todayStart.valueOf() + 86_400_000).toISOString()}
      `,
      sql`
        WITH current_period AS (
          SELECT question_group, MIN(question_text) AS representative_question,
                 MIN(topic_category) AS category,
                 (ARRAY_AGG(DISTINCT question_text ORDER BY question_text))[1:5] AS similar_phrasings,
                 COUNT(*)::int AS ask_count
          FROM student_questions
          WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
          GROUP BY question_group
        ), previous_period AS (
          SELECT question_group, COUNT(*)::int AS previous_count
          FROM student_questions
          WHERE created_at >= ${previousStart.toISOString()} AND created_at < ${range.start.toISOString()}
          GROUP BY question_group
        )
        SELECT c.question_group, c.representative_question, c.category,
               c.similar_phrasings, c.ask_count,
               COALESCE(p.previous_count, 0)::int AS previous_count,
               ROUND(c.ask_count * 100.0 / NULLIF((SELECT SUM(ask_count) FROM current_period), 0), 1) AS volume_percent,
               c.ask_count - COALESCE(p.previous_count, 0) AS change
        FROM current_period c LEFT JOIN previous_period p USING (question_group)
        ORDER BY c.ask_count DESC, c.representative_question LIMIT 8
      `,
      sql`
        SELECT topic_category AS category, COUNT(*)::int AS count
        FROM student_questions
        WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
        GROUP BY topic_category ORDER BY count DESC
      `,
      sql`
        SELECT EXTRACT(ISODOW FROM created_at AT TIME ZONE 'UTC')::int AS day_of_week,
               EXTRACT(HOUR FROM created_at AT TIME ZONE 'UTC')::int AS hour_of_day,
               COUNT(*)::int AS count
        FROM student_questions
        WHERE created_at >= ${range.start.toISOString()} AND created_at < ${range.endExclusive.toISOString()}
        GROUP BY day_of_week, hour_of_day
      `,
      sql`
        SELECT id, student_id, question_text, topic_category, is_answered, is_flagged, created_at
        FROM student_questions
        WHERE (is_answered = FALSE OR is_flagged = TRUE)
        ORDER BY is_flagged DESC, created_at DESC LIMIT 8
      `,
    ]);

    const currentCount = Number(currentTotals[0]?.total_questions ?? 0);
    const previousCount = Number(previousTotals[0]?.total_questions ?? 0);
    const growthPercent = previousCount === 0
      ? currentCount > 0 ? 100 : 0
      : Math.round(((currentCount - previousCount) / previousCount) * 1000) / 10;

    const weekly = await sql`
      SELECT COUNT(*)::int AS total_questions,
             COUNT(DISTINCT COALESCE(student_id, 'anonymous:' || id::text))::int AS unique_students
      FROM student_questions
      WHERE created_at >= ${weekStart.toISOString()} AND created_at < ${new Date(todayStart.valueOf() + 86_400_000).toISOString()}
    `;
    return response.status(200).json({
      range: { from: range.startDate, to: range.endDate, days: range.days },
      kpis: {
        totalQuestions: currentCount,
        activeStudentsToday: Number(todayTotals[0]?.active_students ?? 0),
        uniqueStudents: Number(currentTotals[0]?.unique_students ?? 0),
        weeklyQuestions: Number(weekly[0]?.total_questions ?? 0),
        weeklyUniqueStudents: Number(weekly[0]?.unique_students ?? 0),
        growthPercent,
        topQuestion: leaderboard[0]?.representative_question ?? null,
        topTopic: topics[0]?.category ?? null,
      },
      activity,
      leaderboard,
      topics,
      heatmap,
      openQuestions,
    });
  } catch (error) {
    console.error("Student analytics API failed", error);
    const status = error instanceof RangeError ? 400 : errorStatus(error);
    return response.status(status).json({
      error: error instanceof RangeError
        ? error.message
        : databaseErrorMessage(error, "Could not load student analytics"),
    });
  }
}
