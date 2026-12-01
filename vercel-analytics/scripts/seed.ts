import { config } from "dotenv";
import { neon } from "@neondatabase/serverless";
import { buildQuestionGroup, startOfIsoWeek } from "../src/analytics.js";

config({ path: ".env.local" });
const connectionString = process.env.DATABASE_URL;
if (!connectionString) throw new Error("DATABASE_URL is required to seed Neon");
const sql = neon(connectionString);
const samples = [
  { question: "How do I register for Grade 9?", topic: "Registration", answer: "Open the app and choose your grade." },
  { question: "How can I sign up for grade nine?", topic: "Registration", answer: "Choose your grade from the registration screen." },
  { question: "How much is the Grade 9 course fee?", topic: "Pricing", answer: "Check the current pricing section in the app." },
  { question: "What is the price for grade 9 classes?", topic: "Pricing", answer: "Current course prices are listed in the app." },
  { question: "I forgot my password, how can I log in?", topic: "Account access", answer: "Use Forgot password on the login screen." },
  { question: "The video lesson will not load", topic: "Technical support", answer: null },
  { question: "When is the next exam practice?", topic: "Exams", answer: "Practice tests are available in the exam section." },
  { question: "Can I download lessons for offline use?", topic: "App features", answer: null },
  { question: "How can I change my registered phone number?", topic: "Account access", answer: "Contact support to update the registered number." },
  { question: "I paid but my course is still locked", topic: "Payments", answer: null },
  { question: "Do you have Grade 10 biology lessons?", topic: "Courses", answer: "Browse the Grade 10 course catalog in the app." },
  { question: "Where can I see my test results?", topic: "Exams", answer: "Results appear in your exam history." },
];

const now = new Date();
const weekStart = startOfIsoWeek(now);
weekStart.setUTCDate(weekStart.getUTCDate() - 7);
const weekEnd = new Date(weekStart);
weekEnd.setUTCDate(weekEnd.getUTCDate() + 6);
const studentCount = 34;
const records: Array<{
  student_id: string;
  question_text: string;
  topic_category: string;
  ai_answer_summary: string | null;
  is_answered: boolean;
  is_flagged: boolean;
  question_group: string;
  source_message_id: string;
  created_at: string;
}> = [];

await sql`DELETE FROM student_questions WHERE student_id LIKE 'demo-student-%'`;
for (let dayOffset = 0; dayOffset < 30; dayOffset += 1) {
  const date = new Date(now);
  date.setUTCDate(date.getUTCDate() - dayOffset);
  const questionsPerDay = 9 + ((dayOffset * 7 + 3) % 13);
  for (let index = 0; index < questionsPerDay; index += 1) {
    const sampleIndex = (dayOffset * 3 + index * 5) % samples.length;
    const sample = samples[sampleIndex];
    const timestamp = new Date(Date.UTC(
      date.getUTCFullYear(),
      date.getUTCMonth(),
      date.getUTCDate(),
      7 + ((index * 5 + dayOffset) % 15),
      (index * 11) % 60,
    ));
    const student = `demo-student-${String((index * 11 + dayOffset * 3) % studentCount + 1).padStart(3, "0")}`;
    records.push({
      student_id: student,
      question_text: sample.question,
      topic_category: sample.topic,
      ai_answer_summary: sample.answer,
      is_answered: Boolean(sample.answer),
      is_flagged: !sample.answer,
      question_group: buildQuestionGroup(sample.question, sample.topic),
      source_message_id: `demo:${dayOffset}:${index}`,
      created_at: timestamp.toISOString(),
    });
  }
}

await sql`
  INSERT INTO student_questions
    (student_id, question_text, topic_category, ai_answer_summary, is_answered,
     is_flagged, question_group, source_message_id, created_at)
  SELECT seeded.student_id, seeded.question_text, seeded.topic_category,
         seeded.ai_answer_summary, seeded.is_answered, seeded.is_flagged,
         seeded.question_group, seeded.source_message_id, seeded.created_at
  FROM jsonb_to_recordset(${JSON.stringify(records)}::jsonb) AS seeded(
    student_id text, question_text text, topic_category text, ai_answer_summary text,
    is_answered boolean, is_flagged boolean, question_group text,
    source_message_id text, created_at timestamptz
  )
  ON CONFLICT (source_message_id) DO NOTHING
`;

await sql`
  INSERT INTO weekly_reports
    (week_start, week_end, total_questions, unique_students, top_questions_json,
     ai_summary, insights_and_recommendations)
  SELECT ${weekStart.toISOString().slice(0, 10)}::date,
         ${weekEnd.toISOString().slice(0, 10)}::date,
         COUNT(*)::int,
         COUNT(DISTINCT student_id)::int,
         '[]'::jsonb,
         'Demo seed is ready. Generate a Gemini report to create a fresh evidence-based summary.',
         '{"top_struggles":["Registration and course pricing","Login and password recovery","Video playback and payments"],"activity_patterns":["Activity varies by weekday, with the busiest period in the afternoon."],"recommendations":["Review unanswered payment and video questions.","Clarify grade-specific pricing and registration steps."]}'::jsonb
  FROM student_questions
  WHERE created_at >= ${weekStart.toISOString()} AND created_at < ${new Date(weekEnd.valueOf() + 86_400_000).toISOString()}
  ON CONFLICT (week_start) DO UPDATE SET
    week_end = EXCLUDED.week_end,
    total_questions = EXCLUDED.total_questions,
    unique_students = EXCLUDED.unique_students,
    top_questions_json = EXCLUDED.top_questions_json,
    ai_summary = EXCLUDED.ai_summary,
    insights_and_recommendations = EXCLUDED.insights_and_recommendations,
    created_at = NOW()
`;

console.log(`Inserted ${records.length} demo questions for ${studentCount} synthetic student IDs.`);
