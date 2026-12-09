import { buildQuestionGroup, classifyTopicCategory } from "../analytics.js";
import type { getSql } from "./db.js";

type BackfillSql = ReturnType<typeof getSql>;

export async function backfillUncategorizedQuestions(sql: BackfillSql): Promise<number> {
  const rows = await sql`
    SELECT id, question_text
    FROM student_questions
    WHERE topic_category = 'Uncategorized'
       OR topic_category IS NULL
       OR btrim(topic_category) = ''
    LIMIT 200
  `;
  if (!rows.length) return 0;

  let updated = 0;
  for (const row of rows) {
    const id = Number(row.id);
    const questionText = String(row.question_text ?? "");
    const category = classifyTopicCategory(questionText);
    const group = buildQuestionGroup(questionText, category);
    await sql`
      UPDATE student_questions
      SET topic_category = ${category},
          question_group = ${group}
      WHERE id = ${id}
    `;
    updated += 1;
  }
  return updated;
}
