export type DateRange = {
  start: Date;
  endExclusive: Date;
  startDate: string;
  endDate: string;
  days: number;
};

const stopWords = new Set([
  "a", "an", "and", "are", "can", "could", "do", "does", "for", "from",
  "how", "i", "in", "is", "it", "me", "my", "of", "on", "please", "the",
  "to", "we", "what", "when", "where", "which", "who", "why", "with",
]);

const synonyms: Record<string, string> = {
  amount: "price",
  cost: "price",
  costs: "price",
  fee: "price",
  fees: "price",
  tuition: "price",
  charge: "price",
  charges: "price",
  enroll: "registration",
  enrollment: "registration",
  register: "registration",
  registered: "registration",
  registering: "registration",
  signup: "registration",
  "sign-up": "registration",
  signin: "login",
  "sign-in": "login",
  log: "login",
  logged: "login",
  password: "login",
  passcode: "login",
  test: "exam",
  tests: "exam",
  quiz: "exam",
  quizzes: "exam",
  lessons: "course",
  class: "course",
  classes: "course",
  subject: "course",
  subjects: "course",
};

const numberWords: Record<string, string> = {
  zero: "0", one: "1", two: "2", three: "3", four: "4", five: "5",
  six: "6", seven: "7", eight: "8", nine: "9", ten: "10",
};

export function normalizeQuestion(text: string): string {
  return text
    .normalize("NFKC")
    .toLocaleLowerCase("en")
    .replace(/[’']/g, "")
    .replace(/\b(sign up|sign-up|create account|enroll in)\b/g, "registration")
    .replace(/\b(zero|one|two|three|four|five|six|seven|eight|nine|ten)\b/g, (word) => numberWords[word])
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim()
    .split(/\s+/)
    .filter((word) => word && !stopWords.has(word))
    .map((word) => synonyms[word] ?? word.replace(/(ies|s)$/, (suffix) => suffix === "ies" ? "y" : ""))
    .sort()
    .join(" ");
}

export function buildQuestionGroup(question: string, category: string): string {
  const normalized = normalizeQuestion(question);
  const categoryKey = normalizeQuestion(category) || "uncategorized";
  return `${categoryKey}:${normalized || "empty"}`.slice(0, 500);
}

function parseDate(value: string | undefined, field: string): Date | undefined {
  if (!value) return undefined;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    throw new RangeError(`${field} must use YYYY-MM-DD format`);
  }
  const date = new Date(`${value}T00:00:00.000Z`);
  if (Number.isNaN(date.valueOf()) || date.toISOString().slice(0, 10) !== value) {
    throw new RangeError(`${field} is not a valid date`);
  }
  return date;
}

export function resolveDateRange(
  now: Date,
  period: string | undefined,
  fromValue?: string,
  toValue?: string,
): DateRange {
  const from = parseDate(fromValue, "from");
  const to = parseDate(toValue, "to");
  if (Boolean(from) !== Boolean(to)) {
    throw new RangeError("Provide both from and to for a custom date range");
  }

  let start: Date;
  let lastDay: Date;
  if (from && to) {
    start = from;
    lastDay = to;
  } else {
    const days = period === undefined || period === "7"
      ? 7
      : period === "14"
        ? 14
        : period === "30"
          ? 30
          : undefined;
    if (days === undefined) throw new RangeError("period must be 7, 14, or 30");
    lastDay = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
    start = new Date(lastDay);
    start.setUTCDate(start.getUTCDate() - days + 1);
  }

  if (lastDay < start) throw new RangeError("to must be on or after from");
  const days = Math.floor((lastDay.valueOf() - start.valueOf()) / 86_400_000) + 1;
  if (days > 366) throw new RangeError("Date range cannot exceed 366 days");

  const endExclusive = new Date(lastDay);
  endExclusive.setUTCDate(endExclusive.getUTCDate() + 1);
  return {
    start,
    endExclusive,
    startDate: start.toISOString().slice(0, 10),
    endDate: lastDay.toISOString().slice(0, 10),
    days,
  };
}

export function startOfIsoWeek(date: Date): Date {
  const result = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const weekday = result.getUTCDay() || 7;
  result.setUTCDate(result.getUTCDate() - weekday + 1);
  return result;
}

export function csvCell(value: unknown): string {
  let text = value == null ? "" : String(value);
  if (/^[\t\r\n ]*[=+\-@]/.test(text)) text = `'${text}`;
  return `"${text.replace(/"/g, '""')}"`;
}

export const CANONICAL_TOPIC_CATEGORIES = [
  "Registration",
  "Pricing",
  "Payments",
  "Account access",
  "Technical support",
  "Courses",
  "Exams",
  "App features",
  "General",
] as const;

const categoryAliases: Record<string, string> = {
  registration: "Registration",
  register: "Registration",
  enrollment: "Registration",
  pricing: "Pricing",
  price: "Pricing",
  packages: "Pricing",
  "pricing & packages": "Pricing",
  payments: "Payments",
  payment: "Payments",
  "registration & payment": "Payments",
  "account access": "Account access",
  account: "Account access",
  login: "Account access",
  "technical support": "Technical support",
  technical: "Technical support",
  support: "Technical support",
  courses: "Courses",
  course: "Courses",
  "courses & app features": "Courses",
  exams: "Exams",
  exam: "Exams",
  "app features": "App features",
  app: "App features",
  general: "General",
  greeting: "General",
  "general / greeting": "General",
};

const categoryRules: Array<[string, RegExp]> = [
  [
    "Payments",
    /\b(?:pay|paid|payment|receipt|telebirr|cbe|chapa|bank|transfer|deposit|transaction|invoice|locked|kefel|kfl)\b|ክፍያ|ደረሰኝ|ቴሌብር|ባንክ/i,
  ],
  [
    "Pricing",
    /\b(?:price|pricing|cost|costs|fee|fees|tuition|how much|discount|package|packages|plan|birr|etb|snt|sint)\b|ዋጋ|ስንት/i,
  ],
  [
    "Registration",
    /\b(?:register|registration|sign\s*up|signup|enroll|enrollment|join|create account|memezgeb)\b|ምዝገባ|መመዝገብ/i,
  ],
  [
    "Account access",
    /\b(?:login|log\s*in|sign\s*in|password|passcode|forgot|otp|username|phone number|activate|activation|verify account)\b|ፓስወርድ|መግባት|መለያ/i,
  ],
  [
    "Technical support",
    /\b(?:error|bug|crash|not working|doesn'?t work|isn'?t working|won'?t load|not loading|black screen|buffering|broken|issue|problem|install|update)\b|ችግር|አይሰራም/i,
  ],
  [
    "Exams",
    /\b(?:exam|exams|test|tests|quiz|quizzes|mock|past paper|result|results|score)\b|ፈተና|ውጤት/i,
  ],
  [
    "App features",
    /\b(?:offline|download|certificate|bookmark|dark mode|feature|features)\b/i,
  ],
  [
    "Courses",
    /\b(?:course|courses|lesson|lessons|subject|subjects|grade\s*\d+|math|physics|chemistry|biology|english|curriculum)\b|ክፍል|ትምህርት|ኮርስ/i,
  ],
];

export function classifyTopicCategory(
  questionText: string,
  providedCategory?: string | null,
): string {
  const trimmed = typeof providedCategory === "string" ? providedCategory.trim() : "";
  if (trimmed && trimmed.toLowerCase() !== "uncategorized") {
    const alias = categoryAliases[trimmed.toLowerCase().replace(/\s+/g, " ")];
    return alias ?? trimmed;
  }
  for (const [category, pattern] of categoryRules) {
    if (pattern.test(questionText)) {
      return category;
    }
  }
  return "General";
}
