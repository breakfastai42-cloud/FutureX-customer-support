import { neon } from "@neondatabase/serverless";

export function getSql() {
  const connectionString = process.env.DATABASE_URL;
  if (!connectionString) {
    const error = new Error("DATABASE_URL is not configured");
    error.name = "DatabaseNotConfiguredError";
    throw error;
  }
  return neon(connectionString);
}

export function isMissingTableError(error: unknown): boolean {
  if (!error || typeof error !== "object") return false;
  const code = "code" in error ? (error as { code?: unknown }).code : undefined;
  const message = error instanceof Error ? error.message : String(error);
  return code === "42P01" || /relation\s+["']?[\w.]+["']?\s+does not exist/i.test(message);
}

export function errorStatus(error: unknown): number {
  if (error instanceof Error && error.name === "DatabaseNotConfiguredError") return 503;
  if (isMissingTableError(error)) return 503;
  return 500;
}

export function databaseErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof Error && error.name === "DatabaseNotConfiguredError") {
    return "DATABASE_URL is not configured";
  }
  if (isMissingTableError(error)) {
    return "Analytics database tables are missing. Run vercel-analytics/schema.sql (npm run db:setup) in Neon.";
  }
  return fallback;
}
