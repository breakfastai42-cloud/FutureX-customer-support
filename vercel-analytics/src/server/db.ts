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

export function errorStatus(error: unknown): number {
  return error instanceof Error && error.name === "DatabaseNotConfiguredError" ? 503 : 500;
}
