import { databaseErrorMessage, errorStatus, isMissingTableError } from "./db.js";

export function reportFailure(
  error: unknown,
  fallbackMessage: string,
): { status: number; message: string } {
  const name = error instanceof Error ? error.name : "";
  if (name === "NoReportDataError") {
    return {
      status: 409,
      message: "No student questions were recorded yet. Connect Telegram analytics ingestion and try again after new questions arrive.",
    };
  }
  if (name === "GeminiNotConfiguredError") {
    return {
      status: 503,
      message: "Configure at least one Gemini API key (GEMINI_API_KEY through GEMINI_API_KEY5) in Vercel.",
    };
  }
  if (name === "GeminiModelsNotConfiguredError") {
    return {
      status: 503,
      message: "Configure at least one supported text-generation model in GEMINI_MODELS.",
    };
  }
  if (name === "GeminiUnavailableError") {
    return {
      status: 503,
      message: "Gemini is temporarily unavailable or its quota is exhausted. Try again later.",
    };
  }
  if (name === "GeminiAuthenticationError") {
    return {
      status: 502,
      message: "Gemini rejected its API key. Verify GEMINI_API_KEY and the key's Gemini API access in Vercel.",
    };
  }
  if (name === "GeminiRequestError") {
    return {
      status: 502,
      message: "Gemini rejected the report request. Check the configured model and API access.",
    };
  }
  if (name === "GeminiResponseError") {
    return {
      status: 502,
      message: "Gemini returned an invalid report. Try again.",
    };
  }
  if (name === "DatabaseNotConfiguredError" || isMissingTableError(error)) {
    return { status: errorStatus(error), message: databaseErrorMessage(error, fallbackMessage) };
  }
  return { status: errorStatus(error), message: fallbackMessage };
}
