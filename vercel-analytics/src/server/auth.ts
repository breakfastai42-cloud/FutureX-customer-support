import { timingSafeEqual } from "node:crypto";
import type { VercelRequest, VercelResponse } from "@vercel/node";

function matchesBearer(request: VercelRequest, expected: string | undefined): boolean {
  if (!expected) return false;
  const header = request.headers.authorization;
  if (typeof header !== "string" || !header.startsWith("Bearer ")) return false;
  const candidate = Buffer.from(header.slice(7));
  const key = Buffer.from(expected);
  return candidate.length === key.length && timingSafeEqual(candidate, key);
}

export function authorize(
  request: VercelRequest,
  response: VercelResponse,
  expected: string | undefined,
): boolean {
  if (matchesBearer(request, expected)) return true;
  response.setHeader("WWW-Authenticate", "Bearer");
  response.status(401).json({ error: "Unauthorized" });
  return false;
}

export function methodNotAllowed(response: VercelResponse, methods: string[]): void {
  response.setHeader("Allow", methods.join(", "));
  response.status(405).json({ error: "Method not allowed" });
}
