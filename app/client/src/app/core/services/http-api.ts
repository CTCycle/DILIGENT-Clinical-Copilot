// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { HTTP_TIMEOUT_SECONDS } from "../constants";
import { ApiResult } from "../models/types";
import { isRecord } from "../utils";
import { getDesktopSessionToken } from "./desktop-session";

export const HTTP_TIMEOUT = HTTP_TIMEOUT_SECONDS;
export const GENERIC_REQUEST_ERROR = "[ERROR] Request could not be completed. Please try again.";
export const TIMEOUT_REQUEST_ERROR = "[ERROR] Request timed out. Please retry.";
export const NETWORK_REQUEST_ERROR =
  "[ERROR] Network is unavailable. Check your connection and retry.";

export class ApiHttpError extends Error {
  constructor(
    message: string,
    readonly statusCode: number,
  ) {
    super(message);
    this.name = "ApiHttpError";
  }
}

const SENSITIVE_ERROR_FRAGMENTS = [
  "traceback",
  "stack",
  "exception",
  "token",
  "secret",
  "password",
  "authorization",
  "api key",
  "access key",
  "sql",
];

function isSafeUserFacingMessage(message: string): boolean {
  const candidate = message.trim();
  if (!candidate || candidate.length > 180) {
    return false;
  }
  const lowered = candidate.toLowerCase();
  return !SENSITIVE_ERROR_FRAGMENTS.some((fragment) => lowered.includes(fragment));
}

function extractServerDetail(data: unknown): string {
  if (!isRecord(data)) {
    return "";
  }
  const detail = data["detail"];
  if (typeof detail === "string") {
    return detail.trim();
  }
  if (Array.isArray(detail)) {
    const firstIssue = detail.find((item) => isRecord(item));
    if (firstIssue) {
      const messageCandidate = firstIssue["msg"] ?? firstIssue["message"] ?? firstIssue["detail"];
      if (typeof messageCandidate === "string") {
        return messageCandidate.trim();
      }
    }
  }
  return "";
}

function buildHttpErrorMessage(statusCode: number, detail: string): string {
  if (statusCode === 404) {
    return "[ERROR] Requested data was not found.";
  }
  if (statusCode === 408 || statusCode === 504) {
    return TIMEOUT_REQUEST_ERROR;
  }
  if (statusCode === 409) {
    // Conflicts carry their reason (blocked delete, locked agent, busy job).
    if (isSafeUserFacingMessage(detail)) {
      return `[ERROR] ${detail}`;
    }
    return "[ERROR] Another operation is already running. Please wait and retry.";
  }
  if (statusCode === 422 || statusCode === 400) {
    if (isSafeUserFacingMessage(detail)) {
      return `[ERROR] ${detail}`;
    }
    return "[ERROR] Some inputs are invalid. Review the data and retry.";
  }
  if (statusCode === 429) {
    return "[ERROR] Service is busy. Wait a moment and retry.";
  }
  if (statusCode === 502 || statusCode === 503) {
    return "[ERROR] A required service is unavailable. Please retry shortly.";
  }
  if (statusCode >= 500) {
    return "[ERROR] Service is temporarily unavailable. Please retry.";
  }
  if (isSafeUserFacingMessage(detail)) {
    return `[ERROR] ${detail}`;
  }
  return GENERIC_REQUEST_ERROR;
}

export function normalizeThrownError(error: unknown, fallback: string): string {
  if (
    error instanceof DOMException &&
    (error.name === "AbortError" || error.name === "TimeoutError")
  ) {
    return TIMEOUT_REQUEST_ERROR;
  }
  if (error instanceof TypeError) {
    return NETWORK_REQUEST_ERROR;
  }
  if (error instanceof Error && isSafeUserFacingMessage(error.message)) {
    return error.message.startsWith("[ERROR]")
      ? error.message
      : `[ERROR] ${error.message}`;
  }
  return fallback;
}

function extractTextFromResult(data: unknown): string {
  if (!data) {
    return "";
  }

  if (typeof data === "string") {
    return data;
  }

  if (Array.isArray(data)) {
    try {
      return `\`\`\`json\n${JSON.stringify(data, null, 2)}\n\`\`\``;
    } catch {
      return `${data}`;
    }
  }

  if (isRecord(data)) {
    const candidates = ["output", "result", "text", "message", "response", "detail", "error"];
    for (const key of candidates) {
      const value = data[key];
      if (typeof value === "string" && value.trim()) {
        return value;
      }
    }
    try {
      return `\`\`\`json\n${JSON.stringify(data, null, 2)}\n\`\`\``;
    } catch {
      return `${data}`;
    }
  }

  return `${data}`;
}

export async function fetchWithTimeout(
  url: string,
  options: RequestInit,
  timeoutSeconds: number = HTTP_TIMEOUT,
): Promise<Response> {
  // The signal outlives this call, so a stalled response body times out too.
  const timeout = AbortSignal.timeout(Math.max(timeoutSeconds, 1) * 1000);
  const signal = options.signal ? AbortSignal.any([options.signal, timeout]) : timeout;

  try {
    const headers = new Headers(options.headers);
    const sessionToken = getDesktopSessionToken();
    if (sessionToken) {
      headers.set("X-DILIGENT-Desktop-Session", sessionToken);
    }
    return await fetch(url, { ...options, headers, signal });
  } catch (error) {
    throw new Error(normalizeThrownError(error, GENERIC_REQUEST_ERROR));
  }
}

export function isNotFoundError(error: unknown): boolean {
  return error instanceof ApiHttpError && error.statusCode === 404;
}

export async function parseApiResponse(response: Response): Promise<ApiResult> {
  const contentType = response.headers.get("content-type") || "";
  const bodyText = await response.text();
  let parsed: unknown;
  let hasParsed = false;

  if (bodyText) {
    const shouldTryJson =
      contentType.includes("application/json") ||
      bodyText.trimStart().startsWith("{") ||
      bodyText.trimStart().startsWith("[");
    if (shouldTryJson) {
      try {
        parsed = JSON.parse(bodyText);
        hasParsed = true;
      } catch {
        hasParsed = false;
      }
    }
  }

  if (hasParsed) {
    const message = extractTextFromResult(parsed);
    const jsonPayload =
      typeof parsed === "object" || Array.isArray(parsed) ? parsed : null;

    if (response.ok) {
      return { message, json: jsonPayload };
    }

    const detail = extractServerDetail(parsed) || message;
    return {
      message: buildHttpErrorMessage(response.status, detail),
      json: jsonPayload,
    };
  }

  if (response.ok) {
    return { message: bodyText.trim(), json: null };
  }

  return {
    message: buildHttpErrorMessage(response.status, bodyText.trim()),
    json: null,
  };
}

export async function requestJson<T>(
  url: string,
  options: RequestInit,
  timeoutSeconds: number = HTTP_TIMEOUT,
): Promise<T> {
  const response = await fetchWithTimeout(url, options, timeoutSeconds);
  let result: ApiResult;
  try {
    result = await parseApiResponse(response);
  } catch (error) {
    throw new Error(normalizeThrownError(error, GENERIC_REQUEST_ERROR));
  }
  if (!response.ok) {
    throw new ApiHttpError(result.message || GENERIC_REQUEST_ERROR, response.status);
  }
  if (!result.json) {
    throw new Error("[ERROR] Service returned an invalid response. Please retry.");
  }
  return result.json as T;
}

export function buildQueryString(
  params: Record<string, string | number | readonly string[] | null | undefined>,
): string {
  const searchParams = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null) {
      continue;
    }
    for (const entry of typeof value === "object" ? value : [value]) {
      const serialized = `${entry}`.trim();
      if (serialized) {
        searchParams.append(key, serialized);
      }
    }
  }
  const queryString = searchParams.toString();
  return queryString ? `?${queryString}` : "";
}
