// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import {
  ClinicalFormState,
  ClinicalRequestPayload,
  ClinicalSessionInputWrite,
} from "./models/types";
import { t } from './i18n/i18n';

export function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

export function sanitizeField(value: string): string | null {
  const normalized = value.trim();
  return normalized.length ? normalized : null;
}

export function formatErrorMessage(message: string): string {
  const normalized = message.trim();
  if (!normalized) {
    return t('core.errorUnexpectedError');
  }
  return normalized.startsWith("[ERROR]") ? normalized : `[ERROR] ${normalized}`;
}

export function formatUnknownError(error: unknown, fallback: string): string {
  if (error instanceof Error) {
    return formatErrorMessage(error.message);
  }
  return formatErrorMessage(fallback);
}

export function normalizeVisitDateInput(value: string): string {
  const normalized = value.trim();
  if (!normalized) {
    return "";
  }

  const parts = normalized.split("-");
  if (parts.length !== 3) {
    return "";
  }

  const [yearRaw, monthRaw, dayRaw] = parts;
  const year = Number.parseInt(yearRaw, 10);
  const month = Number.parseInt(monthRaw, 10);
  const day = Number.parseInt(dayRaw, 10);
  if (
    Number.isNaN(year) ||
    Number.isNaN(month) ||
    Number.isNaN(day) ||
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31
  ) {
    return "";
  }

  const candidate = new Date(Date.UTC(year, month - 1, day));
  if (Number.isNaN(candidate.getTime())) {
    return "";
  }

  const today = new Date();
  const todayUtc = new Date(
    Date.UTC(today.getFullYear(), today.getMonth(), today.getDate()),
  );

  if (candidate > todayUtc) {
    return todayUtc.toISOString().slice(0, 10);
  }

  return `${year.toString().padStart(4, "0")}-${month
    .toString()
    .padStart(2, "0")}-${day.toString().padStart(2, "0")}`;
}

function buildVisitDatePayload(
  visitDate: string,
): { day: number; month: number; year: number } | null {
  const normalized = normalizeVisitDateInput(visitDate);
  if (!normalized) {
    return null;
  }

  const [yearRaw, monthRaw, dayRaw] = normalized.split("-");
  const year = Number.parseInt(yearRaw, 10);
  const month = Number.parseInt(monthRaw, 10);
  const day = Number.parseInt(dayRaw, 10);

  if (
    Number.isNaN(year) ||
    Number.isNaN(month) ||
    Number.isNaN(day) ||
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31
  ) {
    return null;
  }

  return { day, month, year };
}

function extractBase64Payload(dataUrl: string | null): string | null {
  if (!dataUrl) {
    return null;
  }
  const normalized = dataUrl.trim();
  if (!normalized) {
    return null;
  }
  if (normalized.startsWith("data:") && normalized.includes(",")) {
    return normalized.split(",", 2)[1]?.trim() || null;
  }
  return normalized;
}

export function buildClinicalPayload(
  form: ClinicalFormState,
  agentId: string | null,
  agentRevision: number | null,
): ClinicalRequestPayload {
  return {
    name: sanitizeField(form.patientName),
    visit_date: buildVisitDatePayload(form.visitDate),
    clinical_input: sanitizeField(form.clinicalInput),
    patient_image_base64: extractBase64Payload(form.patientImageDataUrl),
    agent_id: agentId,
    agent_revision: agentRevision,
  };
}

export function buildSessionInputPayload(form: ClinicalFormState): ClinicalSessionInputWrite {
  return {
    patient_name: form.patientName,
    visit_date: form.visitDate || null,
    clinical_input: form.clinicalInput,
    patient_image_base64: extractBase64Payload(form.patientImageDataUrl),
  };
}

/** Parses a route or query parameter into a positive integer id, or null. */
export function parsePositiveId(value: string | null): number | null {
  const parsed = Number(value);
  return value !== null && Number.isInteger(parsed) && parsed > 0 ? parsed : null;
}

/** Saves a blob through a temporary anchor; the URL is released after the click is handled. */
export function downloadBlob(blob: Blob, fileName: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}


