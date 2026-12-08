// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { API_BASE_URL } from "../constants";
import {
  InspectionDiliRankUpdateRequest,
  InspectionLiverToxOverrideRequest,
  InspectionRagUpdateRequest,
  InspectionRxNavOverrideRequest,
  InspectionStructuredSourcesUpdateRequest,
  InspectionTerminologyOverrideRequest,
  InspectionUpdateConfigResponse,
} from "../models/inspection-types";
import { JobStartResponse } from "../models/types";
import { requestJson } from "./http-api";

export async function fetchInspectionRxNavUpdateConfig(): Promise<InspectionUpdateConfigResponse> {
  return requestJson<InspectionUpdateConfigResponse>(
    `${API_BASE_URL}/inspection/rxnav/update-config`,
    { method: "GET" },
  );
}

export async function startInspectionRxNavUpdateJob(
  payload: InspectionRxNavOverrideRequest = {},
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(`${API_BASE_URL}/inspection/rxnav/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchInspectionLiverToxUpdateConfig(): Promise<InspectionUpdateConfigResponse> {
  return requestJson<InspectionUpdateConfigResponse>(
    `${API_BASE_URL}/inspection/livertox/update-config`,
    { method: "GET" },
  );
}

export async function startInspectionLiverToxUpdateJob(
  payload: InspectionLiverToxOverrideRequest = {},
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(`${API_BASE_URL}/inspection/livertox/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchInspectionTerminologyUpdateConfig(): Promise<InspectionUpdateConfigResponse> {
  return requestJson<InspectionUpdateConfigResponse>(
    `${API_BASE_URL}/inspection/terminology/update-config`,
    { method: "GET" },
  );
}

export async function startInspectionTerminologyUpdateJob(
  payload: InspectionTerminologyOverrideRequest = {},
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(`${API_BASE_URL}/inspection/terminology/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function startInspectionStructuredSourcesUpdateJob(
  payload: InspectionStructuredSourcesUpdateRequest,
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(
    `${API_BASE_URL}/inspection/structured-sources/jobs`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

export async function fetchInspectionDiliRankUpdateConfig(): Promise<InspectionUpdateConfigResponse> {
  return requestJson<InspectionUpdateConfigResponse>(
    `${API_BASE_URL}/inspection/dilirank/update-config`,
    { method: "GET" },
  );
}

export async function startInspectionDiliRankUpdateJob(
  payload: InspectionDiliRankUpdateRequest = {},
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(`${API_BASE_URL}/inspection/dilirank/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export async function fetchInspectionRagUpdateConfig(): Promise<InspectionUpdateConfigResponse> {
  return requestJson<InspectionUpdateConfigResponse>(
    `${API_BASE_URL}/inspection/rag/update-config`,
    { method: "GET" },
  );
}

export async function startInspectionRagUpdateJob(
  payload: InspectionRagUpdateRequest = {},
): Promise<JobStartResponse> {
  return requestJson<JobStartResponse>(`${API_BASE_URL}/inspection/rag/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
