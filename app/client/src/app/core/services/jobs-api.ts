// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { API_BASE_URL } from '../constants';
import { JobCancelResponse, JobStatus } from '../models/types';
import { requestJson } from './http-api';

const STATUS_TIMEOUT_SECONDS = 10;

/** `interrupted` is set by the client when a job vanishes before finishing. */
export type TrackedJobStatus = JobStatus | 'interrupted';

export interface JobSummary {
  job_id: string;
  job_type: string;
  session_id: number | null;
  resource_key: string | null;
  status: TrackedJobStatus;
  progress: number | null;
  phase: string | null;
  message: string | null;
  error: string | null;
  started_at: number;
  finished_at: number | null;
  stop_requested: boolean;
  cancellable: boolean;
  version: number;
  result: Record<string, unknown> | null;
}

export interface JobSummaryListResponse {
  instance_id: string;
  jobs: JobSummary[];
}

export function fetchJobs(): Promise<JobSummaryListResponse> {
  return requestJson<JobSummaryListResponse>(
    `${API_BASE_URL}/jobs`,
    { method: 'GET', headers: { 'Cache-Control': 'no-cache' } },
    STATUS_TIMEOUT_SECONDS,
  );
}

export function fetchJob(jobId: string): Promise<JobSummary> {
  return requestJson<JobSummary>(
    `${API_BASE_URL}/jobs/${encodeURIComponent(jobId)}`,
    { method: 'GET', headers: { 'Cache-Control': 'no-cache' } },
    STATUS_TIMEOUT_SECONDS,
  );
}

export function cancelJob(jobId: string): Promise<JobCancelResponse> {
  return requestJson<JobCancelResponse>(
    `${API_BASE_URL}/jobs/${encodeURIComponent(jobId)}`,
    { method: 'DELETE' },
  );
}
