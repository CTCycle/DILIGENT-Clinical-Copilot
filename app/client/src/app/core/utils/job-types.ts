// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import type { JobSummary } from '../services/jobs-api';
import type { NotificationTone } from '../services/notification.service';

const JOB_TYPE_INFO: Record<string, { name: string; kind: string }> = {
  clinical: { name: 'Clinical analysis', kind: 'Analysis' },
  ollama_pull: { name: 'Model download', kind: 'Download' },
  rxnav_update: { name: 'RxNav catalog update', kind: 'Knowledge update' },
  livertox_update: { name: 'LiverTox update', kind: 'Knowledge update' },
  terminology_update: { name: 'Terminology update', kind: 'Knowledge update' },
  dilirank_update: { name: 'DILIrank update', kind: 'Knowledge update' },
  structured_sources_update: { name: 'Structured sources update', kind: 'Knowledge update' },
  rag_update: { name: 'RAG embeddings update', kind: 'Indexing' },
  session_timeline: { name: 'Patient timeline', kind: 'Timeline' },
  session_revision: { name: 'Report revision', kind: 'Revision' },
};

export function jobName(jobType: string): string {
  return JOB_TYPE_INFO[jobType]?.name ?? jobType;
}

export function jobKind(jobType: string): string {
  return JOB_TYPE_INFO[jobType]?.kind ?? 'Job';
}

/** The application-wide message for a job that reached its final state. */
export function describeSettledJob(job: JobSummary): { message: string; tone: NotificationTone } {
  const name = jobName(job.job_type);
  if (job.status === 'completed') {
    const warning = job.result?.['warning'];
    return typeof warning === 'string' && warning
      ? { message: warning, tone: 'info' }
      : { message: `${name} completed.`, tone: 'success' };
  }
  if (job.status === 'cancelled') return { message: `${name} cancelled.`, tone: 'info' };
  if (job.status === 'interrupted') {
    return { message: `${name} was interrupted before it finished.`, tone: 'error' };
  }
  const reason = job.error?.trim();
  return { message: reason ? `${name} failed: ${reason}` : `${name} failed.`, tone: 'error' };
}
