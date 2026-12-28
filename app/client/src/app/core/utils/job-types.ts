// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import type { JobSummary } from '../services/jobs-api';
import type { NotificationTone } from '../services/notification.service';
import { MessageKey, t } from '../i18n/i18n';

const JOB_TYPE_INFO: Record<string, { name: MessageKey; kind: MessageKey }> = {
  clinical: { name: 'core.clinicalAnalysis', kind: 'core.analysis' },
  ollama_pull: { name: 'core.modelDownload', kind: 'core.download' },
  rxnav_update: { name: 'core.rxnavCatalogUpdate', kind: 'core.knowledgeUpdate' },
  livertox_update: { name: 'core.livertoxUpdate', kind: 'core.knowledgeUpdate' },
  terminology_update: { name: 'core.terminologyUpdate', kind: 'core.knowledgeUpdate' },
  dilirank_update: { name: 'core.dilirankUpdate', kind: 'core.knowledgeUpdate' },
  structured_sources_update: { name: 'core.structuredSourcesUpdate', kind: 'core.knowledgeUpdate' },
  rag_update: { name: 'core.ragEmbeddingsUpdate', kind: 'core.indexing' },
  session_timeline: { name: 'core.patientTimeline', kind: 'common.timeline' },
  session_revision: { name: 'core.reportRevision', kind: 'common.revision' },
};

export function jobName(jobType: string): string {
  const info = JOB_TYPE_INFO[jobType];
  return info ? t(info.name) : jobType;
}

export function jobKind(jobType: string): string {
  return t(JOB_TYPE_INFO[jobType]?.kind ?? 'core.job');
}

/** The application-wide message for a job that reached its final state. */
export function describeSettledJob(job: JobSummary): { message: string; tone: NotificationTone } {
  const name = jobName(job.job_type);
  if (job.status === 'completed') {
    const warning = job.result?.['warning'];
    return typeof warning === 'string' && warning
      ? { message: warning, tone: 'info' }
      : { message: t('core.completed', { value: name }), tone: 'success' };
  }
  if (job.status === 'cancelled') return { message: t('core.cancelled', { value: name }), tone: 'info' };
  if (job.status === 'interrupted') {
    return { message: t('core.wasInterruptedBeforeItFinished', { value: name }), tone: 'error' };
  }
  const reason = job.error?.trim();
  return { message: reason ? t('core.failed', { value: name, reason }) : t('core.failed2', { value: name }), tone: 'error' };
}
