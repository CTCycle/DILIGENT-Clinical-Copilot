// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import type { RevisionArtifact, RevisionPipelineStep } from '../../core/models/revision-types';
import { MessageKey, t } from '../../core/i18n/i18n';

export type RevisionAuditStatusTone = 'success' | 'warning' | 'error' | 'neutral';

const ARTIFACT_LABELS: Readonly<Record<string, MessageKey>> = {
  revision_agent_context: 'sessions.revisionContext',
  revision_agent_issue_scan: 'sessions.issueScan',
  revision_agent_plan: 'sessions.revisionPlan',
  revision_agent_tool_trace: 'sessions.toolTrace',
  revision_agent_draft_report: 'sessions.generatedDraft',
  revision_agent_draft_report_repair: 'sessions.repairDraft',
  revision_agent_qa: 'sessions.qualityReview',
  revision_agent_qa_repair: 'sessions.repairQualityReview',
};

const ARTIFACT_PURPOSES: Readonly<Record<string, MessageKey>> = {
  revision_agent_context: 'sessions.contextAssembledForTheRevisionRun',
  revision_agent_issue_scan: 'sessions.initialIssuesAndToolIntentsIdentified',
  revision_agent_plan: 'sessions.planUsedToGuideTheRevision',
  revision_agent_tool_trace: 'sessions.recordedToolInteractionsUsedDuringRevision',
  revision_agent_draft_report: 'sessions.proposedReportRetainedForHumanReview',
  revision_agent_draft_report_repair: 'sessions.evidenceFocusedRepairCandidateRetainedBefore',
  revision_agent_qa: 'sessions.qualityChecksAppliedToTheGenerated',
  revision_agent_qa_repair: 'sessions.followUpQualityChecksAppliedAfter',
};

function normalizedStatus(status: string | null | undefined): string {
  return String(status ?? '').trim().toLowerCase();
}

function humanize(value: string | null | undefined, fallback: string): string {
  const normalized = String(value ?? '')
    .trim()
    .replace(/^[._-]+|[._-]+$/g, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ');
  if (!normalized) return fallback;
  return normalized.replace(/\b\w/g, (character) => character.toUpperCase());
}

function countLabel(value: unknown, singular: MessageKey, plural: MessageKey): string | null {
  if (typeof value !== 'number' || !Number.isFinite(value)) return null;
  const count = Math.max(0, Math.round(value));
  return t(count === 1 ? singular : plural, { count });
}

export function formatRevisionStepLabel(step: RevisionPipelineStep): string {
  const stepName = step.step_name.trim();
  if (stepName === 'revision_agent_issue_scan') return t('sessions.issueScan');
  if (stepName === 'revision_agent_planner') return t('sessions.revisionPlanning');
  if (stepName === 'revision_agent_editor') return t('sessions.reportEditor');
  if (stepName === 'revision_agent_qa') return t('sessions.qualityReview');
  const taskMatch = /^revision_agent_task_(\d+)$/.exec(stepName);
  if (taskMatch) return t('sessions.revisionTask', { taskMatch: taskMatch[1] });
  return humanize(stepName, t('sessions.revisionStep'));
}

export function formatRevisionFailure(steps: RevisionPipelineStep[], jobError?: string | null): string {
  const failedStep = steps.filter((step) => normalizedStatus(step.status) === 'failed').at(-1);
  const stage = failedStep
    ? t('sessions.revisionFailedDuring', { failedStep: formatRevisionStepLabel(failedStep).toLowerCase() })
    : t('sessions.revisionFailed');
  const stepError = failedStep?.error?.['message'];
  const reason = typeof stepError === 'string' && stepError.trim() ? stepError.trim() : jobError?.trim();
  const recovery = t('sessions.checkTheReviewAgentsModelSettings');
  return [stage, reason, recovery].filter(Boolean).join(' ');
}

export function formatRevisionStepMeta(step: RevisionPipelineStep): string {
  const parts: string[] = [];
  const stepIndex = Number(step.step_index);
  const stepCount = Number(step.step_count);
  if (Number.isFinite(stepIndex) && Number.isFinite(stepCount) && stepCount > 0) {
    parts.push(t('sessions.stepOf', { stepIndex: Math.max(1, Math.round(stepIndex)), stepCount: Math.round(stepCount) }));
  } else if (Number.isFinite(stepIndex)) {
    parts.push(t('sessions.step', { stepIndex: Math.max(1, Math.round(stepIndex)) }));
  }

  const attempt = Number(step.attempt_number);
  if (Number.isFinite(attempt) && attempt > 1) parts.push(t('sessions.attempt', { attempt: Math.round(attempt) }));
  const retryCount = Number(step.retry_count);
  if (Number.isFinite(retryCount) && retryCount > 0) {
    parts.push(t(retryCount === 1 ? 'sessions.retryOne' : 'sessions.retryMany', { count: Math.round(retryCount) }));
  }
  return parts.join(' · ');
}

export function formatRevisionStepSummary(step: RevisionPipelineStep): string | null {
  const summary = step.output_summary;
  if (!summary) return null;
  const parts = [
    countLabel(summary['issue_count'], 'sessions.issueOne', 'sessions.issueMany'),
    countLabel(summary['tool_intent_count'], 'sessions.toolIntentOne', 'sessions.toolIntentMany'),
    countLabel(summary['tool_call_count'], 'sessions.toolCallOne', 'sessions.toolCallMany'),
  ].filter((value): value is string => Boolean(value));
  return parts.length ? parts.join(' · ') : null;
}

export function formatRevisionArtifactLabel(artifact: RevisionArtifact): string {
  const key = artifact.artifact_key?.trim() || '';
  return ARTIFACT_LABELS[key]
    ? t(ARTIFACT_LABELS[key])
    : humanize(key || artifact.entity_name || artifact.artifact_kind, t('sessions.artifact'));
}

export function formatRevisionArtifactPurpose(artifact: RevisionArtifact): string {
  const key = artifact.artifact_key?.trim() || '';
  if (ARTIFACT_PURPOSES[key]) return t(ARTIFACT_PURPOSES[key]);
  if (artifact.entity_name?.trim()) {
    return t('sessions.for', { artifactKind: humanize(artifact.artifact_kind, t('sessions.persistedOutput')), entityName: artifact.entity_name.trim() });
  }
  return t('sessions.persistedOutputRetainedFromTheRevision');
}

export function formatRevisionArtifactMeta(artifact: RevisionArtifact): string {
  const parts: string[] = [];
  if (artifact.artifact_kind?.trim()) parts.push(humanize(artifact.artifact_kind, t('sessions.artifact')));
  if (artifact.entity_type?.trim()) parts.push(humanize(artifact.entity_type, t('sessions.entity')));
  if (artifact.schema_version?.trim()) parts.push(t('sessions.schema', { schemaVersion: artifact.schema_version.trim() }));
  return parts.join(' · ');
}

export function formatRevisionStatusLabel(status: string | null | undefined): string {
  switch (normalizedStatus(status)) {
    case 'completed':
    case 'complete':
      return t('common.completed');
    case 'running':
    case 'started':
      return t('sessions.inProgress');
    case 'pending':
    case 'queued':
      return t('common.queued');
    case 'failed':
    case 'error':
      return t('common.failed');
    case 'cancelled':
      return t('common.cancelled');
    case 'qa_failed':
      return t('sessions.qaFailed');
    case 'passed':
    case 'qa_passed':
    case 'llm_qa_passed':
      return t('sessions.passed');
    case 'requires_human_review':
      return t('sessions.humanReviewRequired');
    case 'under_review':
      return t('sessions.underReview');
    case 'derived':
      return t('sessions.derived');
    case 'pending_qa':
      return t('sessions.pendingQa');
    case '':
      return t('sessions.recorded');
    default:
      return humanize(status, t('sessions.recorded'));
  }
}

export function revisionStatusTone(status: string | null | undefined): RevisionAuditStatusTone {
  switch (normalizedStatus(status)) {
    case 'completed':
    case 'complete':
    case 'passed':
    case 'qa_passed':
    case 'llm_qa_passed':
      return 'success';
    case 'failed':
    case 'error':
    case 'qa_failed':
      return 'error';
    case 'running':
    case 'started':
    case 'pending':
    case 'queued':
    case 'cancelled':
    case 'requires_human_review':
    case 'under_review':
    case 'pending_qa':
      return 'warning';
    default:
      return 'neutral';
  }
}

/** "Name · revision N" from a revision run's `configuration.agent` provenance, or null when absent. */
export function formatRevisionAgentProvenance(configuration: Record<string, unknown> | null | undefined): string | null {
  const agent = configuration?.['agent'];
  if (agent === null || typeof agent !== 'object') return null;
  const { agent_name: name, agent_revision: revision } = agent as Record<string, unknown>;
  if (typeof name !== 'string' || !name.trim()) return null;
  return typeof revision === 'number' ? t('sessions.revision', { value: name.trim(), revision }) : name.trim();
}
