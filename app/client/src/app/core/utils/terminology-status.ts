// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { TerminologyResolutionStatus } from '../models/inspection-types';
import { MessageKey, t } from '../i18n/i18n';

export type TerminologyStatusTone = 'is-successful' | 'is-warning' | 'is-failed' | 'is-info' | 'is-neutral';

const STATUS_LABELS: Record<TerminologyResolutionStatus, MessageKey> = {
  verified: 'core.verified',
  probable: 'core.probableReview',
  ambiguous: 'core.ambiguous',
  unresolved: 'core.unresolved',
};

const STATUS_TONES: Record<TerminologyResolutionStatus, TerminologyStatusTone> = {
  verified: 'is-successful',
  probable: 'is-warning',
  ambiguous: 'is-warning',
  unresolved: 'is-failed',
};

function isTerminologyStatus(value: unknown): value is TerminologyResolutionStatus {
  return typeof value === 'string' && value in STATUS_LABELS;
}

export function terminologyStatusLabel(status: unknown): string {
  return isTerminologyStatus(status) ? t(STATUS_LABELS[status]) : t('core.notResolved');
}

export function terminologyStatusTone(status: unknown): TerminologyStatusTone {
  return isTerminologyStatus(status) ? STATUS_TONES[status] : 'is-neutral';
}

const RUN_STATUS_TONES: Record<string, TerminologyStatusTone> = {
  completed: 'is-successful',
  updated: 'is-successful',
  skipped: 'is-neutral',
  running: 'is-info',
  updating: 'is-info',
  partial: 'is-warning',
  warning: 'is-warning',
  failed: 'is-failed',
};

export function terminologyRunStatusTone(status: unknown): TerminologyStatusTone {
  return typeof status === 'string' ? (RUN_STATUS_TONES[status] ?? 'is-neutral') : 'is-neutral';
}
