// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, computed, input } from '@angular/core';

import { ClinicalSessionError, ClinicalSessionStatus } from '../../core/models/types';
import { ANALYSIS_PHASES, resolvePhaseIndex } from '../../core/utils/analysis-phases';
import { isActiveSessionStatus, isInterruptedSession, sessionStatusTone } from '../../core/utils/session-status';
import { t } from '../../core/i18n/i18n';

const BACKEND_STEP_PREFIX = /^Step\s+\d+\s*(?:\/|of)\s*\d+\s*:\s*/i;

/** Compact lifecycle indicator: a spinner only while the session is queued or running. */
@Component({
  selector: 'app-report-activity',
  templateUrl: './report-activity.component.html',
  styleUrl: './report-activity.component.scss',
})
export class ReportActivityComponent {
  readonly status = input.required<ClinicalSessionStatus>();
  readonly error = input<ClinicalSessionError | null>(null);
  readonly stage = input<string | null>(null);
  readonly message = input<string | null>(null);
  readonly queuePosition = input<number | null>(null);
  readonly stopRequested = input(false);

  readonly active = computed(() => isActiveSessionStatus(this.status()));
  readonly tone = computed(() => (isInterruptedSession(this.status(), this.error()) ? 'warning' : sessionStatusTone(this.status())));
  readonly label = computed(() => {
    const status = this.status();
    if (status === 'queued') {
      const position = this.queuePosition();
      return position === null ? t('shared.waitingForCapacity') : t('shared.waitingForCapacityPosition', { position });
    }
    if (status === 'running') {
      if (this.stopRequested()) return t('shared.stoppingAfterTheCurrentStep');
      const index = resolvePhaseIndex(this.stage());
      return index === null ? t('shared.startingAnalysis') : t(ANALYSIS_PHASES[index]);
    }
    if (isInterruptedSession(status, this.error())) return t('shared.analysisInterrupted');
    switch (status) {
      case 'completed':
        return t('shared.analysisCompleted');
      case 'failed':
        return t('shared.analysisFailed');
      case 'cancelled':
        return t('shared.analysisCancelled');
      default:
        return t('shared.draftNotAnalysedYet');
    }
  });
  readonly detail = computed(() => {
    const status = this.status();
    if (status === 'running') {
      return this.message()?.replace(BACKEND_STEP_PREFIX, '').trim() || null;
    }
    if (status === 'failed') return this.error()?.message ?? null;
    if (status === 'queued') return t('shared.startsAutomaticallyYouCanLeaveThis');
    if (status === 'cancelled') return t('shared.stoppedBeforeItFinished');
    return null;
  });
}
