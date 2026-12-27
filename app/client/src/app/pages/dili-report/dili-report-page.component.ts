// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, DestroyRef, computed, effect, inject, signal, untracked } from '@angular/core';
import { toSignal } from '@angular/core/rxjs-interop';
import { ActivatedRoute, RouterLink } from '@angular/router';
import { LucideCheck, LucideCopy, LucideDownload } from '@lucide/angular';
import { map } from 'rxjs';

import { ClinicalReportViewerComponent } from '../../components/clinical-report-viewer/clinical-report-viewer.component';
import { ReportActivityComponent } from '../../components/report-activity/report-activity.component';
import { REPORT_EXPORT_FILENAME } from '../../core/constants';
import { describeEvidenceSources } from '../../core/evidence-sources';
import { ClinicalSessionDetail } from '../../core/models/inspection-types';
import { ClinicalSessionInput, ClinicalSessionState } from '../../core/models/types';
import {
  cancelClinicalSession,
  fetchClinicalSessionInput,
  fetchClinicalSessionStatus,
} from '../../core/services/clinical-session-lifecycle-api';
import { ClinicalSessionPoller, PollConnection } from '../../core/services/clinical-session-poller';
import { fetchClinicalSessionDetail } from '../../core/services/clinical-sessions-api';
import { isNotFoundError } from '../../core/services/http-api';
import { MarkdownRendererService } from '../../core/services/markdown-renderer.service';
import { downloadBlob, formatUnknownError, parsePositiveId } from '../../core/utils';
import { isActiveSessionStatus, isInterruptedSession, sessionStatusLabel, sessionStatusTone } from '../../core/utils/session-status';
import { previewReport } from '../clinical-sessions/clinical-session-preview';
import { TranslatePipe } from '../../core/i18n/translate.pipe';
import { t } from '../../core/i18n/i18n';

type CancelStep = 'idle' | 'confirming' | 'requesting';

@Component({
  selector: 'app-dili-report-page',
  imports: [RouterLink, LucideCheck, LucideCopy, LucideDownload, ClinicalReportViewerComponent, ReportActivityComponent, TranslatePipe],
  templateUrl: './dili-report-page.component.html',
  styleUrl: './dili-report-page.component.scss',
})
export class DiliReportPageComponent {
  private readonly route = inject(ActivatedRoute);
  private readonly poller = inject(ClinicalSessionPoller);
  private readonly markdownRenderer = inject(MarkdownRendererService);

  readonly sessionId = toSignal(
    this.route.paramMap.pipe(map((params) => parsePositiveId(params.get('sessionId')))),
    { initialValue: parsePositiveId(this.route.snapshot.paramMap.get('sessionId')) },
  );
  private loadGeneration = 0;
  private stopPolling: (() => void) | null = null;

  readonly state = signal<ClinicalSessionState | null>(null);
  readonly detail = signal<ClinicalSessionDetail | null>(null);
  readonly input = signal<ClinicalSessionInput | null>(null);
  readonly loadError = signal<string | null>(null);
  readonly detailError = signal<string | null>(null);
  readonly connection = signal<PollConnection>('live');
  readonly cancelStep = signal<CancelStep>('idle');
  readonly cancelError = signal<string | null>(null);
  readonly copied = signal(false);
  private copiedTimer: ReturnType<typeof setTimeout> | null = null;

  readonly status = computed(() => this.state()?.status ?? null);
  private readonly interrupted = computed(() => {
    const state = this.state();
    return state !== null && isInterruptedSession(state.status, state.error);
  });
  readonly statusLabel = computed(() => {
    const status = this.status();
    if (!status) return '';
    return this.interrupted() ? t('common.interrupted') : sessionStatusLabel(status);
  });
  readonly statusTone = computed(() => {
    const status = this.status();
    if (!status) return 'neutral';
    return this.interrupted() ? 'warning' : sessionStatusTone(status);
  });
  readonly isActive = computed(() => {
    const status = this.status();
    return status !== null && isActiveSessionStatus(status);
  });
  readonly stopRequested = computed(() => this.isActive() && Boolean(this.state()?.stop_requested));
  readonly title = computed(() => {
    const name = (this.state()?.patient_name ?? this.detail()?.patient_name)?.trim();
    return name || t('dili.session2', { sessionId: this.sessionId() });
  });
  readonly visitDate = computed(() => this.state()?.visit_date ?? this.detail()?.visit_date ?? null);
  readonly reportMarkdown = computed(() => {
    const detail = this.detail();
    return detail && this.state()?.has_report ? previewReport(detail) : '';
  });
  readonly evidenceSources = computed(() => {
    const detail = this.detail();
    // Attribution comes from the executed run, never from user-editable metadata.
    const runtime = detail?.result_payload['runtime_settings'];
    const sources = runtime && typeof runtime === 'object' && !Array.isArray(runtime)
      ? (runtime as Record<string, unknown>)['evidence_sources']
      : detail?.metadata['evidence_sources'];
    return Array.isArray(sources)
      ? describeEvidenceSources(sources.filter((item): item is string => typeof item === 'string'))
      : null;
  });
  readonly models = computed(() => {
    const detail = this.detail();
    if (!detail) return [];
    return [
      { role: t('dili.textExtraction'), name: detail.text_extraction_model },
      { role: t('dili.clinical'), name: detail.clinical_model },
    ].filter((model) => model.name);
  });

  constructor() {
    effect(() => {
      const sessionId = this.sessionId();
      untracked(() => this.open(sessionId));
    });
    inject(DestroyRef).onDestroy(() => {
      this.loadGeneration += 1;
      this.stopPolling?.();
    });
  }

  requestCancel(): void {
    this.cancelError.set(null);
    this.cancelStep.set('confirming');
  }

  dismissCancel(): void {
    this.cancelStep.set('idle');
  }

  async confirmCancel(): Promise<void> {
    const sessionId = this.sessionId();
    if (sessionId === null || this.cancelStep() === 'requesting') return;
    const generation = this.loadGeneration;
    this.cancelStep.set('requesting');
    this.cancelError.set(null);
    try {
      const next = await cancelClinicalSession(sessionId);
      this.applyState(next, generation);
    } catch (error) {
      if (generation !== this.loadGeneration) return;
      this.cancelError.set(formatUnknownError(error, t('dili.cancellationCouldNotBeRequested')));
      // A 409 means the session already finished; pick up its real state.
      try {
        this.applyState(await fetchClinicalSessionStatus(sessionId), generation);
      } catch {
        // Keep the cancellation error; polling continues.
      }
    } finally {
      if (generation === this.loadGeneration) this.cancelStep.set('idle');
    }
  }

  async copyReport(): Promise<void> {
    const rendered = this.markdownRenderer.render(this.reportMarkdown());
    if (!rendered.text || !navigator.clipboard) return;
    const clipboardItemCtor = (globalThis as { ClipboardItem?: typeof ClipboardItem }).ClipboardItem;
    if (clipboardItemCtor) {
      await navigator.clipboard.write([
        new clipboardItemCtor({
          'text/html': new Blob([rendered.html], { type: 'text/html' }),
          'text/plain': new Blob([rendered.text], { type: 'text/plain' }),
        }),
      ]);
    } else {
      await navigator.clipboard.writeText(rendered.text);
    }
    this.copied.set(true);
    if (this.copiedTimer) clearTimeout(this.copiedTimer);
    this.copiedTimer = setTimeout(() => this.copied.set(false), 2000);
  }

  downloadReport(): void {
    const markdown = this.reportMarkdown();
    if (!markdown) return;
    downloadBlob(new Blob([markdown], { type: 'text/markdown' }), REPORT_EXPORT_FILENAME);
  }

  /** Restarts status polling after it paused, keeping the last snapshot on screen. */
  reconnect(): void {
    const sessionId = this.sessionId();
    if (sessionId === null) return;
    this.stopPolling?.();
    this.startPolling(sessionId, this.loadGeneration);
  }

  private open(sessionId: number | null): void {
    const generation = ++this.loadGeneration;
    this.stopPolling?.();
    this.stopPolling = null;
    this.connection.set('live');
    this.state.set(null);
    this.detail.set(null);
    this.input.set(null);
    this.loadError.set(null);
    this.detailError.set(null);
    this.cancelStep.set('idle');
    this.cancelError.set(null);
    if (sessionId === null) {
      this.loadError.set(t('dili.invalidSessionId'));
      return;
    }
    this.startPolling(sessionId, generation);
    void this.loadInput(sessionId, generation);
  }

  private startPolling(sessionId: number, generation: number): void {
    this.connection.set('live');
    this.stopPolling = this.poller.watch(
      sessionId,
      (next) => this.applyState(next, generation),
      (error) => {
        if (generation !== this.loadGeneration) return;
        // A 404 ends the poll: the session is gone, so its snapshot is dropped.
        if (isNotFoundError(error)) this.state.set(null);
        if (this.state() === null) {
          this.loadError.set(formatUnknownError(error, t('dili.failedToLoadTheSession')));
        }
      },
      (connection) => {
        if (generation === this.loadGeneration) this.connection.set(connection);
      },
    );
  }

  private applyState(next: ClinicalSessionState, generation: number): void {
    if (generation !== this.loadGeneration) return;
    const previous = this.state();
    if (previous && next.version < previous.version) return;
    this.state.set(next);
    this.loadError.set(null);
    const settled = !isActiveSessionStatus(next.status);
    const changed = !previous || previous.status !== next.status || previous.has_report !== next.has_report;
    if (settled && changed && next.status !== 'draft') {
      void this.loadDetail(next.session_id, generation);
    }
  }

  private async loadDetail(sessionId: number, generation: number): Promise<void> {
    this.detailError.set(null);
    try {
      const detail = await fetchClinicalSessionDetail(sessionId);
      if (generation === this.loadGeneration) this.detail.set(detail);
    } catch (error) {
      if (generation === this.loadGeneration) {
        this.detailError.set(formatUnknownError(error, t('dili.failedToLoadTheReport')));
      }
    }
  }

  private async loadInput(sessionId: number, generation: number): Promise<void> {
    try {
      const input = await fetchClinicalSessionInput(sessionId);
      if (generation === this.loadGeneration) this.input.set(input);
    } catch {
      // The input section is supplementary; the report remains usable without it.
    }
  }
}
