// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { DecimalPipe, NgTemplateOutlet } from '@angular/common';
import { Component, ElementRef, HostListener, OnDestroy, effect, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';

import { JobMonitorService, isActiveJob } from '../../core/services/job-monitor.service';
import { JobSummary, TrackedJobStatus } from '../../core/services/jobs-api';
import { MessageKey, locale, t } from '../../core/i18n/i18n';
import { NotificationService } from '../../core/services/notification.service';
import { jobKind, jobName } from '../../core/utils/job-types';
import { TranslatePipe } from '../../core/i18n/translate.pipe';

const STATUS_LABEL: Record<TrackedJobStatus, MessageKey> = {
  pending: 'common.queued',
  running: 'common.running',
  completed: 'common.completed',
  failed: 'common.failed',
  cancelled: 'common.cancelled',
  interrupted: 'common.interrupted',
};

@Component({
  selector: 'app-jobs-monitor',
  standalone: true,
  imports: [DecimalPipe, NgTemplateOutlet, RouterLink, TranslatePipe],
  templateUrl: './jobs-monitor.component.html',
  styleUrl: './jobs-monitor.component.scss',
})
export class JobsMonitorComponent implements OnDestroy {
  readonly locale = locale;
  readonly monitor = inject(JobMonitorService);
  private readonly notifications = inject(NotificationService);
  private readonly host = inject(ElementRef<HTMLElement>);

  readonly open = signal(false);
  readonly now = signal(Date.now());
  readonly cancelling = signal<ReadonlySet<string>>(new Set());
  private ticker: ReturnType<typeof setInterval> | null = null;

  constructor() {
    this.monitor.start();
    effect(() => {
      const shouldTick = this.open() && this.monitor.activeJobs().length > 0;
      if (shouldTick && this.ticker === null) {
        this.ticker = setInterval(() => this.now.set(Date.now()), 1000);
      } else if (!shouldTick) {
        this.clearTicker();
      }
    });
  }

  ngOnDestroy(): void {
    this.clearTicker();
  }

  toggle(): void {
    const next = !this.open();
    this.open.set(next);
    this.monitor.setPanelOpen(next);
    if (next) this.now.set(Date.now());
  }

  badge(): string {
    const count = this.monitor.activeJobs().length;
    return count > 9 ? '9+' : String(count);
  }

  name(job: JobSummary): string {
    return jobName(job.job_type);
  }

  reportLink(job: JobSummary): Array<string | number> | null {
    return job.job_type === 'clinical' && job.session_id !== null ? ['/report', job.session_id] : null;
  }

  kind(job: JobSummary): string {
    return jobKind(job.job_type);
  }

  statusLabel(job: JobSummary): string {
    return job.stop_requested && job.status === 'running' ? t('shared.stopping') : t(STATUS_LABEL[job.status]);
  }

  detail(job: JobSummary): string {
    if (job.status === 'failed' || job.status === 'interrupted') return job.error ?? t('shared.theJobFailed');
    return job.message ?? job.phase ?? '';
  }

  isActive(job: JobSummary): boolean {
    return isActiveJob(job);
  }

  timing(job: JobSummary): string {
    const startMs = job.started_at * 1000;
    if (this.isActive(job)) {
      return t('shared.elapsed', { duration: this.duration(Math.max(0, this.now() - startMs)) });
    }
    const finishedMs = (job.finished_at ?? job.started_at) * 1000;
    const time = new Intl.DateTimeFormat(locale(), { hour: '2-digit', minute: '2-digit' }).format(finishedMs);
    return t('shared.finished', { duration: this.duration(Math.max(0, finishedMs - startMs)), time });
  }

  async cancel(job: JobSummary): Promise<void> {
    this.cancelling.update((ids) => new Set(ids).add(job.job_id));
    try {
      await this.monitor.cancel(job);
    } catch {
      this.notifications.notify(t('shared.couldNotCancel', { job: this.name(job).toLowerCase() }), 'error');
    } finally {
      this.cancelling.update((ids) => {
        const next = new Set(ids);
        next.delete(job.job_id);
        return next;
      });
    }
  }

  private duration(ms: number): string {
    const total = Math.floor(ms / 1000);
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const seconds = total % 60;
    if (hours > 0) return `${hours}h ${minutes}m`;
    if (minutes > 0) return `${minutes}m ${seconds}s`;
    return `${seconds}s`;
  }

  private clearTicker(): void {
    if (this.ticker !== null) {
      clearInterval(this.ticker);
      this.ticker = null;
    }
  }

  @HostListener('document:click', ['$event'])
  closeOnOutsideClick(event: MouseEvent): void {
    const target = event.target;
    if (this.open() && target instanceof Node && !this.host.nativeElement.contains(target)) {
      this.open.set(false);
      this.monitor.setPanelOpen(false);
    }
  }

  @HostListener('document:keydown.escape')
  closeOnEscape(): void {
    if (!this.open()) return;
    this.open.set(false);
    this.monitor.setPanelOpen(false);
  }
}
