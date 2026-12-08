// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, DestroyRef, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { NavigationEnd, Router, RouterOutlet } from '@angular/router';
import { filter } from 'rxjs';

import {
  AppStateService,
  PageId,
  resolvePageIdFromPath,
  resolvePathFromPage,
} from './core/state/app-state.service';
import { JobMonitorService } from './core/services/job-monitor.service';
import { JobSummary } from './core/services/jobs-api';
import { NotificationService } from './core/services/notification.service';
import { UnsavedChangesService } from './core/services/unsaved-changes.service';
import { ModelConfigStateService } from './core/state/model-config-state.service';
import { describeSettledJob } from './core/utils/job-types';
import { NavSidebarComponent } from './components/nav-sidebar/nav-sidebar.component';
import { StatusBarComponent } from './components/status-bar/status-bar.component';
import { NotificationToastComponent } from './components/notification-toast/notification-toast.component';
import { GuidedTourComponent } from './core/guidance/guided-tour.component';
import { TipsAndTricksComponent } from './core/guidance/tips-and-tricks.component';

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, NavSidebarComponent, StatusBarComponent, NotificationToastComponent, GuidedTourComponent, TipsAndTricksComponent],
  templateUrl: './app.html',
})
export class App {
  readonly stateService = inject(AppStateService);
  readonly tipsOpen = signal(false);
  private readonly jobs = inject(JobMonitorService);
  private readonly notifications = inject(NotificationService);
  private readonly modelConfig = inject(ModelConfigStateService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);

  constructor() {
    // Outcomes are announced here so they are seen from any page.
    this.jobs.settled$
      .pipe(takeUntilDestroyed(this.destroyRef))
      .subscribe((job) => this.announce(job));
    this.jobs.start();
    // The case form lives in root state, so only closing or refreshing the window can lose it.
    inject(UnsavedChangesService).track(() => this.stateService.state().diliAgent.isDirty);
    this.router.events
      .pipe(
        filter((event): event is NavigationEnd => event instanceof NavigationEnd),
        takeUntilDestroyed(this.destroyRef),
      )
      .subscribe((event) => {
        this.stateService.setActivePage(resolvePageIdFromPath(event.urlAfterRedirects));
      });
  }

  navigateToPage(pageId: PageId): void {
    const nextPath = resolvePathFromPage(pageId);
    if (window.location.pathname !== nextPath) {
      // The sidebar follows the completed navigation, so it stays put if a page asks the user to stay.
      void this.router.navigateByUrl(nextPath);
    }
  }

  private announce(job: JobSummary): void {
    const { message, tone } = describeSettledJob(job);
    this.notifications.notify(message, tone);
    if (job.job_type === 'ollama_pull' && job.status === 'completed') {
      void this.modelConfig.refreshCatalogs(['ollama']);
    }
  }

  openTips(): void {
    this.tipsOpen.set(true);
  }

}
