// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, ElementRef, EventEmitter, Output, QueryList, ViewChildren, inject } from '@angular/core';

import { LucideCircleHelp } from '@lucide/angular';

import { AppStateService, PageId } from '../../core/state/app-state.service';
import { JobsMonitorComponent } from '../jobs-monitor/jobs-monitor.component';
import { NotificationCenterComponent } from '../notification-center/notification-center.component';
import { TranslatePipe } from '../../core/i18n/translate.pipe';
import { MessageKey, language, setLanguage, t } from '../../core/i18n/i18n';

@Component({
  selector: 'app-nav-sidebar',
  imports: [JobsMonitorComponent, NotificationCenterComponent, LucideCircleHelp, TranslatePipe],
  templateUrl: './nav-sidebar.component.html',
  styleUrl: './nav-sidebar.component.scss',
})
export class NavSidebarComponent {
  @Output() navigate = new EventEmitter<PageId>();
  @Output() helpRequested = new EventEmitter<void>();

  readonly stateService = inject(AppStateService);
  readonly language = language;

  @ViewChildren('navTab') private readonly navTabs!: QueryList<ElementRef<HTMLButtonElement>>;

  readonly navItems: Array<{ pageId: PageId; label: MessageKey }> = [
    { pageId: 'dili-agent', label: 'nav.diliAgent' },
    { pageId: 'clinical-sessions', label: 'nav.clinicalSessions' },
    { pageId: 'agents', label: 'nav.agents' },
    { pageId: 'data-inspection', label: 'nav.knowledge' },
    { pageId: 'settings', label: 'nav.settings' },
  ];

  onNavigate(pageId: PageId): void {
    this.navigate.emit(pageId);
  }

  openHelp(): void {
    this.helpRequested.emit();
  }

  onNavTabKeydown(event: KeyboardEvent, pageId: PageId): void {
    const index = this.navItems.findIndex((item) => item.pageId === pageId);
    if (index < 0) {
      return;
    }

    let nextIndex: number | null = null;
    switch (event.key) {
      case 'ArrowRight':
      case 'ArrowDown':
        nextIndex = (index + 1) % this.navItems.length;
        break;
      case 'ArrowLeft':
      case 'ArrowUp':
        nextIndex = (index - 1 + this.navItems.length) % this.navItems.length;
        break;
      case 'Home':
        nextIndex = 0;
        break;
      case 'End':
        nextIndex = this.navItems.length - 1;
        break;
      default:
        break;
    }

    if (nextIndex === null) {
      return;
    }
    event.preventDefault();
    this.onNavigate(this.navItems[nextIndex].pageId);
    queueMicrotask(() => this.navTabs.get(nextIndex)?.nativeElement.focus());
  }

  toggleLanguage(): void {
    setLanguage(language() === 'en' ? 'it' : 'en');
  }

  toggleTheme(): void {
    this.stateService.toggleTheme();
  }

  get isDarkTheme(): boolean {
    return this.stateService.state().theme === 'dark';
  }

  get themeAriaLabel(): string {
    return this.isDarkTheme ? t('nav.switchToLightTheme') : t('nav.switchToDarkTheme');
  }
}
