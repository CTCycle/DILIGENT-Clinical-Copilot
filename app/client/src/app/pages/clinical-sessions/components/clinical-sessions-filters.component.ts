// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, ElementRef, HostListener, computed, inject, output, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import {
  LucideCalendar,
  LucideChevronDown,
  LucideRefreshCw,
  LucideSearch,
  LucideX,
} from '@lucide/angular';

import {
  InspectionSessionDateField,
  InspectionSessionSort,
  InspectionSessionStatus,
} from '../../../core/models/inspection-types';
import { SESSION_STATUSES, sessionStatusLabel } from '../../../core/utils/session-status';
import { CACHE_WINDOW_DAYS, SessionDatePreset } from '../clinical-session-filters';
import { ClinicalSessionsStore } from '../clinical-sessions-store';
import { TranslatePipe } from '../../../core/i18n/translate.pipe';
import { MessageKey, t } from '../../../core/i18n/i18n';

type Panel = 'status' | 'date';

const DATE_PRESETS: ReadonlyArray<{ value: SessionDatePreset; label: MessageKey }> = [
  { value: 'any', label: 'sessions.anyDate' },
  { value: 'today', label: 'sessions.today' },
  { value: 'last7', label: 'sessions.last7Days' },
  { value: 'last30', label: 'sessions.last30Days' },
  { value: 'custom', label: 'sessions.customRange' },
];

const DATE_FIELDS: ReadonlyArray<{ value: InspectionSessionDateField; label: MessageKey }> = [
  { value: 'created', label: 'sessions.created2' },
  { value: 'updated', label: 'sessions.updated2' },
  { value: 'visit', label: 'sessions.visitDate' },
];

@Component({
  selector: 'app-clinical-sessions-filters',
  standalone: true,
  imports: [FormsModule, LucideCalendar, LucideChevronDown, LucideRefreshCw, LucideSearch, LucideX, TranslatePipe],
  templateUrl: './clinical-sessions-filters.component.html',
  styleUrl: './clinical-sessions-filters.component.scss',
})
export class ClinicalSessionsFiltersComponent {
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  readonly store = inject(ClinicalSessionsStore);
  readonly refresh = output<void>();

  readonly statusOptions = SESSION_STATUSES;
  readonly statusLabel = sessionStatusLabel;
  readonly datePresets = DATE_PRESETS;
  readonly dateFields = DATE_FIELDS;
  readonly cacheDays = CACHE_WINDOW_DAYS;
  readonly sortOptions: ReadonlyArray<{ value: InspectionSessionSort; label: MessageKey }> = [
    { value: 'updated_desc', label: 'sessions.recentlyUpdated' },
    { value: 'created_desc', label: 'sessions.newestFirst' },
    { value: 'created_asc', label: 'sessions.oldestFirst' },
  ];
  readonly openPanel = signal<Panel | null>(null);

  readonly filters = this.store.filters;
  readonly statusSummary = computed(() => {
    const count = this.filters().statuses.length;
    return count ? t('sessions.status', { count }) : t('common.status');
  });
  readonly hasChips = computed(() => (
    this.filters().statuses.length > 0 || this.filters().date.preset !== 'any'
  ));
  readonly dateChipLabel = computed(() => {
    const { field, preset, from, to } = this.filters().date;
    const fieldKey = DATE_FIELDS.find((option) => option.value === field)?.label;
    const presetKey = DATE_PRESETS.find((option) => option.value === preset)?.label;
    const range = preset === 'custom'
      ? `${from || '…'} – ${to || '…'}`
      : presetKey ? t(presetKey) : '';
    return `${fieldKey ? t(fieldKey) : ''}: ${range}`;
  });

  @HostListener('document:click', ['$event'])
  onDocumentClick(event: Event): void {
    if (this.openPanel() && !this.host.nativeElement.contains(event.target as Node)) {
      this.openPanel.set(null);
    }
  }

  @HostListener('keydown.escape')
  onEscape(): void {
    this.openPanel.set(null);
  }

  togglePanel(panel: Panel): void {
    this.openPanel.update((current) => (current === panel ? null : panel));
  }

  isStatusSelected(status: InspectionSessionStatus): boolean {
    return this.filters().statuses.includes(status);
  }

  /** Statuses combine with OR; toggling one never affects the others. */
  toggleStatus(status: InspectionSessionStatus): void {
    const current = this.filters().statuses;
    const next = current.includes(status)
      ? current.filter((value) => value !== status)
      : SESSION_STATUSES.filter((value) => value === status || current.includes(value));
    this.store.setFilters({ statuses: next });
  }

  clearStatuses(): void {
    this.store.setFilters({ statuses: [] });
  }

  setQuery(query: string): void {
    this.store.setFilters({ query });
  }

  setSort(sort: InspectionSessionSort): void {
    this.store.setFilters({ sort });
  }

  setDatePreset(preset: SessionDatePreset): void {
    this.store.setFilters({ date: { ...this.filters().date, preset } });
  }

  setDateField(field: InspectionSessionDateField): void {
    this.store.setFilters({ date: { ...this.filters().date, field } });
  }

  setCustomDate(bound: 'from' | 'to', value: string): void {
    this.store.setFilters({ date: { ...this.filters().date, preset: 'custom', [bound]: value } });
  }

  clearDate(): void {
    this.store.setFilters({ date: { ...this.filters().date, preset: 'any', from: '', to: '' } });
  }
}
