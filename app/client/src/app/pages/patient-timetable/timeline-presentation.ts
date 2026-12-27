// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { computed } from '@angular/core';

import { MessageKey, locale, t } from '../../core/i18n/i18n';
import {
  InspectionTimelineEvent,
  InspectionTimelineEventType,
  InspectionTimelineTimingType,
} from '../../core/models/inspection-types';
import { dayToUtcDate, normalizeTimelineDate, NormalizedTimelineDate, TimelineDatePrecision } from './timeline-date';

export type TimelineCategory = 'clinical' | 'therapy' | 'labs' | 'other';
export type TimelineViewMode = 'list' | 'horizontal';

export type TimelineEventGroup = {
  key: string;
  label: string;
  dateHint: string;
  isUnanchored: boolean;
  startDay: number | null;
  gapLabel: string | null;
  events: InspectionTimelineEvent[];
};

export const TIMELINE_CATEGORIES: readonly TimelineCategory[] = ['clinical', 'therapy', 'labs', 'other'];

export const TIMELINE_CATEGORY_LABELS: Record<TimelineCategory, MessageKey> = {
  clinical: 'sessions.clinical',
  therapy: 'sessions.medications',
  labs: 'sessions.laboratory',
  other: 'sessions.other',
};

const CATEGORY_BY_TYPE: Record<InspectionTimelineEventType, TimelineCategory> = {
  disease: 'clinical',
  therapy: 'therapy',
  lab: 'labs',
  other: 'other',
};

const CATEGORY_COLORS: Record<TimelineCategory, string> = {
  clinical: 'var(--color-chart-disease)',
  therapy: 'var(--color-chart-therapy)',
  labs: 'var(--color-chart-lab)',
  other: 'var(--color-chart-other)',
};

const TIMING_LABELS: Record<InspectionTimelineTimingType, MessageKey> = {
  explicit_date: 'sessions.explicitDate',
  relative: 'sessions.relativeTiming',
  duration: 'sessions.duration',
  recurring: 'sessions.recurring',
  uncertain: 'sessions.uncertainTiming',
  ordering: 'sessions.relativeOrder',
};

const PRECISION_LABELS: Record<TimelineDatePrecision, MessageKey> = {
  day: 'sessions.dayPrecision',
  month: 'sessions.monthPrecision',
  year: 'sessions.yearPrecision',
};

function createFormatters(tag: string) {
  return {
    day: new Intl.DateTimeFormat(tag, { month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC' }),
    month: new Intl.DateTimeFormat(tag, { month: 'long', year: 'numeric', timeZone: 'UTC' }),
    year: new Intl.DateTimeFormat(tag, { year: 'numeric', timeZone: 'UTC' }),
  };
}

const formatters = computed(() => createFormatters(locale()));

export function eventCategory(event: InspectionTimelineEvent): TimelineCategory {
  return CATEGORY_BY_TYPE[event.event_type] ?? 'other';
}

export function eventColor(event: InspectionTimelineEvent): string {
  return CATEGORY_COLORS[eventCategory(event)];
}

export function timingLabel(value: InspectionTimelineTimingType): string {
  const label = TIMING_LABELS[value];
  return label ? t(label) : value;
}

export function confidenceLabel(value: number | null): string {
  if (typeof value !== 'number' || !Number.isFinite(value)) return t('sessions.notScored');
  if (value >= 0.9) return t('sessions.veryHigh');
  if (value >= 0.75) return t('sessions.high');
  if (value >= 0.55) return t('sessions.moderate');
  if (value >= 0.35) return t('sessions.low');
  return t('sessions.veryLow');
}

export function formatTimelineDate(value: NormalizedTimelineDate, edge: 'start' | 'end' = 'start'): string {
  const date = dayToUtcDate(edge === 'start' ? value.startDay : value.endDay);
  if (value.precision === 'day') return formatters().day.format(date);
  if (value.precision === 'month') return formatters().month.format(dayToUtcDate(value.startDay));
  return formatters().year.format(date);
}

export function formatMonth(value: Date): string {
  return formatters().month.format(value);
}

export function eventDateLabel(event: InspectionTimelineEvent): string {
  const start = normalizeTimelineDate(event.event_date);
  if (!start) return t('sessions.dateNotReported');
  const end = normalizeTimelineDate(event.event_date_end ?? null);
  const label = formatTimelineDate(start);
  return end && end.startDay > start.startDay ? `${label} – ${formatTimelineDate(end, 'end')}` : label;
}

export function eventDateSummary(event: InspectionTimelineEvent): string {
  const start = normalizeTimelineDate(event.event_date);
  const extracted = event.extracted_timing_text || event.relative_time;
  if (!start) return extracted ? t('sessions.noCanonicalDate', { extracted }) : t('sessions.noCanonicalDateReported');
  let summary = eventDateLabel(event);
  if (start.precision !== 'day') {
    summary += ` · ${t(start.precision === 'month' ? 'sessions.monthLevelDate' : 'sessions.yearLevelDate')}`;
  }
  return extracted && extracted !== event.event_date ? `${summary} · ${extracted}` : summary;
}

export function precisionLabel(value: string | null): string {
  const precision = normalizeTimelineDate(value)?.precision;
  return precision ? t(PRECISION_LABELS[precision]) : t('sessions.notReported');
}

export function isEventUncertain(event: InspectionTimelineEvent): boolean {
  return event.date_certainty === 'uncertain'
    || event.timing_type === 'uncertain'
    || event.timing_type === 'ordering'
    || !normalizeTimelineDate(event.event_date);
}

export function isDateInferred(event: InspectionTimelineEvent): boolean {
  return event.date_certainty === 'inferred' && Boolean(normalizeTimelineDate(event.event_date));
}

export function hasEventEvidence(event: InspectionTimelineEvent | null): boolean {
  return Boolean(event?.source_evidence?.trim());
}
