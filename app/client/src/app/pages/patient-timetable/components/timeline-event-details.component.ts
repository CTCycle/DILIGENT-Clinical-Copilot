// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, computed, input, output } from '@angular/core';

import { InspectionTimelineEvent } from '../../../core/models/inspection-types';
import {
  confidenceLabel,
  eventDateSummary,
  hasEventEvidence,
  precisionLabel,
  timingLabel,
} from '../timeline-presentation';
import { TranslatePipe } from '../../../core/i18n/translate.pipe';
import { t } from '../../../core/i18n/i18n';

@Component({
  selector: 'app-timeline-event-details',
  imports: [TranslatePipe],
  standalone: true,
  templateUrl: './timeline-event-details.component.html',
  styleUrl: './timeline-event-details.component.scss',
})
export class TimelineEventDetailsComponent {
  readonly event = input.required<InspectionTimelineEvent>();
  readonly linkedEvents = input<readonly InspectionTimelineEvent[]>([]);
  readonly linkedSelect = output<InspectionTimelineEvent>();

  readonly hasEvidence = computed(() => hasEventEvidence(this.event()));
  readonly dateSummary = computed(() => eventDateSummary(this.event()));
  readonly certaintyLabel = computed(() => {
    const event = this.event();
    const precision = precisionLabel(event.event_date);
    return event.date_certainty && event.date_certainty !== 'uncertain' && event.event_date
      ? `${precision} · ${t(event.date_certainty === 'explicit' ? 'sessions.certaintyExplicit' : 'sessions.certaintyInferred')}`
      : precision;
  });

  readonly timingLabel = timingLabel;
  readonly confidenceLabel = confidenceLabel;
}
