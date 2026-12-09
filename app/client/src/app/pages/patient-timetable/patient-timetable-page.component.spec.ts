// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ActivatedRoute, Router, convertToParamMap, provideRouter } from '@angular/router';
import { BehaviorSubject } from 'rxjs';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  InspectionSessionTimeline,
  InspectionSessionTimelinePreview,
  InspectionTimelineEvent,
} from '../../core/models/inspection-types';
import { JobMonitorService } from '../../core/services/job-monitor.service';
import { makeAgent, makeAgentConfig, withDisabled } from '../../core/testing/agent-fixtures';
import { deferred, jsonResponse } from '../../core/testing/clinical-session-fixtures';
import { PatientTimetablePageComponent } from './patient-timetable-page.component';
import { formatDayGap } from './timeline-date';
import { eventDateSummary, precisionLabel } from './timeline-presentation';

function timelinePreview(
  sessionId: number,
  timelineId: number,
  isStale: boolean,
): InspectionSessionTimelinePreview {
  return {
    timeline_id: timelineId,
    session_id: sessionId,
    generated_at: '2026-09-17T09:00:00Z',
    is_stale: isStale,
    event_count: 0,
    start_date: null,
    end_date: null,
    source_evidence_event_count: 0,
    missing_evidence_event_count: 0,
    uncertain_event_count: 0,
    undated_event_count: 0,
  };
}

describe('PatientTimetablePageComponent', () => {
  let fixture: ComponentFixture<PatientTimetablePageComponent>;
  let component: PatientTimetablePageComponent;
  let routeParams: BehaviorSubject<ReturnType<typeof convertToParamMap>>;
  const navigateTo = (sessionId: number, timelineId: number): void =>
    routeParams.next(convertToParamMap({ sessionId: String(sessionId), timelineId: String(timelineId) }));

  beforeEach(async () => {
    routeParams = new BehaviorSubject(convertToParamMap({ sessionId: '12' }));
    await TestBed.configureTestingModule({
      imports: [PatientTimetablePageComponent],
      providers: [
        provideRouter([]),
        {
          provide: ActivatedRoute,
          useValue: { paramMap: routeParams },
        },
      ],
    }).compileComponents();
    // jsdom does not implement scrolling; selection scrolls the chosen event into view.
    Element.prototype.scrollIntoView = vi.fn();
    fixture = TestBed.createComponent(PatientTimetablePageComponent);
    component = fixture.componentInstance;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fixture.destroy();
  });

  it.each<{
    name: string;
    timeline: Partial<InspectionSessionTimeline>;
    label?: string;
    note?: string;
    noteContains?: string;
  }>([
    {
      name: 'describes cloud-generated timelines correctly',
      timeline: {
        generation_status: 'llm_generated',
        generation_note: null,
        source_model: 'gpt-4.1-mini',
        model_provider: 'openai',
      },
      note: 'Generated with the configured cloud timeline extraction model.',
    },
    {
      name: 'surfaces the classified reason for a fallback timeline',
      timeline: {
        generation_status: 'fallback',
        generation_note: 'The provider could not be reached. Retry after restoring network access.',
        generation_error_code: 'network_unavailable',
      },
      label: 'Provider network unavailable',
      noteContains: 'provider could not be reached',
    },
    ...([
      ['timeout', 'Provider timeout'],
      ['authentication', 'Provider authentication rejected'],
      ['rate_limited', 'Provider rate limit reached'],
    ] as const).map(([generation_error_code, label]) => ({
      name: `labels the ${generation_error_code} fallback reason`,
      timeline: {
        generation_status: 'fallback' as const,
        generation_note: 'Controlled provider failure for timeline recovery QA.',
        generation_error_code,
      },
      label,
    })),
  ])('$name', ({ timeline, label, note, noteContains }) => {
    component.timeline.set({
      timeline_id: 12,
      session_id: 12,
      generated_at: '2026-07-09T08:00:00Z',
      source_model: 'deepseek-v4-flash',
      source_kind: 'cloud',
      model_provider: 'opencode_go',
      events: [],
      ...timeline,
    });

    if (label) expect(component.generationErrorLabel()).toBe(label);
    if (note) expect(component.generationNote()).toBe(note);
    if (noteContains) expect(component.generationNote()).toContain(noteContains);
  });

  function timelineEvent(overrides: Partial<InspectionTimelineEvent> & Pick<InspectionTimelineEvent, 'event_id'>): InspectionTimelineEvent {
    return {
      title: overrides.event_id,
      description: null,
      event_type: 'other',
      timing_type: 'explicit_date',
      event_date: null,
      relative_time: null,
      extracted_timing_text: null,
      source_evidence: 'source',
      linked_patient_event_ids: [],
      source: null,
      confidence: null,
      confidence_rationale: null,
      sort_order: 0,
      ...overrides,
    };
  }

  function setEvents(events: InspectionTimelineEvent[]): void {
    component.timeline.set({
      timeline_id: 9,
      session_id: 12,
      generated_at: '2026-07-09T08:00:00Z',
      events,
    });
  }

  it('renders a warning when source evidence is missing', () => {
    setEvents([
      timelineEvent({ event_id: 'event-1', title: 'Therapy started', event_type: 'therapy', timing_type: 'uncertain', source_evidence: null }),
    ]);
    component.expandAll();
    fixture.detectChanges();

    const sourceEvidence = (fixture.nativeElement as HTMLElement).querySelector<HTMLElement>('.source-evidence');

    expect(sourceEvidence?.classList.contains('is-warning')).toBe(true);
    expect(sourceEvidence?.textContent).toContain(
      'Missing source evidence. Do not treat this event as clinically grounded chronology.',
    );
  });

  it('keeps events collapsed and the undated group closed until expanded on demand', () => {
    setEvents([
      timelineEvent({ event_id: 'dated', event_date: '2025-02-03', description: 'Dated detail' }),
      timelineEvent({ event_id: 'undated', timing_type: 'uncertain' }),
    ]);
    fixture.detectChanges();
    const root = fixture.nativeElement as HTMLElement;

    expect(root.querySelectorAll('.event-row').length).toBe(1);
    expect(root.querySelector('app-timeline-event-details')).toBeNull();

    root.querySelector<HTMLButtonElement>('.event-row-toggle')!.click();
    fixture.detectChanges();
    expect(root.querySelector('.event-row-toggle')?.getAttribute('aria-expanded')).toBe('true');
    expect(root.querySelector('app-timeline-event-details')?.textContent).toContain('Dated detail');

    component.expandAll();
    fixture.detectChanges();
    expect(root.querySelectorAll('.event-row').length).toBe(2);
    expect(component.allExpanded()).toBe(true);

    component.collapseAll();
    fixture.detectChanges();
    expect(root.querySelector('app-timeline-event-details')).toBeNull();
  });

  it('formats partial-date precision without browser partial-date parsing', () => {
    expect(precisionLabel('2025-02')).toBe('Month precision');
    expect(precisionLabel('2025-99')).toBe('Not reported');
    expect(eventDateSummary(timelineEvent({ event_id: 'range', event_date: '2024-12-30', event_date_end: '2025-01-03' })))
      .toBe('30 Dec 2024 – 3 Jan 2025');
    expect(eventDateSummary(timelineEvent({ event_id: 'year', event_date: '2025' }))).toBe('2025 · year-level date');
  });

  it('filters uncertain timing and hidden categories', () => {
    setEvents([
      timelineEvent({ event_id: 'therapy', event_type: 'therapy', event_date: '2025-01-01' }),
      timelineEvent({ event_id: 'uncertain', event_type: 'therapy', timing_type: 'uncertain' }),
      timelineEvent({ event_id: 'lab', event_type: 'lab', event_date: '2025-01-02' }),
    ]);

    component.toggleUncertainEvents();
    expect(component.filteredEvents().map((event) => event.event_id)).toEqual(['therapy', 'lab']);
    component.toggleCategory('therapy');
    expect(component.categorySummaries().find((category) => category.id === 'therapy')?.hidden).toBe(true);
    expect(component.filteredEvents().map((event) => event.event_id)).toEqual(['lab']);
    expect(component.visibleCategories()).toEqual(['labs']);
  });

  it('groups by date and precision, labels day gaps, and keeps undated events last', () => {
    setEvents([
      timelineEvent({ event_id: 'first', event_type: 'disease', event_date: '2025-02-03', sort_order: 0 }),
      timelineEvent({ event_id: 'second', event_type: 'lab', event_date: '2025-02-03', sort_order: 1 }),
      timelineEvent({ event_id: 'undated', timing_type: 'uncertain', relative_time: 'After treatment', sort_order: 2 }),
      timelineEvent({ event_id: 'year', event_date: '2025', sort_order: 3 }),
      timelineEvent({ event_id: 'later', event_date: '2025-03-20', sort_order: 4 }),
    ]);

    expect(component.timelineGroups().map((group) => [group.label, group.events.length, group.gapLabel])).toEqual([
      ['2025', 1, null],
      ['3 Feb 2025', 2, null],
      ['20 Mar 2025', 1, '+45 d'],
      ['Date not reported', 1, null],
    ]);
    expect(eventDateSummary(component.timeline()!.events[2])).toBe('No canonical date · After treatment');
  });

  it('formats gaps between timeline columns', () => {
    expect(formatDayGap(0)).toBeNull();
    expect(formatDayGap(5)).toBe('+5 d');
    expect(formatDayGap(91)).toBe('+3 mo');
    expect(formatDayGap(800)).toBe('+2 y');
  });

  it('resolves linked events and selects them across groups', () => {
    setEvents([
      timelineEvent({ event_id: 'start', title: 'Therapy start', event_date: '2025-01-01', linked_patient_event_ids: ['alt', 'missing'] }),
      timelineEvent({ event_id: 'alt', title: 'ALT rise', timing_type: 'uncertain' }),
    ]);

    const [start] = component.orderedEvents();
    expect(component.linkedEvents(start).map((event) => event.event_id)).toEqual(['alt']);
    component.selectEvent(component.linkedEvents(start)[0]);
    expect(component.selectedEventId()).toBe('alt');
    expect(component.isGroupCollapsed(component.undatedGroup()!)).toBe(false);
    expect(component.isExpanded(component.selectedEvent()!)).toBe(true);
  });

  it('ignores a late timetable response after the route changes', async () => {
    const firstResponse = deferred<Response>();
    const secondResponse = deferred<Response>();
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/1/timelines/11')) return firstResponse.promise;
      if (url.endsWith('/sessions/2/timelines/22')) return secondResponse.promise;
      if (url.endsWith('/timelines')) return jsonResponse({ items: [] });
      throw new Error(`Unexpected request: ${url}`);
    });

    navigateTo(1, 11);
    fixture.detectChanges();
    await Promise.resolve();
    navigateTo(2, 22);
    await Promise.resolve();

    secondResponse.resolve(jsonResponse({
      timeline_id: 22,
      session_id: 2,
      generated_at: '2026-09-17T10:00:00Z',
      events: [],
    }));
    await vi.waitFor(() => expect(component.timeline()?.session_id).toBe(2));
    firstResponse.resolve(jsonResponse({
      timeline_id: 11,
      session_id: 1,
      generated_at: '2026-09-17T09:00:00Z',
      events: [],
    }));
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(fetchSpy).toHaveBeenCalledTimes(4);
    expect(component.sessionId()).toBe(2);
    expect(component.timelineId()).toBe(22);
    expect(component.timeline()?.session_id).toBe(2);
    expect(component.loading()).toBe(false);
    expect(component.error()).toBeNull();
  });
  it('regenerates with the preferred Timeline agent, not an implicit default', async () => {
    const defaultWithoutTimeline = makeAgent(
      'main', { is_default: true }, withDisabled(makeAgentConfig(), 'timeline'),
    );
    const timelineAgent = makeAgent('tl', { current_revision: 4 });
    const jobBodies: unknown[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/agents')) return jsonResponse({ agents: [defaultWithoutTimeline, timelineAgent] });
      if (url.endsWith('/sessions/12/timeline-jobs')) {
        jobBodies.push(JSON.parse(String(init?.body)));
        return new Response(JSON.stringify({ detail: 'Agent not found.' }), {
          status: 404, headers: { 'Content-Type': 'application/json' },
        });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    component.sessionId.set(12);

    await component.regenerate();

    expect(jobBodies).toEqual([{ force_regenerate: true, agent_id: 'tl', agent_revision: 4 }]);
    expect(component.error()).toBeTruthy();
  });

  it('shows the stale notice for a stale timeline and clears every trace when the session changes', async () => {
    // Staleness is only reported on the preview list, never on the full timeline payload.
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      const sessionId = url.includes('/sessions/1/') ? 1 : 2;
      const timelineId = sessionId * 11;
      if (url.endsWith('/timelines')) {
        return jsonResponse({
          items: [timelinePreview(sessionId, timelineId, sessionId === 1)],
        });
      }
      return jsonResponse({
        timeline_id: timelineId,
        session_id: sessionId,
        generated_at: '2026-09-17T09:00:00Z',
        events: [],
      });
    });

    navigateTo(1, 11);
    fixture.detectChanges();
    await vi.waitFor(() => expect(component.timeline()?.session_id).toBe(1));
    fixture.detectChanges();
    const notice = (fixture.nativeElement as HTMLElement).querySelector('.status-note.is-stale');
    expect(notice?.textContent).toContain('clinical input changed');
    expect(notice?.querySelector('button')?.textContent).toContain('Regenerate');

    component.error.set('old session error');
    component.selectedEventId.set('event-from-session-1');
    navigateTo(2, 22);
    expect(component.timeline()).toBeNull();
    expect(component.isStale()).toBe(false);
    expect(component.error()).toBeNull();
    expect(component.selectedEventId()).toBeNull();
    await vi.waitFor(() => expect(component.timeline()?.session_id).toBe(2));
  });

  it('stays busy while a generation started elsewhere runs, then shows the saved timeline', async () => {
    let job: Record<string, unknown> = { status: 'running', progress: 20, result: null };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url === '/api/jobs') {
        return jsonResponse({
          instance_id: 'backend-1',
          jobs: [{
            job_id: 'job-1', job_type: 'session_timeline', session_id: 12, resource_key: 'session_timeline:12',
            phase: null, message: null, error: null, started_at: 1, finished_at: null,
            stop_requested: false, cancellable: true, version: 1, ...job,
          }],
        });
      }
      if (url.endsWith('/sessions/12/timelines')) return jsonResponse({ items: [timelinePreview(12, 5, false)] });
      if (url.endsWith('/sessions/12/timelines/5')) {
        return jsonResponse({ timeline_id: 5, session_id: 12, generated_at: '2026-09-17T09:00:00Z', events: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    const navigate = vi.spyOn(TestBed.inject(Router), 'navigate').mockResolvedValue(true);
    const store = TestBed.inject(JobMonitorService);
    store.start();
    await store.refresh();

    fixture.detectChanges();
    await vi.waitFor(() => expect(component.timeline()?.timeline_id).toBe(5));
    await vi.waitFor(() => expect(component.loading()).toBe(true));

    job = { status: 'completed', progress: 100, finished_at: 5, result: { timeline_id: 5 } };
    await store.refresh();

    await vi.waitFor(() => expect(component.loading()).toBe(false));
    expect(component.error()).toBeNull();
    expect(navigate).toHaveBeenCalledWith(['/sessions', 12, 'timetable', 5], { replaceUrl: true });
    sessionStorage.clear();
  });
});
