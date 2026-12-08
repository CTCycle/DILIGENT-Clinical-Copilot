// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { signal } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ClinicalSessionDetail, InspectionSessionTimelinePreview } from '../../../core/models/inspection-types';
import { JobMonitorService } from '../../../core/services/job-monitor.service';
import { AgentsStateService } from '../../../core/state/agents-state.service';
import { makeAgent, makeAgentConfig } from '../../../core/testing/agent-fixtures';
import { ClinicalSessionTimelineWorkspaceComponent } from './clinical-session-timeline-workspace.component';

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((next) => { resolve = next; });
  return { promise, resolve };
}

function jsonResponse(value: unknown): Response {
  return new Response(JSON.stringify(value), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

function session(sessionId: number): ClinicalSessionDetail {
  return {
    session_id: sessionId,
    patient_name: `Patient ${sessionId}`,
    visit_date: '2026-09-17',
    session_timestamp: '2026-09-17T08:00:00Z',
    version: 1,
    original_session_id: null,
    status: 'completed',
    text_extraction_model: 'parser',
    clinical_model: 'clinical',
    metadata: {},
    sections: {},
    session_text: '',
    source_clinical_text: '',
    result_payload: {},
    official_report_text: null,
    manual_edit_history: [],
  };
}

function preview(sessionId: number, timelineId: number): InspectionSessionTimelinePreview {
  return {
    timeline_id: timelineId,
    session_id: sessionId,
    generated_at: `2026-09-${timelineId}T08:00:00Z`,
    generation_status: 'llm_generated',
    generation_note: null,
    source_model: 'timeline-model',
    source_kind: 'local',
    model_provider: 'ollama',
    event_count: 0,
    start_date: null,
    end_date: null,
    title: null,
    source_evidence_event_count: 0,
    missing_evidence_event_count: 0,
    uncertain_event_count: 0,
    undated_event_count: 0,
  };
}

const timelineAgent = makeAgent(
  't1',
  { is_default: true },
  makeAgentConfig({
    ...makeAgentConfig(),
    timeline: {
      ...makeAgentConfig().timeline,
      model: { provider: 'ollama', model: 'timeline-model' },
    },
  }),
);

function timelineJob(overrides: Record<string, unknown> = {}): Record<string, unknown> {
  return {
    job_id: 'job-1',
    job_type: 'session_timeline',
    session_id: 1,
    resource_key: 'session_timeline:1',
    status: 'running',
    progress: 30,
    phase: null,
    message: null,
    error: null,
    started_at: 100,
    finished_at: null,
    stop_requested: false,
    cancellable: true,
    version: 1,
    result: null,
    ...overrides,
  };
}

describe('ClinicalSessionTimelineWorkspaceComponent', () => {
  let fixture: ComponentFixture<ClinicalSessionTimelineWorkspaceComponent>;
  let component: ClinicalSessionTimelineWorkspaceComponent;
  let store: JobMonitorService;
  /** The jobs the fake backend lists. */
  let listed: Record<string, unknown>[];

  /** Answers the job list; null for every other request. */
  const jobList = (input: RequestInfo | URL): Response | null =>
    String(input) === '/api/jobs' ? jsonResponse({ instance_id: 'backend-1', jobs: listed }) : null;
  const settle = async (): Promise<void> => {
    await store.refresh();
    fixture.detectChanges();
  };
  const stopButton = (): HTMLButtonElement | null =>
    fixture.nativeElement.querySelector('button[aria-label="Stop timeline generation"]');
  const openSession = (value: ClinicalSessionDetail): void => {
    fixture.componentRef.setInput('session', value);
    fixture.detectChanges();
  };

  beforeEach(async () => {
    listed = [];
    await TestBed.configureTestingModule({
      imports: [ClinicalSessionTimelineWorkspaceComponent],
      providers: [
        provideRouter([]),
        {
          provide: AgentsStateService,
          useValue: {
            status: signal('ready'),
            error: signal(null),
            selectableFor: () => [timelineAgent],
            preferredFor: () => timelineAgent,
            fallbackNotice: () => null,
            load: vi.fn().mockResolvedValue([]),
          },
        },
      ],
    }).compileComponents();
    store = TestBed.inject(JobMonitorService);
    fixture = TestBed.createComponent(ClinicalSessionTimelineWorkspaceComponent);
    component = fixture.componentInstance;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fixture.destroy();
    sessionStorage.clear();
  });

  it('keeps the newest timeline history when session responses complete out of order', async () => {
    const firstResponse = deferred<Response>();
    const secondResponse = deferred<Response>();
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/1/timelines')) return firstResponse.promise;
      if (url.endsWith('/sessions/2/timelines')) return secondResponse.promise;
      throw new Error(`Unexpected request: ${url}`);
    });

    component.session = session(1);
    (component as unknown as { timelineLoadGeneration: number }).timelineLoadGeneration = 1;
    const firstLoad = component.loadTimelineHistory(1, 1);
    await Promise.resolve();

    component.session = session(2);
    (component as unknown as { timelineLoadGeneration: number }).timelineLoadGeneration = 2;
    const secondLoad = component.loadTimelineHistory(2, 2);
    await Promise.resolve();

    secondResponse.resolve(jsonResponse({ items: [preview(2, 22)] }));
    await secondLoad;
    firstResponse.resolve(jsonResponse({ items: [preview(1, 11)] }));
    await firstLoad;

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(component.timelinePreviews().map((item) => item.timeline_id)).toEqual([22]);
    expect(component.timelineListLoading()).toBe(false);
    expect(component.timelineListError()).toBeNull();
  });

  it('shows a running timeline again when the workspace is opened after leaving it', async () => {
    listed = [timelineJob({ progress: 45, result: { progress_message: 'Extracting events' } })];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      return jobList(input) ?? (url.endsWith('/timelines') ? jsonResponse({ items: [] }) : jsonResponse({}));
    });
    store.start();
    await store.refresh();

    openSession(session(1));

    expect(component.generationRunning()).toBe(true);
    expect(component.generationJobId()).toBe('job-1');
    expect(component.generationProgress()).toBe(45);
    expect(component.generationProgressMessage()).toBe('Extracting events');
    expect(stopButton()).not.toBeNull();

    // Another session's timeline is not shown here.
    openSession(session(2));
    expect(component.generationRunning()).toBe(false);
  });

  it('shows Stop, requests cancellation once, and waits for the cancelled job state', async () => {
    listed = [timelineJob()];
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      if (init?.method === 'DELETE') {
        listed = [timelineJob({ stop_requested: true })];
        return jsonResponse({ job_id: 'job-1', success: true, message: 'Cancellation requested' });
      }
      return jobList(input) ?? jsonResponse({ items: [] });
    });
    store.start();
    await store.refresh();
    openSession(session(1));

    stopButton()?.click();
    stopButton()?.click();
    await vi.waitFor(() => expect(component.generationCancellationState()).toBe('requested'));
    await settle();

    expect(fetchSpy.mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(1);
    expect(fixture.nativeElement.textContent).toContain('Stopping…');
    expect(stopButton()).toBeNull();

    listed = [timelineJob({ status: 'cancelled', stop_requested: true, finished_at: 120 })];
    await settle();

    expect(component.generationRunning()).toBe(false);
    expect(component.generationJobId()).toBeNull();
    expect(component.generationStatus()).toBe('Timeline generation cancelled.');
    expect(component.generationError()).toBeNull();
  });

  it('reports completion when the job finished before the stop request arrived', async () => {
    listed = [timelineJob()];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      if (init?.method === 'DELETE') {
        listed = [timelineJob({ status: 'completed', progress: 100, finished_at: 120 })];
        return new Response(JSON.stringify({ detail: 'Job not found.' }), {
          status: 404,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return jobList(input) ?? jsonResponse({ items: [preview(1, 11)] });
    });
    store.start();
    await store.refresh();
    openSession(session(1));

    stopButton()?.click();
    await vi.waitFor(() => expect(component.generationJobId()).toBeNull());
    await settle();

    expect(component.generationStatus()).toBe('Timeline generated and saved.');
    expect(component.generationError()).toBeNull();
  });

  it('keeps tracking and re-enables Stop after a cancellation request fails', async () => {
    listed = [timelineJob()];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      if (init?.method === 'DELETE') {
        return new Response(JSON.stringify({ detail: 'Service unavailable.' }), {
          status: 503,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return jobList(input) ?? jsonResponse({ items: [] });
    });
    store.start();
    await store.refresh();
    openSession(session(1));

    stopButton()?.click();
    await vi.waitFor(() => expect(component.generationError()).toBeTruthy());
    await settle();

    expect(component.generationRunning()).toBe(true);
    expect(component.generationJobId()).toBe('job-1');
    expect(component.generationCancellationState()).toBe('idle');
    expect(stopButton()).not.toBeNull();
  });

  it('allows retry after a fallback and after a persistence failure', async () => {
    const fallbackPreview: InspectionSessionTimelinePreview = {
      ...preview(1, 11),
      generation_status: 'fallback',
      generation_note: 'The provider could not be reached.',
      event_count: 1,
      start_date: '2025-01-17',
      end_date: '2025-01-17',
      undated_event_count: 0,
    };
    let startCount = 0;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      const jobs = jobList(input);
      if (jobs) return jobs;
      if (url.includes('/sessions/1/timelines')) {
        return jsonResponse({ items: startCount >= 3 ? [fallbackPreview, preview(1, 13)] : [fallbackPreview] });
      }
      if (url.includes('/sessions/1/timeline-jobs') && init?.method === 'POST') {
        startCount += 1;
        const failed = startCount === 2;
        listed = [timelineJob({
          job_id: `job-${startCount}`,
          status: failed ? 'failed' : 'completed',
          progress: failed ? 92 : 100,
          error: failed ? 'Controlled timeline persistence failure.' : null,
          result: failed ? null : { generation_status: startCount === 1 ? 'fallback' : 'llm_generated' },
          finished_at: 120 + startCount,
        })];
        return jsonResponse({ job_id: `job-${startCount}`, job_type: 'session_timeline', status: 'pending', poll_interval: 0 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    store.start();
    await store.refresh();
    openSession(session(1));

    const generateButton = (): HTMLButtonElement => (
      fixture.nativeElement.querySelector('button.btn-primary') as HTMLButtonElement
    );
    const clickGenerate = async (jobNumber: number): Promise<void> => {
      expect(generateButton().disabled).toBe(false);
      generateButton().click();
      await vi.waitFor(() => expect(startCount).toBe(jobNumber));
      await settle();
      await vi.waitFor(() => expect(component.generationRunning()).toBe(false));
      fixture.detectChanges();
    };

    await clickGenerate(1);
    await vi.waitFor(() => expect(component.timelinePreviews()).toHaveLength(1));
    expect(component.generationStatus()).toContain('fallback chronology');
    expect(generateButton().disabled).toBe(false);

    await clickGenerate(2);
    expect(component.generationError()).toBe('Controlled timeline persistence failure.');
    expect(generateButton().disabled).toBe(false);

    await clickGenerate(3);
    await vi.waitFor(() => expect(component.timelinePreviews()).toHaveLength(2));
    expect(fetchSpy.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(3);
    expect(component.generationStatus()).toBe('Timeline generated and saved.');
  });

  it('flags a stale timeline and regenerates it for a draft session', async () => {
    const requests: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      requests.push(`${init?.method ?? 'GET'} ${url} ${String(init?.body ?? '')}`);
      const jobs = jobList(input);
      if (jobs) return jobs;
      if (url.endsWith('/sessions/1/timelines')) {
        return jsonResponse({ items: [{ ...preview(1, 11), is_stale: true }, preview(1, 12)] });
      }
      if (url.endsWith('/sessions/1/timeline-jobs')) {
        return jsonResponse({ job_id: 'job-9', job_type: 'session_timeline', status: 'pending', message: '', poll_interval: 1 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    openSession({ ...session(1), status: 'draft' });
    await vi.waitFor(() => expect(component.timelinePreviews()).toHaveLength(2));
    fixture.detectChanges();

    const notices = fixture.nativeElement.querySelectorAll('.timeline-stale');
    expect(notices).toHaveLength(1);
    expect(notices[0].textContent).toContain('clinical input changed');

    (notices[0].querySelector('button') as HTMLButtonElement).click();
    await vi.waitFor(() => expect(component.generationJobId()).toBe('job-9'));

    expect(requests.some((entry) => entry.includes('POST') && entry.includes('force_regenerate'))).toBe(true);
  });

  it('attaches to the running timeline when starting is refused as a duplicate', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const jobs = jobList(input);
      if (jobs) return jobs;
      if (init?.method === 'POST') {
        listed = [timelineJob({ job_id: 'other-tab', progress: 20 })];
        return new Response(JSON.stringify({ detail: 'A timeline job is already running.' }), {
          status: 409,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      return jsonResponse({ items: [] });
    });
    store.start();
    await store.refresh();
    openSession(session(1));

    await component.generateTimeline();
    fixture.detectChanges();

    expect(component.generationRunning()).toBe(true);
    expect(component.generationJobId()).toBe('other-tab');
    expect(component.generationError()).toBeNull();
  });

  it.each([
    [409, 'The selected agent changed after it was checked. Review it and retry.'],
    [422, 'Archived agents cannot run new operations.'],
    [404, 'Agent not found.'],
  ])('force-reloads agents after a %i so the picker does not go stale', async (statusCode, detail) => {
    const agents = TestBed.inject(AgentsStateService) as unknown as { load: ReturnType<typeof vi.fn> };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      const jobs = jobList(input);
      if (jobs) return jobs;
      if (url.endsWith('/sessions/1/timelines')) return jsonResponse({ items: [] });
      if (url.endsWith('/sessions/1/timeline-jobs')) {
        return new Response(
          JSON.stringify({ detail }),
          { status: statusCode, headers: { 'Content-Type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    openSession(session(1));
    agents.load.mockClear();

    await component.generateTimeline();

    expect(component.generationError()).toBeTruthy();
    expect(agents.load).toHaveBeenCalledWith({ force: true });
  });

  it('drops the previous session timelines and status as soon as the session changes', async () => {
    const second = deferred<Response>();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/1/timelines')) return jsonResponse({ items: [preview(1, 11)] });
      if (url.endsWith('/sessions/2/timelines')) return second.promise;
      throw new Error(`Unexpected request: ${url}`);
    });
    openSession(session(1));
    await vi.waitFor(() => expect(component.timelinePreviews()).toHaveLength(1));
    component.generationStatus.set('Timeline generated and saved.');
    component.generationError.set('old error');

    openSession(session(2));

    expect(component.timelinePreviews()).toEqual([]);
    expect(component.generationStatus()).toBeNull();
    expect(component.generationError()).toBeNull();
    second.resolve(jsonResponse({ items: [preview(2, 21)] }));
    await vi.waitFor(() => expect(component.timelinePreviews().map((item) => item.timeline_id)).toEqual([21]));
  });
});
