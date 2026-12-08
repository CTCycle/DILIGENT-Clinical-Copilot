// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { ComponentFixture, TestBed } from '@angular/core/testing';
import { Router, provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  ClinicalSessionDetail,
  InspectionSessionItem,
} from '../../core/models/inspection-types';
import { SessionVersionSummary } from '../../core/models/revision-types';
import { JobMonitorService } from '../../core/services/job-monitor.service';
import { makeAgent, makeAgentConfig } from '../../core/testing/agent-fixtures';
import { jsonResponse as lifecycleJson } from '../../core/testing/clinical-session-fixtures';
import { ClinicalSessionsPageComponent } from './clinical-sessions-page.component';
import { formatRevisionAgentProvenance } from './clinical-session-revision-display';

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

function sessionDetail(sessionId: number): ClinicalSessionDetail {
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
    official_report_text: 'Report',
    manual_edit_history: [],
  };
}

function sessionItem(sessionId: number): InspectionSessionItem {
  return {
    session_id: sessionId,
    patient_name: `Patient ${sessionId}`,
    visit_date: null,
    session_timestamp: '2026-09-17T08:00:00Z',
    version: 1,
    original_session_id: null,
    status: 'completed',
    created_at: '2026-09-17T08:00:00Z',
    updated_at: '2026-09-17T08:05:00Z',
    progress: null,
    progress_stage: null,
    total_duration: null,
    has_report: true,
    has_timeline: false,
    can_generate_timeline: true,
  };
}

function revisionVersion(
  sessionId: number,
  versionStatus: SessionVersionSummary['version_status'],
  overrides: Partial<SessionVersionSummary> = {},
): SessionVersionSummary {
  return {
    version_id: 100 + sessionId,
    session_id: versionStatus === 'cancelled' ? null : sessionId,
    root_session_id: sessionId,
    source_version_id: 1,
    revision_version_id: 100 + sessionId,
    version_number: 2,
    version_status: versionStatus,
    revision_kind: 'llm_assisted_revision',
    llm_qa_status: versionStatus === 'llm_qa_passed' ? 'passed' : 'not_run',
    clinical_review_status: 'not_reviewed',
    pipeline_run_id: null,
    model_configuration: {},
    created_at: '2026-09-17T08:00:00Z',
    updated_at: '2026-09-17T08:01:00Z',
    completed_at: '2026-09-17T08:01:00Z',
    ...overrides,
  };
}

describe('ClinicalSessionsPageComponent request generations', () => {
  let fixture: ComponentFixture<ClinicalSessionsPageComponent>;
  let component: ClinicalSessionsPageComponent;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ClinicalSessionsPageComponent],
      providers: [provideRouter([])],
    }).compileComponents();
    fixture = TestBed.createComponent(ClinicalSessionsPageComponent);
    component = fixture.componentInstance;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fixture.destroy();
  });

  it('keeps the newest session list when responses complete out of order', async () => {
    const firstResponse = deferred<Response>();
    const secondResponse = deferred<Response>();
    let listCall = 0;
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/inspection/sessions?')) {
        listCall += 1;
        return listCall === 1 ? firstResponse.promise : secondResponse.promise;
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    component.selected.set(sessionDetail(2));
    const firstLoad = component.loadSessions();
    await Promise.resolve();
    const secondLoad = component.loadSessions();
    await Promise.resolve();

    secondResponse.resolve(jsonResponse({
      items: [sessionItem(2)], total: 1, offset: 0, limit: 100,
    }));
    await secondLoad;
    firstResponse.resolve(jsonResponse({
      items: [sessionItem(1)], total: 1, offset: 0, limit: 100,
    }));
    await firstLoad;

    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(component.sessions().map((session) => session.session_id)).toEqual([2]);
    expect(component.loading()).toBe(false);
  });

  it('refreshes the cache from the refresh button while keeping filters and selection', async () => {
    const urls: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/inspection/sessions?')) {
        urls.push(url);
        return jsonResponse({ items: [sessionItem(2)], total: 1, offset: 0, limit: 100 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    component.selected.set(sessionDetail(2));
    component.store.setFilters({ query: 'patient', statuses: ['completed', 'failed'] });
    fixture.detectChanges();

    const button = fixture.nativeElement.querySelector('button[aria-label="Refresh sessions"]') as HTMLButtonElement;
    button.click();
    await fixture.whenStable();

    expect(urls).toHaveLength(1);
    expect(new URL(urls[0], 'http://localhost').searchParams.has('search')).toBe(false);
    expect(component.store.filters().query).toBe('patient');
    expect(component.store.filters().statuses).toEqual(['completed', 'failed']);
    expect(component.selected()?.session_id).toBe(2);
  });

  it('ignores a stale session detail response after navigation', async () => {
    const firstResponse = deferred<Response>();
    const secondResponse = deferred<Response>();
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/inspection/sessions/1')) return firstResponse.promise;
      if (url.endsWith('/inspection/sessions/2')) return secondResponse.promise;
      if (url.includes('/versions/')) return jsonResponse({ items: [] });
      if (url.endsWith('/versions')) return jsonResponse({ items: [] });
      throw new Error(`Unexpected request: ${url}`);
    });

    const firstOpen = component.openSession(1);
    await Promise.resolve();
    const secondOpen = component.openSession(2);
    await Promise.resolve();

    secondResponse.resolve(jsonResponse(sessionDetail(2)));
    await secondOpen;
    firstResponse.resolve(jsonResponse(sessionDetail(1)));
    await firstOpen;
    await Promise.resolve();

    expect(fetchSpy).toHaveBeenCalled();
    expect(component.selected()?.session_id).toBe(2);
    expect(component.editorText()).toContain('Report');
    expect(component.detailLoading()).toBe(false);
    expect(component.detailError()).toBeNull();
  });

  it('restores completed revision review state and keeps cancelled revisions terminal', async () => {
    component.selected.set(sessionDetail(12));
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/12/versions')) {
        return jsonResponse({ items: [revisionVersion(12, 'llm_qa_passed')] });
      }
      if (url.endsWith('/sessions/12/versions/112/artifacts')) {
        return jsonResponse({ items: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await (component as unknown as {
      loadPersistedRevision: (sessionId: number, generation: number) => Promise<void>;
    }).loadPersistedRevision(12, 0);

    expect(component.revisionVersionStatus()).toBe('llm_qa_passed');
    expect(component.revisionReviewAvailable()).toBe(true);

    fetchSpy.mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/12/versions')) {
        return jsonResponse({ items: [
          revisionVersion(12, 'cancelled', {
            version_id: 1,
            revision_version_id: 1,
            session_id: 12,
            source_version_id: null,
            version_number: 1,
            version_status: 'current',
            revision_kind: 'manual_edit',
            llm_qa_status: 'not_run',
          }),
          revisionVersion(12, 'cancelled'),
        ] });
      }
      if (url.endsWith('/sessions/12/versions/112/artifacts')) {
        return jsonResponse({ items: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await (component as unknown as {
      loadPersistedRevision: (sessionId: number, generation: number) => Promise<void>;
    }).loadPersistedRevision(12, 0);

    expect(component.revisionVersionStatus()).toBe('cancelled');
    expect(component.revisionReviewAvailable()).toBe(false);
    expect(component.revisionRunning()).toBe(false);
    expect(fetchSpy.mock.calls.some(([input]) => String(input).includes('/revision/jobs/'))).toBe(false);
  });

  it('restores the selected session revision instead of an unrelated newer root draft', async () => {
    component.selected.set(sessionDetail(22));
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/22/versions')) {
        return jsonResponse({ items: [
          revisionVersion(22, 'llm_qa_passed', {
            version_id: 139,
            revision_version_id: 139,
            version_number: 6,
            updated_at: '2026-09-16T16:49:58Z',
          }),
          revisionVersion(19, 'requires_human_review', {
            version_id: 146,
            revision_version_id: 146,
            session_id: null,
            source_version_id: 26,
            root_session_id: 19,
            version_number: 10,
            updated_at: '2026-09-19T15:45:18Z',
          }),
        ] });
      }
      if (url.endsWith('/sessions/22/versions/139/artifacts')) {
        return jsonResponse({ items: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await (component as unknown as {
      loadPersistedRevision: (sessionId: number, generation: number) => Promise<void>;
    }).loadPersistedRevision(22, 0);

    expect(component.revisionVersionId()).toBe(139);
    expect(component.revisionVersionStatus()).toBe('llm_qa_passed');
    expect(fetchSpy.mock.calls.some(([input]) => String(input).endsWith('/versions/146/artifacts'))).toBe(false);
  });

  it('restores the failed planning step and retry guidance when reopening a revision', async () => {
    component.selected.set(sessionDetail(12));
    const failure = 'The provider response did not match the required structure after repair.';
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/12/versions')) {
        return jsonResponse({ items: [revisionVersion(12, 'draft_revision', {
          pipeline_run_id: 'run-1',
          model_configuration: { job_id: 'job-1' },
        })] });
      }
      if (url.endsWith('/pipeline-runs/run-1/steps')) {
        return jsonResponse({ items: [{
          step_name: 'revision_agent_planner',
          step_index: 1,
          step_count: 4,
          status: 'failed',
          error: { message: failure },
        }] });
      }
      if (url.endsWith('/versions/112/artifacts')) return jsonResponse({ items: [] });
      if (url.endsWith('/revision/jobs/job-1')) {
        return jsonResponse({ status: 'failed', error: 'Operation failed.', result: {
          pipeline_run_id: 'run-1',
          revision_version_id: 112,
        } });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await (component as unknown as {
      loadPersistedRevision: (sessionId: number, generation: number) => Promise<void>;
    }).loadPersistedRevision(12, 0);

    expect(component.revisionStatus()).toContain(`Revision failed during revision planning. ${failure}`);
    expect(component.revisionStatus()).toContain('then choose Start revision.');
    expect(component.revisionRunning()).toBe(false);
    expect(component.revisionReviewAvailable()).toBe(false);
  });

  it('clears a stale revision draft after saving a manual report edit', async () => {
    component.selected.set(sessionDetail(19));
    component.editorText.set('Edited report');
    component.revisionVersionId.set(146);
    component.revisionVersionStatus.set('requires_human_review');
    component.revisionDraftReport.set('Stale draft');
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/19/report')) {
        return jsonResponse({ session: sessionDetail(19), audit: {} });
      }
      if (url.endsWith('/sessions/19/versions')) {
        return jsonResponse({ items: [] });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await component.saveManualReportEdit();
    await new Promise((resolve) => setTimeout(resolve, 0));

    expect(component.revisionVersionId()).toBeNull();
    expect(component.revisionVersionStatus()).toBeNull();
    expect(component.revisionDraftReport()).toBe('');
    expect(fetchSpy.mock.calls.some(([input]) => String(input).endsWith('/sessions/19/versions'))).toBe(true);
  });

  it('offers reload on a stale manual edit and keeps the unsaved draft', async () => {
    component.selected.set(sessionDetail(19));
    component.editorText.set('My unsaved draft');
    let reportBody: { expected_version?: number } = {};
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.endsWith('/sessions/19/report')) {
        reportBody = JSON.parse(String(init?.body));
        return new Response(JSON.stringify({ detail: 'The report changed since you opened it.' }), {
          status: 409,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url.endsWith('/sessions/19')) {
        return jsonResponse({ ...sessionDetail(19), version: 2 });
      }
      throw new Error(`Unexpected request: ${url}`);
    });

    await component.saveManualReportEdit();

    expect(reportBody.expected_version).toBe(1);
    expect(component.staleEditDetected()).toBe(true);
    expect(component.saveStatus()).toContain('changed since you opened it');

    await component.reloadLatestSession();

    expect(component.selected()?.version).toBe(2);
    expect(component.editorText()).toBe('My unsaved draft');
    expect(component.staleEditDetected()).toBe(false);
  });

  it('asks before replacing unsaved edits and only switches when the user agrees', async () => {
    const requested: string[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      requested.push(url);
      if (url.endsWith('/inspection/sessions/1')) return jsonResponse(sessionDetail(1));
      if (url.endsWith('/inspection/sessions/2')) return jsonResponse(sessionDetail(2));
      return jsonResponse({ items: [] });
    });
    await component.openSession(1);
    expect(component.hasUnsavedEdits()).toBe(false);
    component.editorText.set('Typed but not saved');
    expect(component.hasUnsavedEdits()).toBe(true);

    const confirmSpy = vi.spyOn(globalThis, 'confirm').mockReturnValue(false);
    await component.openSession(2);
    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(component.selected()?.session_id).toBe(1);
    expect(component.editorText()).toBe('Typed but not saved');
    expect(requested.some((url) => url.endsWith('/inspection/sessions/2'))).toBe(false);
    expect(component.canLeave()).toBe(false);

    confirmSpy.mockReturnValue(true);
    await component.openSession(2);
    expect(component.selected()?.session_id).toBe(2);
    expect(component.editorText()).toBe('Report');
    expect(component.canLeave()).toBe(true);
  });

  it('keeps typed text when the open session is refreshed after its status changed', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => (
      String(input).endsWith('/inspection/sessions/1') ? jsonResponse(sessionDetail(1)) : jsonResponse({ items: [] })
    ));
    await component.openSession(1);
    component.editorText.set('Typed but not saved');

    await component.openSession(1, 'preview', false);

    expect(component.editorText()).toBe('Typed but not saved');
    expect(component.hasUnsavedEdits()).toBe(true);
  });

  it('does not apply a finished save to the session opened meanwhile', async () => {
    const saveResponse = deferred<Response>();
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.endsWith('/sessions/1/report')) return saveResponse.promise;
      if (url.endsWith('/inspection/sessions/2')) return jsonResponse(sessionDetail(2));
      return jsonResponse({ items: [] });
    });
    component.selected.set(sessionDetail(1));
    component.editorText.set('Edit for session 1');
    const saving = component.saveManualReportEdit();
    await Promise.resolve();
    expect(component.manualSaving()).toBe(true);

    vi.spyOn(globalThis, 'confirm').mockReturnValue(true);
    await component.openSession(2);
    saveResponse.resolve(jsonResponse({ session: { ...sessionDetail(1), version: 2 }, audit: {} }));
    await saving;

    expect(component.selected()?.session_id).toBe(2);
    expect(component.editorText()).toBe('Report');
    expect(component.saveStatus()).toBe('Saving manual report edit...');
    expect(component.manualSaving()).toBe(false);
  });

  it('explains a refused delete when the session has revised child sessions', async () => {
    vi.spyOn(globalThis, 'confirm').mockReturnValue(true);
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ detail: 'This session has revised child sessions. Delete them first.' }), {
        status: 409,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    await component.deleteSession(sessionItem(19), new Event('click'));

    expect(component.listError()).toContain('Delete the child sessions first');
  });
});

describe('ClinicalSessionsPageComponent lifecycle list', () => {
  let fixture: ComponentFixture<ClinicalSessionsPageComponent>;
  let component: ClinicalSessionsPageComponent;
  let router: Router;
  let listUrls: string[];
  let items: InspectionSessionItem[];

  beforeEach(async () => {
    listUrls = [];
    items = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      if (url.includes('/inspection/sessions?')) {
        listUrls.push(url);
        return lifecycleJson({ items, total: items.length, offset: 0, limit: 100 });
      }
      const detail = /\/inspection\/sessions\/(\d+)$/.exec(url);
      if (detail) return lifecycleJson(sessionDetail(Number(detail[1])));
      return lifecycleJson({ items: [], agents: [] });
    });
    await TestBed.configureTestingModule({
      imports: [ClinicalSessionsPageComponent],
      providers: [provideRouter([])],
    }).compileComponents();
    router = TestBed.inject(Router);
  });

  afterEach(() => {
    fixture?.destroy();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  async function create(url = '/'): Promise<void> {
    await router.navigateByUrl(url);
    fixture = TestBed.createComponent(ClinicalSessionsPageComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
    await vi.waitFor(() => expect(component.loading()).toBe(false));
    fixture.detectChanges();
  }

  it('multi-selects statuses and filters and sorts locally without new requests', async () => {
    items = [
      { ...sessionItem(1), status: 'failed', created_at: '2026-10-01T08:00:00Z' },
      { ...sessionItem(2), status: 'queued', created_at: '2026-10-02T08:00:00Z' },
      { ...sessionItem(3), status: 'completed', created_at: '2026-10-03T08:00:00Z' },
    ];
    await create();
    const requests = listUrls.length;

    (fixture.nativeElement.querySelector('.filters-controls .trigger') as HTMLButtonElement).click();
    fixture.detectChanges();
    const options = Array.from(
      fixture.nativeElement.querySelectorAll('[aria-label="Session status"] label'),
    ) as HTMLLabelElement[];
    expect(options.map((option) => option.textContent?.trim()))
      .toEqual(['Draft', 'Queued', 'Running', 'Completed', 'Cancelled', 'Failed']);
    options[1].querySelector('input')!.click();
    options[5].querySelector('input')!.click();
    component.store.setFilters({ sort: 'created_asc' });
    fixture.detectChanges();

    expect(component.sessions().map((entry) => entry.session_id)).toEqual([1, 2]);
    expect(fixture.nativeElement.querySelectorAll('.chip')).toHaveLength(2);
    expect(listUrls).toHaveLength(requests);
  });

  it('shows status, progress and indicators on compact rows', async () => {
    items = [
      { ...sessionItem(1), status: 'running', progress: 40, has_report: false },
      { ...sessionItem(2), status: 'draft', patient_name: null, has_report: false },
      { ...sessionItem(3), status: 'queued', has_report: false },
    ];
    await create();
    component.store.setFilters({ sort: 'created_asc' });
    fixture.detectChanges();

    const rows = fixture.nativeElement.querySelectorAll('.clinical-session-row');
    expect(rows[0].textContent).toContain('Running');
    expect(rows[0].querySelector('[role="progressbar"]')?.getAttribute('aria-valuenow')).toBe('40');
    expect(rows[1].textContent).toContain('Session #2');
    expect(rows[1].textContent).toContain('Draft');
    expect(rows[1].querySelector('[role="progressbar"]')).toBeNull();
    expect(rows[2].textContent).toContain('Queued');
    expect(rows[2].querySelector('[role="progressbar"]')).toBeNull();
  });

  it('auto-refreshes every few seconds only while an active session is listed', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    items = [{ ...sessionItem(1), status: 'running' }];
    await create();
    const afterLoad = listUrls.length;

    await vi.advanceTimersByTimeAsync(3100);
    expect(listUrls.length).toBeGreaterThan(afterLoad);

    items = [{ ...sessionItem(1), status: 'completed' }];
    await vi.advanceTimersByTimeAsync(3100);
    const settled = listUrls.length;
    await vi.advanceTimersByTimeAsync(10000);
    expect(listUrls).toHaveLength(settled);
  });

  it('reopens the selected session when its lifecycle status changes during a refresh', async () => {
    items = [{ ...sessionItem(1), status: 'running' }];
    await create();
    component.selected.set({ ...sessionDetail(1), status: 'running' });
    items = [{ ...sessionItem(1), status: 'completed' }];

    await component.loadSessions(true);

    await vi.waitFor(() => expect(component.selected()?.status).toBe('completed'));
  });

  it('restores the selected session and tab from the URL, even when filters would hide it', async () => {
    items = [sessionItem(1)];
    await create('/?session=3&tab=timeline');
    await vi.waitFor(() => expect(component.selected()?.session_id).toBe(3));

    expect(component.activeSection()).toBe('timeline');
    expect(component.sessions().map((item) => item.session_id)).toEqual([1]);
  });

  it('writes the selected session and tab to the URL so back navigation keeps context', async () => {
    items = [sessionItem(2)];
    await create();
    await vi.waitFor(() => expect(component.selected()?.session_id).toBe(2));

    component.setSection('metadata');

    await vi.waitFor(() => expect(router.url).toContain('tab=metadata'));
    expect(router.url).toContain('session=2');
  });
});

describe('ClinicalSessionsPageComponent revision agent', () => {
  let fixture: ComponentFixture<ClinicalSessionsPageComponent>;
  let component: ClinicalSessionsPageComponent;
  function revisionAgent(id: string, isDefault: boolean) {
    const config = makeAgentConfig();
    return makeAgent(id, { name: `Reviser ${id}`, current_revision: 4, is_default: isDefault }, config);
  }

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ClinicalSessionsPageComponent],
      providers: [provideRouter([])],
    }).compileComponents();
    fixture = TestBed.createComponent(ClinicalSessionsPageComponent);
    component = fixture.componentInstance;
  });

  afterEach(() => {
    vi.restoreAllMocks();
    fixture.destroy();
  });

  it('preselects the default revision agent and sends the chosen agent_id when starting', async () => {
    let body: Record<string, unknown> = {};
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/agents')) {
        return jsonResponse({ agents: [revisionAgent('r1', true), revisionAgent('r2', false)] });
      }
      if (url.endsWith('/revision/jobs')) {
        body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        throw new Error('stop after request');
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    component.selected.set(sessionDetail(9));
    await component.loadRevisionAgents();

    expect(component.revisionAgent()?.id).toBe('r1');
    expect(component.revisionAgentSummary()).toBe('ollama / qwen3');

    component.selectRevisionAgent('r2');
    component.updateRevisionInstruction('Check dates');
    await component.startRevision();

    expect(body).toEqual({ revision_instruction: 'Check dates', agent_id: 'r2', agent_revision: 4 });
  });

  it('keeps Start revision blocked until a cancelled worker has stopped', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    let job = { status: 'pending', stop_requested: false, result: {} as Record<string, unknown> };
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/agents')) return jsonResponse({ agents: [revisionAgent('r1', true)] });
      if (url === '/api/jobs') {
        return jsonResponse({
          instance_id: 'backend-1',
          jobs: [{
            job_id: 'job-9', job_type: 'session_revision', session_id: 9, resource_key: 'revision:9',
            progress: null, phase: null, message: null, error: null, started_at: 1, finished_at: null,
            cancellable: false, version: 1, ...job,
          }],
        });
      }
      if (url.endsWith('/revision/jobs')) {
        return jsonResponse({ job_id: 'job-9', job_type: 'session_revision', status: 'pending', message: '', poll_interval: 1 });
      }
      if (url.endsWith('/revision/jobs/job-9') && init?.method === 'DELETE') {
        job = { ...job, stop_requested: true };
        return jsonResponse({ job_id: 'job-9', success: true, message: 'Stop requested.' });
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    const tick = async (ms = 1000) => {
      await vi.advanceTimersByTimeAsync(ms);
      fixture.detectChanges();
    };
    try {
      TestBed.inject(JobMonitorService).start();
      component.selected.set(sessionDetail(9));
      await component.loadRevisionAgents();
      await component.startRevision();
      job = { status: 'running', stop_requested: false, result: { revision_phase: 'planning' } };
      await tick();
      expect(component.revisionStatus()).toBe('Planning revision...');

      await component.cancelRevision();
      expect(component.revisionRunning()).toBe(true);
      expect(component.revisionStopping()).toBe(true);
      expect(component.revisionStatus()).toContain('Stopping revision');

      await tick();
      expect(component.revisionRunning()).toBe(true);
      expect(component.revisionStatus()).toContain('Stopping revision');

      job = { status: 'cancelled', stop_requested: true, result: {} };
      await tick();
      expect(component.revisionRunning()).toBe(false);
      expect(component.revisionStopping()).toBe(false);
      expect(component.revisionStatus()).toBe('Revision cancelled.');
    } finally {
      vi.useRealTimers();
    }
  });

  it('reloads agents after a 409 so a retry pins the newer revision', async () => {
    let revision = 4;
    const sent: unknown[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (url.includes('/agents')) {
        return jsonResponse({ agents: [makeAgent('r1', { name: 'Reviser r1', current_revision: revision, is_default: true }, makeAgentConfig())] });
      }
      if (url.endsWith('/revision/jobs')) {
        sent.push(JSON.parse(String(init?.body)).agent_revision);
        return new Response(
          JSON.stringify({ detail: 'The selected agent changed after it was checked. Review it and retry.' }),
          { status: 409, headers: { 'Content-Type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected request: ${url}`);
    });
    component.selected.set(sessionDetail(9));
    await component.loadRevisionAgents();
    revision = 5;

    await component.startRevision();
    await vi.waitFor(() => expect(component.revisionAgent()?.current_revision).toBe(5));
    await component.startRevision();

    expect(sent).toEqual([4, 5]);
  });

  it('has no revision agent when none is available, and reads run provenance from the saved run', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => jsonResponse({ agents: [] }));
    await component.loadRevisionAgents();
    expect(component.revisionAgent()).toBeNull();

    expect(formatRevisionAgentProvenance({ agent: { agent_name: 'Reviser', agent_revision: 3 } })).toBe(
      'Reviser · revision 3',
    );
    expect(formatRevisionAgentProvenance({})).toBeNull();
  });
});
