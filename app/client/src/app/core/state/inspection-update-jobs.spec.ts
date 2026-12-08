// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { signal } from '@angular/core';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { InspectionUpdateAllStartRequestMap } from '../models/inspection-types';
import { JobMonitorService } from '../services/job-monitor.service';
import { JobSummary } from '../services/jobs-api';
import { jsonResponse } from '../testing/clinical-session-fixtures';
import { InspectionUpdateConfigLoaders, InspectionUpdateJobResource } from './inspection-update-job-resource';
import { InspectionUpdateJobTrackerService } from './inspection-update-job-tracker.service';

const IDLE = { jobId: null, status: null, running: false, progress: 0, message: '', error: null };
const REQUESTS: InspectionUpdateAllStartRequestMap = {
  livertox: { target: 'livertox', payload: {} },
  rxnav: { target: 'rxnav', payload: {} },
  terminology: { target: 'terminology', payload: {} },
  dilirank: { target: 'dilirank', payload: {} },
};

function job(overrides: Partial<JobSummary>): JobSummary {
  return {
    job_id: 'job-1',
    job_type: 'rxnav_update',
    session_id: null,
    resource_key: null,
    status: 'running',
    progress: 0,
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

function source(status: string, extra: Record<string, unknown> = {}) {
  return { status, progress: status === 'completed' ? 100 : 0, message: `${status} message`, error: null, ...extra };
}

describe('InspectionUpdateJobTrackerService', () => {
  let listed: JobSummary[];
  let posts: string[];
  let deletes: string[];
  let startResponse: () => Response;
  let store: JobMonitorService;
  let tracker: InspectionUpdateJobTrackerService;

  /** Like the backend, a job is listed by the time its start is answered. */
  const started = (jobId: string, jobType: string) => () => {
    listed = [job({ job_id: jobId, job_type: jobType, status: 'pending' })];
    return jsonResponse({ job_id: jobId, job_type: jobType, status: 'pending', message: 'Queued.', poll_interval: 1 });
  };

  beforeEach(async () => {
    listed = [];
    posts = [];
    deletes = [];
    startResponse = started('job-1', 'rxnav_update');
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = String(input);
      if (init?.method === 'POST') {
        posts.push(url);
        return startResponse();
      }
      if (init?.method === 'DELETE') {
        deletes.push(url);
        return jsonResponse({ success: true });
      }
      if (url === '/api/jobs') return jsonResponse({ instance_id: 'backend-1', jobs: listed });
      return jsonResponse({ detail: 'Job not found' }, 404);
    });
    TestBed.configureTestingModule({ providers: [provideRouter([])] });
    store = TestBed.inject(JobMonitorService);
    tracker = TestBed.inject(InspectionUpdateJobTrackerService);
    store.start();
    await store.refresh();
  });

  afterEach(() => {
    TestBed.resetTestingModule();
    vi.restoreAllMocks();
    sessionStorage.clear();
  });

  it('marks a source as running from the click until the job settles', async () => {
    const pending = tracker.start({ target: 'rxnav', payload: {} });
    expect(tracker.targetState().rxnav.running).toBe(true);
    await pending;
    listed = [job({ progress: 40, message: 'Downloading' })];
    await store.refresh();
    expect(tracker.targetState().rxnav).toMatchObject({ running: true, progress: 40, message: 'Downloading' });

    listed = [job({ status: 'completed', finished_at: 120 })];
    await store.refresh();

    expect(tracker.targetState().rxnav).toMatchObject({ running: false, status: 'completed', progress: 100 });
  });

  it('attaches to the running update when a second start is refused', async () => {
    startResponse = () => jsonResponse({ detail: 'Already running.' }, 409);
    listed = [job({ job_id: 'other', progress: 20 })];

    await tracker.start({ target: 'rxnav', payload: {} });

    expect(tracker.targetState().rxnav).toMatchObject({ jobId: 'other', running: true, error: null });
  });

  it('keeps a failed start visible without leaving anything running', async () => {
    startResponse = () => jsonResponse({ detail: 'Backend refused.' }, 400);

    await expect(tracker.start({ target: 'rxnav', payload: {} })).rejects.toThrow('Backend refused.');
    await expect(tracker.startAll(REQUESTS)).rejects.toThrow('Backend refused.');

    expect(tracker.targetState().rxnav.running).toBe(false);
    expect(tracker.updateAllState().phase).toBe('idle');
  });

  it('prefers a newer single-source run over an older combined run', () => {
    const sources = { rxnav: source('failed', { error: 'old failure' }), livertox: source('completed') };
    listed = [
      job({ job_id: 'all', job_type: 'structured_sources_update', status: 'failed', result: { sources } }),
      job({ job_id: 'new', status: 'completed', started_at: 200 }),
    ];

    return store.refresh().then(() => {
      expect(tracker.targetState().rxnav).toMatchObject({ jobId: 'new', status: 'completed', error: null });
      expect(tracker.targetState().livertox).toMatchObject({ jobId: 'all', status: 'completed', error: null });
    });
  });

  it('starts one structured job and derives progress and partial failure from it', async () => {
    startResponse = started('all', 'structured_sources_update');
    await tracker.startAll(REQUESTS, false);

    expect(posts).toEqual(['/api/inspection/structured-sources/jobs']);
    expect(tracker.updateAllState()).toMatchObject({ phase: 'running', progress: 0 });
    expect(tracker.updateAllState().targets.terminology.skipped).toBe(true);
    expect(tracker.targetState().terminology.running).toBe(false);

    const sources = {
      livertox: source('completed'),
      rxnav: source('completed'),
      terminology: source('skipped'),
      dilirank: source('failed', { error: 'DILIrank unavailable' }),
    };
    listed = [job({ job_id: 'all', job_type: 'structured_sources_update', status: 'failed', result: { sources } })];
    await store.refresh();

    const state = tracker.updateAllState();
    expect(state).toMatchObject({ phase: 'partial_failure', progress: 67 });
    expect(state.message).toContain('2 of 3');
    expect(state.targets.dilirank.error).toBe('DILIrank unavailable');
  });

  it('cancels the combined job and shows a lost one as interrupted', async () => {
    startResponse = started('all', 'structured_sources_update');
    await tracker.startAll(REQUESTS);
    listed = [job({ job_id: 'all', job_type: 'structured_sources_update', stop_requested: true })];

    await tracker.cancelAll();

    expect(deletes).toEqual(['/api/jobs/all']);
    expect(tracker.updateAllState().cancelRequested).toBe(true);

    listed = [];
    await store.refresh();

    expect(tracker.updateAllState().phase).toBe('partial_failure');
    expect(tracker.updateAllState().targets.rxnav.status).toBe('interrupted');
    expect(tracker.targetState().rxnav.running).toBe(false);
  });
});

describe('InspectionUpdateJobResource', () => {
  const defaults: Record<string, Record<string, unknown>> = {
    livertox: { redownload: false, livertox_monograph_max_workers: 4 },
    rxnav: { force_full: false },
    terminology: { chembl_enabled: true },
    dilirank: { redownload: false },
  };

  function build() {
    const loaders = Object.fromEntries(
      ['rxnav', 'livertox', 'terminology', 'dilirank', 'rag'].map((target) => [
        target,
        vi.fn(async () => ({ target, defaults: defaults[target] ?? {}, summary: {}, read_only: false })),
      ]),
    ) as unknown as InspectionUpdateConfigLoaders;
    const tracker = {
      targetState: signal({ rxnav: IDLE, livertox: IDLE, terminology: IDLE, dilirank: IDLE, rag: IDLE }),
      updateAllState: signal({ phase: 'idle' }),
      start: vi.fn().mockResolvedValue(undefined),
      startAll: vi.fn().mockResolvedValue(undefined),
    };
    const resource = new InspectionUpdateJobResource(loaders, tracker as never, () => ' C:\\clinical-documents ');
    return { loaders, tracker, resource };
  }

  it('submits the edited options of the open source', async () => {
    const { tracker, resource } = build();

    await resource.open('dilirank');
    resource.setConfigValue('redownload', true);
    await resource.start();
    await resource.open('rag');
    await resource.start();

    expect(tracker.start.mock.calls).toEqual([
      [{ target: 'dilirank', payload: { redownload: true } }],
      [{ target: 'rag', payload: { documents_path: 'C:\\clinical-documents' } }],
    ]);
  });

  it('loads and submits the four structured configurations without RAG', async () => {
    const { loaders, tracker, resource } = build();

    await resource.openAll();
    resource.setConfigValueForTarget('livertox', 'redownload', true);
    await resource.startAll();
    resource.setIncludeTerminology(false);
    await resource.startAll();

    expect(loaders.rag).not.toHaveBeenCalled();
    expect(tracker.startAll.mock.calls[0][0].livertox.payload).toEqual({
      redownload: true,
      livertox_monograph_max_workers: 4,
    });
    expect(Object.keys(tracker.startAll.mock.calls[0][0])).not.toContain('rag');
    expect(tracker.startAll.mock.calls.map((call) => call[1])).toEqual([true, false]);
  });
});
