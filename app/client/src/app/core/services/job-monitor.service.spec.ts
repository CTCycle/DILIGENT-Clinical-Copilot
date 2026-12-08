// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { jsonResponse, sessionState } from '../testing/clinical-session-fixtures';
import { JobMonitorService, TRACKED_JOBS_STORAGE_KEY } from './job-monitor.service';
import { JobSummary } from './jobs-api';

function job(overrides: Partial<JobSummary> = {}): JobSummary {
  return {
    job_id: 'job-1',
    job_type: 'rag_update',
    session_id: null,
    resource_key: 'catalog:rag_update',
    status: 'running',
    progress: 10,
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

describe('JobMonitorService', () => {
  /** What the fake backend currently holds. */
  let instanceId: string;
  let listed: JobSummary[];
  let records: Map<string, JobSummary>;
  let offline: boolean;
  let requests: string[];
  let settled: JobSummary[];

  function createStore(): JobMonitorService {
    const store = TestBed.inject(JobMonitorService);
    store.settled$.subscribe((item) => settled.push(item));
    store.start();
    return store;
  }

  const poll = (ms = 1000) => vi.advanceTimersByTimeAsync(ms);

  beforeEach(() => {
    vi.useFakeTimers();
    sessionStorage.clear();
    instanceId = 'backend-1';
    listed = [];
    records = new Map();
    offline = false;
    requests = [];
    settled = [];
    TestBed.configureTestingModule({ providers: [provideRouter([])] });
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input);
      requests.push(url);
      if (offline) throw new TypeError('network down');
      if (url === '/api/jobs') return jsonResponse({ instance_id: instanceId, jobs: listed });
      if (url.endsWith('/status')) {
        return jsonResponse(sessionState({ session_id: 4, status: 'completed', version: 9 }));
      }
      const record = records.get(url.split('/').pop()!);
      return record ? jsonResponse(record) : jsonResponse({ detail: 'Job not found' }, 404);
    });
  });

  afterEach(() => {
    TestBed.resetTestingModule();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('reports each tracked job once when it settles, and ignores older history', async () => {
    listed = [job(), job({ job_id: 'old', status: 'failed', finished_at: 90 })];
    createStore();
    await poll(0);

    listed = [job({ status: 'completed', finished_at: 120 }), listed[1]];
    await poll();
    await poll(30_000);

    expect(settled.map((item) => [item.job_id, item.status])).toEqual([['job-1', 'completed']]);
  });

  it('keeps concurrent jobs independent and finds them by resource', async () => {
    const pull = (model: string, id: string) =>
      job({ job_id: id, job_type: 'ollama_pull', resource_key: `ollama_pull:${model}` });
    listed = [pull('a', 'pull-a'), pull('b', 'pull-b')];
    const store = createStore();
    await poll(0);

    listed = [pull('a', 'pull-a'), { ...pull('b', 'pull-b'), status: 'cancelled', finished_at: 130 }];
    await poll();

    expect(store.find('ollama_pull', { resourceKey: 'ollama_pull:a' })?.status).toBe('running');
    expect(store.find('ollama_pull', { resourceKey: 'ollama_pull:b' })?.status).toBe('cancelled');
    expect(settled.map((item) => item.job_id)).toEqual(['pull-b']);
  });

  it('shows a just-started job at once and reads its outcome when it was never listed', async () => {
    const store = createStore();
    await poll(0);

    store.track({ job_id: 'quick', job_type: 'rag_update', status: 'pending' });
    expect(store.find('rag_update')?.job_id).toBe('quick');

    records.set('quick', job({ job_id: 'quick', status: 'failed', error: 'No documents.' }));
    await poll();

    expect(settled.map((item) => [item.status, item.error])).toEqual([['failed', 'No documents.']]);
  });

  it('drops an interrupted entry when the backend lists the job again', async () => {
    const store = createStore();
    await poll(0);
    store.track({ job_id: 'late', job_type: 'rag_update', status: 'pending' });
    await poll();
    expect(store.find('rag_update')?.status).toBe('interrupted');

    listed = [job({ job_id: 'late' })];
    await poll(10_000);

    expect(store.jobs().map((item) => [item.job_id, item.status])).toEqual([['late', 'running']]);
  });

  it('keeps jobs through an outage and reports them interrupted after a backend restart', async () => {
    listed = [job()];
    const store = createStore();
    await poll(0);

    offline = true;
    await poll(120_000);
    expect(store.unavailable()).toBe(true);
    expect(store.activeJobs()).toHaveLength(1);
    expect(settled).toEqual([]);

    offline = false;
    instanceId = 'backend-2';
    listed = [];
    window.dispatchEvent(new Event('online'));
    await poll(0);

    expect(store.unavailable()).toBe(false);
    expect(store.activeJobs()).toEqual([]);
    expect(store.find('rag_update')?.status).toBe('interrupted');
    expect(settled.map((item) => item.status)).toEqual(['interrupted']);
  });

  it('reports a job lost across a page refresh and stores identifiers only', async () => {
    listed = [job({ message: 'Indexing notes', result: { warning: 'private' } })];
    createStore();
    await poll(0);
    const stored = sessionStorage.getItem(TRACKED_JOBS_STORAGE_KEY)!;
    expect(stored).not.toContain('Indexing notes');
    expect(stored).not.toContain('private');

    TestBed.resetTestingModule();
    TestBed.configureTestingModule({ providers: [provideRouter([])] });
    instanceId = 'backend-2';
    listed = [];
    createStore();
    await poll(0);

    expect(settled.map((item) => [item.job_id, item.status])).toEqual([['job-1', 'interrupted']]);
  });

  it('resolves an analysis that left the list from its persisted session', async () => {
    listed = [job({ job_id: 'session-4', job_type: 'clinical', session_id: 4, status: 'pending' })];
    createStore();
    await poll(0);

    instanceId = 'backend-2';
    listed = [];
    await poll();

    expect(requests).toContain('/api/clinical/sessions/4/status');
    expect(settled.map((item) => [item.session_id, item.status])).toEqual([[4, 'completed']]);
  });

  it('polls slowly once nothing is running', async () => {
    createStore();
    await poll(0);
    const before = requests.length;

    await poll(9_000);
    expect(requests.length).toBe(before);
    await poll(1_000);
    expect(requests.length).toBe(before + 1);
  });
});
