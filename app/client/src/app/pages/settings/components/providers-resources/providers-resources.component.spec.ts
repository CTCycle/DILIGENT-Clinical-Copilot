// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { ComponentFixture, TestBed } from '@angular/core/testing';
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from 'vitest';

import { ModelConfigStateResponse } from '../../../../core/models/types';
import { ModelConfigStateService } from '../../../../core/state/model-config-state.service';
import { JobMonitorService } from '../../../../core/services/job-monitor.service';
import { jsonResponse } from '../../../../core/testing/clinical-session-fixtures';
import { ProvidersResourcesComponent } from './providers-resources.component';

function statePayload(): ModelConfigStateResponse {
  return {
    local_models: [{
      name: 'qwen3:8b',
      description: 'local',
      family: 'qwen',
      available_in_ollama: true,
      recommended_for_local_extraction: false,
      recommended_rank: null,
    }],
    cloud_providers: [],
    local_catalog: { status: 'available', updated_at: null, message: null },
    ollama_seed: 42,
    rag_settings: {
      allow_local_filesystem_access: true,
      vector_collection_name: 'documents',
      chunk_size: 512,
      chunk_overlap: 64,
      embedding_batch_size: 8,
      vector_index_metric: 'cosine',
      vector_index_type: 'IVF_FLAT',
      vector_stream_batch_size: 1024,
      embedding_offline_mode: false,
    },
    embedding_runtime: { model_display_name: 'Embedding', model_revision: 'test', device: 'cpu', cache_status: 'ready', loaded: false },
    embedding_index: { status: 'ready', fingerprint: null, document_count: 0, chunk_count: 0, built_at: null },
    updated_at: null,
  };
}

describe('ProvidersResourcesComponent', () => {
  let fixture: ComponentFixture<ProvidersResourcesComponent>;
  let component: ProvidersResourcesComponent;
  let fetchSpy: MockInstance<typeof fetch>;

  const calls = (method: string) =>
    fetchSpy.mock.calls.filter(([, init]) => (init?.method ?? 'GET') === method);

  beforeEach(async () => {
    fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => {
      const body = init?.method === 'PUT'
        ? { ...JSON.parse(String(init.body)), updated_at: null }
        : statePayload();
      return jsonResponse(body);
    });
    await TestBed.configureTestingModule({ imports: [ProvidersResourcesComponent] }).compileComponents();
    fixture = TestBed.createComponent(ProvidersResourcesComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
    await vi.waitFor(() => expect(component.isLoading()).toBe(false));
    fixture.detectChanges();
  });

  afterEach(() => {
    fixture.destroy();
    vi.restoreAllMocks();
  });

  it('saves the global Ollama seed, blank meaning random, and rejects invalid values', async () => {
    expect(component.ollamaSeed()).toBe(42);
    await component.saveOllamaSeed('');
    expect(JSON.parse(String(calls('PUT')[0][1]?.body))).toEqual({ ollama_seed: null });
    expect(component.ollamaSeed()).toBeNull();

    await component.saveOllamaSeed('-3');
    expect(calls('PUT')).toHaveLength(1);
    expect(component.seedError()).toContain('non-negative');
  });

  it('does not save an invalid chunk overlap', async () => {
    component.setDraftRagNumber('chunk_overlap', '600');
    await component.saveRagSettings();

    expect(calls('PUT')).toHaveLength(0);
    expect(component.ragSettingsStatus()).toBe('Chunk overlap must be smaller than chunk size.');
  });

  it('does not overwrite saved index settings when left before the reload finishes', () => {
    // The shared state already holds values that differ from the defaults.
    const saved = statePayload();
    saved.rag_settings = { ...saved.rag_settings!, chunk_size: 2048 };
    TestBed.inject(ModelConfigStateService).setFromApiState(saved);
    const putsBefore = calls('PUT').length;
    const revisited = TestBed.createComponent(ProvidersResourcesComponent);
    revisited.detectChanges();
    expect(revisited.componentInstance.isRagDirty()).toBe(false);
    revisited.destroy();
    expect(calls('PUT')).toHaveLength(putsBefore);
  });

  it('shows a pull from the shared job store, so it survives leaving and returning', () => {
    TestBed.inject(JobMonitorService).track(
      { job_id: 'pull-1', job_type: 'ollama_pull', status: 'running', message: 'Pulling layers' },
      { resourceKey: 'ollama_pull:qwen3:8b' },
    );
    expect(component.isPulling()).toBe(true);
    expect(component.progressForModel('qwen3:8b')).toMatchObject({ message: 'Pulling layers' });

    fixture.destroy();
    fixture = TestBed.createComponent(ProvidersResourcesComponent);
    expect(fixture.componentInstance.progressForModel('qwen3:8b')).toMatchObject({ message: 'Pulling layers' });
    expect(fixture.componentInstance.progressForModel('other:1b')).toBeNull();
  });
});
