// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { ComponentFixture, TestBed } from '@angular/core/testing';
import { ActivatedRoute, Router, convertToParamMap, provideRouter } from '@angular/router';
import { of } from 'rxjs';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { Agent } from '../../core/models/agent-types';
import { NotificationService } from '../../core/services/notification.service';
import { AgentsStateService } from '../../core/state/agents-state.service';
import { makeAgent } from '../../core/testing/agent-fixtures';
import { AgentEditorComponent } from './agent-editor.component';

const json = (body: unknown, status = 200): Response =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });

describe('AgentEditorComponent', () => {
  let fixture: ComponentFixture<AgentEditorComponent>;
  let agents: Agent[];
  let putResponse: () => Response;
  let modelConfig: unknown;
  let nextConfig: unknown;
  let catalogOutcome: 'refreshed' | 'failed';
  let catalogCalls: string[];
  const fetchSpy = vi.fn();

  const el = (): HTMLElement => fixture.nativeElement;
  const flush = async (): Promise<void> => {
    for (let i = 0; i < 4; i++) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      fixture.detectChanges();
    }
  };
  const open = async (id: string): Promise<void> => {
    await TestBed.configureTestingModule({
      imports: [AgentEditorComponent],
      providers: [
        provideRouter([]),
        { provide: ActivatedRoute, useValue: { paramMap: of(convertToParamMap({ id })) } },
      ],
    }).compileComponents();
    fixture = TestBed.createComponent(AgentEditorComponent);
    fixture.detectChanges();
    await flush();
  };
  const button = (text: string): HTMLButtonElement =>
    Array.from(el().querySelectorAll<HTMLButtonElement>('button')).find(
      (b) => b.textContent?.trim() === text,
    )!;
  const tab = (label: string): HTMLButtonElement =>
    Array.from(el().querySelectorAll<HTMLButtonElement>('[role="tab"]')).find((t) =>
      t.textContent?.replace('Off', '').trim() === label,
    )!;
  const goTo = async (label: string): Promise<void> => {
    tab(label).click();
    await flush();
  };
  const nameInput = (): HTMLInputElement => el().querySelector<HTMLInputElement>('.overview input[type="text"]')!;
  const capabilitySwitch = (): HTMLInputElement => el().querySelector<HTMLInputElement>('.capability-head input[role="switch"]')!;
  const lifecycleSwitch = (label: string): HTMLInputElement =>
    el().querySelector<HTMLInputElement>(`.lifecycle input[aria-label="${label}"]`)!;
  const type = async (input: HTMLInputElement, value: string): Promise<void> => {
    input.value = value;
    input.dispatchEvent(new Event('input'));
    await flush();
  };

  beforeEach(() => {
    modelConfig = { local_models: [], cloud_providers: [] };
    nextConfig = undefined;
    catalogOutcome = 'refreshed';
    catalogCalls = [];
    agents = [makeAgent('a1', { is_default: true, name: 'Main', current_revision: 3 }), makeAgent('a2', { name: 'Spare' })];
    putResponse = () => json({ ...agents[1], current_revision: 2, name: 'Renamed' });
    fetchSpy.mockReset().mockImplementation(async (url: string, init?: RequestInit) => {
      const target = String(url);
      if (init?.method === 'PUT' && target.endsWith('/lifecycle')) {
        const body = JSON.parse(String(init.body));
        return json({ ...agents[1], ...body, editable: !(body.is_locked ?? false) });
      }
      if (init?.method === 'PUT') return putResponse();
      if (init?.method === 'POST' && target.endsWith('/agents')) {
        return json(makeAgent('new1', { name: JSON.parse(String(init.body)).name }), 201);
      }
      if (target.includes('/catalogs/')) {
        const provider = target.split('/catalogs/')[1].split('/')[0];
        catalogCalls.push(`${init?.method} ${provider}`);
        return json({
          catalog_provider: provider,
          outcome: catalogOutcome,
          error: catalogOutcome === 'failed' ? 'boom' : null,
          state: nextConfig ?? modelConfig,
        });
      }
      if (target.includes('/revisions')) return json({ revisions: [agents[1].revision] });
      if (target.includes('/agents')) return json({ agents });
      return json(modelConfig);
    });
    vi.stubGlobal('fetch', fetchSpy);
  });

  afterEach(() => vi.unstubAllGlobals());

  it('edits an existing agent through four tabs with no validation UI', async () => {
    await open('a2');
    expect(Array.from(el().querySelectorAll('[role="tab"]')).map((t) => t.textContent?.trim())).toEqual([
      'Overview',
      'DILI Assessment',
      'DILI Report Review',
      'Timeline',
    ]);
    expect(nameInput().value).toBe('Spare');
    expect(el().textContent).toContain('Revision 1');
    expect(el().textContent).not.toContain('Agent validation');
    expect(el().textContent).not.toContain('Check readiness');
    expect(el().querySelector('app-assessment-sections')).toBeNull();
    await goTo('DILI Assessment');
    expect(el().querySelector('app-assessment-sections')).not.toBeNull();
    await goTo('DILI Report Review');
    expect(el().querySelector('app-revision-sections')).not.toBeNull();
    await goTo('Timeline');
    expect(el().querySelector('app-timeline-sections')).not.toBeNull();
  });

  it('saves edits with expected_revision and shows the new revision', async () => {
    await open('a2');
    expect(button('Save').disabled).toBe(true);
    await type(nameInput(), 'Renamed');
    expect(el().textContent).toContain('Unsaved changes');
    button('Save').click();
    await flush();
    const put = fetchSpy.mock.calls.find(([, init]) => init?.method === 'PUT')!;
    const body = JSON.parse(put[1].body);
    expect(body.expected_revision).toBe(1);
    expect(body.name).toBe('Renamed');
    expect(body.configuration.schema_version).toBe(4);
    expect(el().textContent).toContain('Saved as revision 2');
  });

  it('shows a reload prompt when the server reports a stale revision', async () => {
    putResponse = () => {
      agents[1] = { ...agents[1], current_revision: 2 };
      return json({ detail: 'stale' }, 409);
    };
    await open('a2');
    await type(nameInput(), 'Renamed');
    button('Save').click();
    await flush();
    expect(el().textContent).toContain('changed elsewhere');
    expect(button('Reload')).toBeTruthy();
    expect(nameInput().value).toBe('Renamed');
  });

  it('explains a lifecycle conflict instead of claiming the agent changed', async () => {
    putResponse = () => json({ detail: 'Unlock the agent before editing it.' }, 409);
    await open('a2');
    await type(nameInput(), 'Renamed');
    button('Save').click();
    await flush();
    expect(el().textContent).not.toContain('changed elsewhere');
    expect(el().textContent).toContain('Unlock the agent before editing it.');
  });

  it('keeps unsaved edits when a newer revision arrives from elsewhere', async () => {
    await open('a2');
    await type(nameInput(), 'Draft');
    agents[1] = { ...agents[1], current_revision: 2, name: 'Remote' };
    await TestBed.inject(AgentsStateService).load({ force: true });
    await flush();
    expect(nameInput().value).toBe('Draft');
    expect(el().textContent).toContain('changed elsewhere');
  });

  it('keeps edits across tabs and saves every section together', async () => {
    await open('a2');
    await type(nameInput(), 'Renamed');
    await goTo('DILI Report Review');
    const notes = (): HTMLTextAreaElement => el().querySelector<HTMLTextAreaElement>('app-revision-sections textarea')!;
    notes().value = 'Dates first';
    notes().dispatchEvent(new Event('input'));
    await flush();

    await goTo('Timeline');
    capabilitySwitch().checked = false;
    capabilitySwitch().dispatchEvent(new Event('change'));
    await flush();
    expect(el().querySelector('.capability-state')!.textContent).toContain('Disabled');
    expect(tab('Timeline').textContent).toContain('Off');

    await goTo('DILI Assessment');
    expect(el().querySelector('.capability-state')!.textContent).toContain('Enabled');
    await goTo('Overview');
    expect(nameInput().value).toBe('Renamed');
    await goTo('DILI Report Review');
    expect(notes().value).toBe('Dates first');

    button('Save').click();
    await flush();
    const body = JSON.parse(fetchSpy.mock.calls.find(([, init]) => init?.method === 'PUT')![1].body);
    expect(body.name).toBe('Renamed');
    expect(body.configuration.timeline.enabled).toBe(false);
    expect(body.configuration.revision.instructions.custom_instructions).toBe('Dates first');
    expect(body.configuration.assessment.enabled).toBe(true);
    expect(body.configuration.revision.enabled).toBe(true);
  });

  it('is read-only while locked and lets the lock be lifted from the Overview tab', async () => {
    agents[1] = makeAgent('a2', { name: 'Spare', is_locked: true, editable: false });
    await open('a2');
    expect(el().textContent).toContain('This agent is locked');
    expect(nameInput().disabled).toBe(true);
    expect(el().querySelector('.editor-context')!.textContent).toContain('Read-only · locked');
    await goTo('Timeline');
    expect(capabilitySwitch().disabled).toBe(true);
    expect(el().querySelector<HTMLFieldSetElement>('app-timeline-sections fieldset')!.disabled).toBe(true);
    await goTo('Overview');
    expect(button('Save').disabled).toBe(true);
    // The unlock control itself is never blocked by the lock.
    expect(lifecycleSwitch('Locked').disabled).toBe(false);

    const unlock = lifecycleSwitch('Locked');
    unlock.checked = false;
    unlock.dispatchEvent(new Event('change'));
    await flush();
    const put = fetchSpy.mock.calls.find(([url]) => String(url).endsWith('/lifecycle'))!;
    expect(JSON.parse(put[1].body)).toEqual({ is_locked: false });
    expect(el().textContent).not.toContain('This agent is locked');
  });

  it('keeps reactivate and restore reachable for inactive and archived agents, but protects the default', async () => {
    agents[1] = makeAgent('a2', { is_active: false, is_archived: true, editable: false });
    await open('a2');
    expect(el().textContent).toContain('This agent is archived');
    expect(lifecycleSwitch('Active').disabled).toBe(false);
    expect(lifecycleSwitch('Archived').disabled).toBe(false);
  });

  it('prevents the default agent from being deactivated or archived', async () => {
    agents[1] = makeAgent('a2', { is_default: true });
    await open('a2');
    expect(lifecycleSwitch('Active').disabled).toBe(true);
    expect(lifecycleSwitch('Archived').disabled).toBe(true);
  });

  it('restores a refused lifecycle switch and reloads the agent state', async () => {
    await open('a2');
    fetchSpy.mockImplementationOnce(async () =>
      json({ detail: 'Choose another default agent before deactivating or archiving this one.' }, 409),
    );
    const archive = lifecycleSwitch('Archived');
    archive.checked = true;
    archive.dispatchEvent(new Event('change'));
    await flush();
    expect(lifecycleSwitch('Archived').checked).toBe(false);
    expect(el().textContent).toContain('Choose another default agent');
    const reloads = fetchSpy.mock.calls.filter(([url, init]) => String(url).includes('/agents?') && init?.method === 'GET');
    expect(reloads.length).toBeGreaterThan(1);
  });

  it('reports a failed load instead of claiming the agent no longer exists', async () => {
    fetchSpy.mockImplementation(async (url: string) =>
      String(url).includes('/agents') ? json({ detail: 'Service is busy.' }, 503) : json(modelConfig),
    );
    await open('a2');
    expect(el().textContent).not.toContain('This agent no longer exists');
    expect(button('Retry')).toBeTruthy();
  });

  it('creates a new active, unlocked agent from the default configuration', async () => {
    await open('new');
    expect(el().querySelector('h1')!.textContent).toContain('New agent');
    expect(el().querySelector('.lifecycle')).toBeNull();
    expect(button('Create agent').disabled).toBe(false);
    await type(nameInput(), 'Fresh');
    button('Create agent').click();
    await flush();
    const post = fetchSpy.mock.calls.find(([, init]) => init?.method === 'POST')!;
    const body = JSON.parse(post[1].body);
    expect(body.name).toBe('Fresh');
    expect(body.configuration.assessment.enabled).toBe(true);
    expect(body.configuration.revision.enabled).toBe(true);
    expect(body.configuration.timeline.enabled).toBe(true);
  });

  it('does not pull the user back after leaving while a create was running', async () => {
    await open('new');
    await type(nameInput(), 'Fresh');
    const router = TestBed.inject(Router);
    const navigate = vi.spyOn(router, 'navigate');
    button('Create agent').click();
    fixture.destroy();
    await new Promise((resolve) => setTimeout(resolve, 50));

    expect(fetchSpy.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(true);
    expect(navigate).not.toHaveBeenCalled();
    expect(TestBed.inject(NotificationService).history()[0]?.message).toContain('was created');
  });

  it('blocks create with validation errors from the shared form rules', async () => {
    await open('new');
    await type(nameInput(), '');
    expect(el().textContent).toContain('Name is required.');
    expect(button('Create agent').disabled).toBe(true);
  });

  it('offers a single custom-instructions field and a report template section', async () => {
    await open('a2');
    await goTo('DILI Assessment');
    const section = el().querySelector('app-assessment-sections')!;
    expect(section.querySelectorAll('textarea').length).toBe(1);
    expect(section.textContent).toContain('Custom instructions');
    expect(section.textContent).not.toContain('Extraction guidance');
    expect(section.textContent).toContain('Not configured');
  });

  it('uploads a template into the editor, lets it be edited, clears it and saves typed text', async () => {
    await open('a2');
    await goTo('DILI Assessment');
    const field = el().querySelector('app-report-template-field')!;
    const picker = field.querySelector<HTMLInputElement>('input[type="file"]')!;
    const file = new File(['# Report\n## Findings'], 'layout.md', { type: 'text/markdown' });
    Object.defineProperty(picker, 'files', { value: [file], configurable: true });
    picker.dispatchEvent(new Event('change'));
    await flush();
    expect(field.textContent).toContain('Configured');
    expect(field.textContent).toContain('layout.md');
    const editor = (): HTMLTextAreaElement => field.querySelector<HTMLTextAreaElement>('textarea')!;
    expect(editor().value).toContain('## Findings');
    editor().value = '# Report\n## Findings\n## Plan';
    editor().dispatchEvent(new Event('input'));
    await flush();
    expect(field.textContent).toContain('layout.md');
    button('Clear').click();
    await flush();
    expect(field.textContent).toContain('Not configured');
    button('Write').click();
    await flush();
    editor().value = '# Typed';
    editor().dispatchEvent(new Event('input'));
    await flush();
    button('Save').click();
    await flush();
    const put = fetchSpy.mock.calls.find(([, init]) => init?.method === 'PUT')!;
    expect(JSON.parse(put[1].body).configuration.assessment.report_template).toEqual({
      file_name: 'template.md',
      format: 'md',
      content: '# Typed',
    });
  });

  it('toggles the template editor with the Write button', async () => {
    await open('a2');
    await goTo('DILI Assessment');
    const write = (): HTMLButtonElement => button('Write');
    expect(write().getAttribute('aria-pressed')).toBe('false');
    write().click();
    await flush();
    expect(write().getAttribute('aria-pressed')).toBe('true');
    expect(write().classList.contains('is-active')).toBe(true);
    write().click();
    await flush();
    expect(write().getAttribute('aria-pressed')).toBe('false');
  });

  it('keeps Report Review to one instructions field and one model, and Timeline to a model only', async () => {
    await open('a2');
    await goTo('DILI Report Review');
    const review = el().querySelector('app-revision-sections')!;
    expect(review.querySelectorAll('textarea').length).toBe(1);
    expect(review.querySelectorAll('input[type="checkbox"], input[type="number"]').length).toBe(0);
    expect(review.querySelectorAll('app-agent-model-field').length).toBe(1);
    expect(review.querySelector('select[aria-label="Review model model"]')).not.toBeNull();
    const notes = review.querySelector<HTMLTextAreaElement>('textarea')!;
    await type(notes as unknown as HTMLInputElement, 'Check dates');
    await goTo('Timeline');
    const timeline = el().querySelector('app-timeline-sections')!;
    expect(timeline.querySelectorAll('textarea').length).toBe(0);
    expect(timeline.querySelectorAll('app-agent-model-field').length).toBe(1);
    button('Save').click();
    await flush();
    const put = fetchSpy.mock.calls.find(([, init]) => init?.method === 'PUT')!;
    expect(JSON.parse(put[1].body).configuration.revision.instructions.custom_instructions).toBe('Check dates');
  });

  it('rejects unsupported template files', async () => {
    await open('a2');
    await goTo('DILI Assessment');
    const picker = el().querySelector<HTMLInputElement>('app-report-template-field input[type="file"]')!;
    Object.defineProperty(picker, 'files', { value: [new File(['x'], 'layout.pdf')], configurable: true });
    picker.dispatchEvent(new Event('change'));
    await flush();
    expect(el().querySelector('app-report-template-field')!.textContent).toContain('Unsupported file type');
  });

  const sampleConfig = (extra: object = {}) => ({
    local_models: [
      { name: 'qwen3', available_in_ollama: true },
      { name: 'not-installed', available_in_ollama: false },
    ],
    local_catalog: { status: 'available', message: null },
    cloud_providers: [
      { id: 'openai', display_name: 'OpenAI', catalog_status: 'available', models: [{ id: 'gpt-x' }, { id: 'gpt-y' }] },
      { id: 'gemini', display_name: 'Gemini', catalog_status: 'authentication_required', catalog_message: 'Add a Gemini key.', models: [] },
    ],
    ...extra,
  });
  const modelSelects = (card: number): HTMLSelectElement[] =>
    Array.from(el().querySelectorAll('.model-column')[card].querySelectorAll<HTMLSelectElement>('select'));
  const optionTexts = (select: HTMLSelectElement) => Array.from(select.options).map((o) => o.textContent?.trim());

  it('populates model dropdowns per provider and never substitutes a model on provider switch', async () => {
    modelConfig = sampleConfig();
    await open('a2');
    await goTo('DILI Assessment');
    expect(optionTexts(modelSelects(0)[1])).toEqual(['gpt-x', 'gpt-y']);
    expect(modelSelects(1)[1].value).toBe('qwen3');
    const provider = modelSelects(0)[0];
    provider.value = 'ollama';
    provider.dispatchEvent(new Event('change'));
    await flush();
    const switched = modelSelects(0)[1];
    expect(optionTexts(switched)).toEqual(['Select a model', 'qwen3']);
    expect(el().textContent).toContain('Clinical model: choose a provider and a model.');
  });

  it('keeps a saved model that is not in the catalog selected and explains why', async () => {
    modelConfig = sampleConfig({
      cloud_providers: [{ id: 'openai', display_name: 'OpenAI', catalog_status: 'available', models: [{ id: 'gpt-z' }] }],
    });
    await open('a2');
    await goTo('DILI Assessment');
    const model = modelSelects(0)[1];
    expect(optionTexts(model)).toEqual(['gpt-z', 'gpt-x (not in catalog)']);
    expect(model.value).toBe('gpt-x');
    expect(el().querySelectorAll('.model-column')[0].textContent).toContain('not in the provider');
  });

  it('loads a never-loaded provider catalog on open and refreshes all used providers once', async () => {
    modelConfig = sampleConfig({
      cloud_providers: [{ id: 'openai', display_name: 'OpenAI', catalog_status: 'not_loaded', models: [] }],
    });
    nextConfig = sampleConfig();
    await open('a2');
    await goTo('DILI Assessment');
    expect(catalogCalls).toEqual(['POST openai']);
    expect(optionTexts(modelSelects(0)[1])).toEqual(['gpt-x', 'gpt-y']);
    catalogCalls.length = 0;
    button('Refresh models').click();
    await flush();
    expect(catalogCalls.sort()).toEqual(['POST ollama', 'POST openai']);
    expect(el().textContent).toContain('Models updated.');
  });

  it('reports a refresh failure and distinguishes providers that need credentials', async () => {
    modelConfig = sampleConfig();
    catalogOutcome = 'failed';
    await open('a2');
    await goTo('DILI Assessment');
    button('Refresh models').click();
    await flush();
    expect(el().querySelector('.section-head')!.textContent).toContain('boom');
    const provider = modelSelects(0)[0];
    provider.value = 'gemini';
    provider.dispatchEvent(new Event('change'));
    await flush();
    const column = el().querySelectorAll('.model-column')[0];
    const note = column.querySelector('.model-note')!;
    expect(note.textContent).toContain('Add a Gemini key.');
    expect(note.closest('label')).toBeNull();
    expect(modelSelects(0)[1].closest('label')!.contains(note)).toBe(false);
    expect(modelSelects(0)[1].getAttribute('aria-describedby')).toBe(note.id);
  });

  it('disables hybrid weights when hybrid search is off and offers no extraction overrides', async () => {
    modelConfig = sampleConfig();
    await open('a2');
    await goTo('DILI Assessment');
    expect(el().querySelectorAll('.stage-tile').length).toBe(0);
    const weight = (): HTMLInputElement => el().querySelector<HTMLInputElement>('.strategy input[type="number"]')!;
    expect(weight().disabled).toBe(false);
    el().querySelectorAll<HTMLInputElement>('.strategy-head input')[0].click();
    await flush();
    expect(weight().disabled).toBe(true);
  });
});
