// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { TestBed } from '@angular/core/testing';
import { ActivatedRoute } from '@angular/router';
import { of } from 'rxjs';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { NotificationService } from '../../../core/services/notification.service';
import { OperationalSettingsPageComponent } from './operational-settings-page.component';

const GENERAL = { polling_interval: 1, llm_output_token_limit: 4096, max_concurrent_clinical_jobs: 1 };

function settingsResponse() {
  const values = { general: GENERAL, data: {}, integrations: {}, matching: {}, advanced: {} };
  return { values, defaults: values, source: 'database', environment_editable: false, updated_at: null };
}

describe('OperationalSettingsPageComponent', () => {
  afterEach(() => vi.restoreAllMocks());

  it('tells the user when a save started on leaving the page fails', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (_url, init) => (
      init?.method === 'PATCH'
        ? new Response(JSON.stringify({ detail: 'Database is locked' }), { status: 400 })
        : new Response(JSON.stringify(settingsResponse()), { status: 200 })
    ));
    await TestBed.configureTestingModule({
      imports: [OperationalSettingsPageComponent],
      providers: [{ provide: ActivatedRoute, useValue: { data: of({ settingsSection: 'general' }) } }],
    }).compileComponents();
    const fixture = TestBed.createComponent(OperationalSettingsPageComponent);
    const component = fixture.componentInstance;
    fixture.detectChanges();
    await vi.waitFor(() => expect(component.draft()).not.toBeNull());

    const field = component.fields().find((item) => item.key === 'polling_interval')!;
    component.updateField(field, 2);
    expect(component.canPersist()).toBe(true);
    fixture.destroy();

    const notifications = TestBed.inject(NotificationService);
    await vi.waitFor(() => expect(notifications.history().some((item) => item.tone === 'error')).toBe(true));
    expect(notifications.history()[0].message).toContain('Settings were not saved');
  });
});
