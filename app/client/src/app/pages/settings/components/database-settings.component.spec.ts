// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { TestBed } from '@angular/core/testing';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { DatabaseConfigurationState } from '../../../core/models/database-settings';
import { UnsavedChangesService } from '../../../core/services/unsaved-changes.service';
import { DatabaseSettingsComponent } from './database-settings.component';

const STATE: DatabaseConfigurationState = {
  configuration: {
    backend: 'sqlite',
    sqlite_path: 'a.db',
    engine: null,
    host: null,
    port: null,
    database_name: null,
    username: null,
    password_configured: false,
    ssl: false,
    ssl_ca: null,
    connect_timeout: 10,
    write_batch_size: 100,
    read_page_size: 100,
  },
  active_backend: 'sqlite',
  status: 'active',
  runtime_switching: true,
};

function json(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
}

describe('DatabaseSettingsComponent', () => {
  afterEach(() => vi.restoreAllMocks());

  async function create() {
    const testResponse: { resolve?: (value: Response) => void } = {};
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (url) => (
      String(url).endsWith('/test')
        ? new Promise<Response>((resolve) => { testResponse.resolve = resolve; })
        : json(STATE)
    ));
    await TestBed.configureTestingModule({ imports: [DatabaseSettingsComponent] }).compileComponents();
    const fixture = TestBed.createComponent(DatabaseSettingsComponent);
    fixture.detectChanges();
    await vi.waitFor(() => expect(fixture.componentInstance.loading()).toBe(false));
    return { fixture, component: fixture.componentInstance, testResponse };
  }

  it('flags edits that were not applied, so closing the window asks first', async () => {
    const { component } = await create();
    const unsaved = TestBed.inject(UnsavedChangesService);
    expect(unsaved.hasUnsaved()).toBe(false);

    component.patchConfiguration({ sqlite_path: 'b.db' });
    expect(unsaved.hasUnsaved()).toBe(true);
  });

  it('drops a connection test result when the form changed while it ran', async () => {
    const { component, testResponse } = await create();
    const testing = component.testConnection();
    await Promise.resolve();

    component.patchConfiguration({ sqlite_path: 'b.db' });
    testResponse.resolve!(json({ reachable: true, schema_ready: true, message: 'ok' }));
    await testing;

    expect(component.testResult()).toBeNull();
    expect(component.testing()).toBe(false);
  });
});
