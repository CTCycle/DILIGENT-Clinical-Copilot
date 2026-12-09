// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { signal } from '@angular/core';
import { ComponentFixture, TestBed } from '@angular/core/testing';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { OllamaControl, SystemStatusResponse } from '../../core/services/system-status-api';
import { AgentsStateService } from '../../core/state/agents-state.service';
import { SystemStatusStateService } from '../../core/state/system-status-state.service';
import { StatusBarComponent } from './status-bar.component';

function control(overrides: Partial<OllamaControl>): OllamaControl {
  return { state: 'stopped', managed: false, can_start: true, can_stop: false, executable_found: true, error: null, ...overrides };
}

describe('StatusBarComponent local Ollama popover', () => {
  let fixture: ComponentFixture<StatusBarComponent>;

  async function open(ollama: OllamaControl): Promise<HTMLElement> {
    const status = signal<SystemStatusResponse | null>({
      providers: { active: 0, total: 0 },
      ollama: ollama.state === 'running' ? 'reachable' : 'unreachable',
      ollama_control: ollama,
      cpu_percent: null,
      ram: null,
      vram: null,
    });
    TestBed.configureTestingModule({
      imports: [StatusBarComponent],
      providers: [
        {
          provide: SystemStatusStateService,
          useValue: { status, connection: signal('connected'), start: vi.fn(), stop: vi.fn(), refresh: vi.fn() },
        },
        {
          provide: AgentsStateService,
          useValue: { status: signal('ready'), defaultAgent: signal(null), load: vi.fn() },
        },
      ],
    });
    fixture = TestBed.createComponent(StatusBarComponent);
    fixture.detectChanges();
    fixture.componentInstance.toggleLocal();
    fixture.detectChanges();
    return fixture.nativeElement as HTMLElement;
  }

  const action = (root: HTMLElement) => root.querySelector<HTMLButtonElement>('.local-action');

  afterEach(() => {
    fixture?.destroy();
    TestBed.resetTestingModule();
  });

  it.each<{
    name: string;
    ollama: Partial<OllamaControl>;
    label: RegExp | null;
    disabled?: boolean;
    detail?: string;
  }>([
    { name: 'offers Start when stopped', ollama: {}, label: /^Start$/, disabled: false },
    {
      name: 'disables the action while the backend reports starting',
      ollama: { state: 'starting', can_start: false },
      label: /Starting/,
      disabled: true,
    },
    {
      name: 'shows the error and a Retry action after a failed launch',
      ollama: { state: 'error', error: 'Ollama exited unexpectedly.' },
      label: /^Retry$/,
      detail: 'Ollama exited unexpectedly.',
    },
    {
      name: 'offers Stop only for a DILIGENT-managed running instance',
      ollama: { state: 'running', managed: true, can_start: false, can_stop: true },
      label: /^Stop$/,
    },
    {
      name: 'offers no action for an externally managed running instance',
      ollama: { state: 'running', can_start: false },
      label: null,
    },
  ])('$name', async ({ ollama, label, disabled, detail }) => {
    const root = await open(control(ollama));
    if (label === null) {
      expect(action(root)).toBeNull();
      return;
    }
    expect(action(root)?.textContent?.trim()).toMatch(label);
    if (disabled !== undefined) expect(action(root)?.disabled).toBe(disabled);
    if (detail) expect(root.querySelector('.local-detail')?.textContent).toContain(detail);
  });
});
