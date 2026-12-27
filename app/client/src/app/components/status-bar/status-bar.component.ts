// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, ElementRef, HostListener, OnDestroy, computed, inject, signal } from '@angular/core';

import { summarizeAgent } from '../../core/models/agent-types';
import { formatUnknownError } from '../../core/utils';
import { MemoryUsage, startOllama, stopOllama } from '../../core/services/system-status-api';
import { AgentsStateService } from '../../core/state/agents-state.service';
import { SystemStatusStateService } from '../../core/state/system-status-state.service';
import { TranslatePipe } from '../../core/i18n/translate.pipe';
import { t } from '../../core/i18n/i18n';

type LedState = 'ok' | 'warning' | 'error' | 'pending' | 'unknown';

type MemoryReading = { detail: string; percent: string };

const BYTES_PER_GB = 1024 ** 3;
const NOT_AVAILABLE = 'N/A';

function formatMemory(usage: MemoryUsage | null | undefined): MemoryReading | null {
  if (!usage || usage.total_bytes <= 0) {
    return null;
  }
  const used = (usage.used_bytes / BYTES_PER_GB).toFixed(1);
  const total = (usage.total_bytes / BYTES_PER_GB).toFixed(1);
  const percent = Math.round((usage.used_bytes / usage.total_bytes) * 100);
  return { detail: `${used}/${total} GB`, percent: `${percent}%` };
}

@Component({
  selector: 'app-status-bar',
  imports: [TranslatePipe],
  templateUrl: './status-bar.component.html',
  styleUrl: './status-bar.component.scss',
})
export class StatusBarComponent implements OnDestroy {
  private readonly state = inject(SystemStatusStateService);
  private readonly agents = inject(AgentsStateService);
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);
  readonly notAvailable = NOT_AVAILABLE;

  readonly backend = computed<{ led: LedState; label: string }>(() => {
    switch (this.state.connection()) {
      case 'connected':
        return { led: 'ok', label: t('shared.connected') };
      case 'disconnected':
        return { led: 'error', label: t('shared.disconnected') };
      default:
        return { led: 'pending', label: t('shared.checking') };
    }
  });

  readonly providers = computed(() => {
    const status = this.state.status();
    return status ? `${status.providers.active}` : NOT_AVAILABLE;
  });

  readonly providersTitle = computed(() => {
    const status = this.state.status();
    return status
      ? t('shared.ofCloudProvidersHaveAnActive', { active: status.providers.active, total: status.providers.total })
      : t('shared.providerAvailabilityIsUnknown');
  });

  readonly localControl = computed(() => this.state.status()?.ollama_control ?? null);

  readonly local = computed<{ led: LedState; label: string }>(() => {
    const status = this.state.status();
    if (this.ollamaBusy()) return { led: 'pending', label: t('shared.starting2') };
    if (status) {
      const control = status.ollama_control;
      switch (control.state) {
        case 'running':
          return { led: 'ok', label: t('shared.localRunning') };
        case 'starting':
          return { led: 'pending', label: t('shared.starting2') };
        case 'error':
          return { led: 'error', label: t('shared.error') };
        default:
          return control.can_start
            ? { led: 'warning', label: t('shared.stopped') }
            : { led: 'error', label: t('shared.unreachable') };
      }
    }
    return this.state.connection() === 'loading'
      ? { led: 'pending', label: t('shared.checking') }
      : { led: 'unknown', label: t('shared.unknown') };
  });

  readonly localStarting = computed(() => this.ollamaBusy() || this.localControl()?.state === 'starting');

  readonly localDetail = computed(() => {
    const control = this.localControl();
    if (this.localStarting()) return t('shared.launchingTheLocalOllamaServer');
    if (!control) return t('shared.statusUnavailableWhileTheBackendIs');
    if (control.state === 'running') {
      return control.managed ? t('shared.runningStartedByDiligent') : t('shared.runningManagedOutsideDiligent');
    }
    if (control.error) return control.error;
    if (!control.executable_found) return t('shared.ollamaIsNotInstalledOrNot');
    if (!control.can_start) return t('shared.ollamaIsConfiguredOnAnotherHost');
    return t('shared.ollamaIsNotRunning');
  });

  readonly ollamaBusy = signal(false);
  readonly ollamaMessage = signal<{ kind: 'success' | 'error'; text: string } | null>(null);
  readonly localOpen = signal(false);

  readonly modelsOpen = signal(false);

  /** Models configured on the default agent, one per workflow role. */
  readonly modelRoles = computed<{ role: string; model: string | null }[]>(() => {
    const agent = this.agents.defaultAgent();
    const models = agent ? summarizeAgent(agent) : null;
    const enabled = (capability: 'assessment' | 'revision' | 'timeline'): boolean =>
      !!agent && agent.capabilities.includes(capability);
    return [
      { role: t('shared.clinical'), model: enabled('assessment') ? (models?.clinicalModel ?? null) : null },
      { role: t('shared.textExtraction'), model: enabled('assessment') ? (models?.extractionModel ?? null) : null },
      { role: t('common.timeline'), model: enabled('timeline') ? (models?.timelineModel ?? null) : null },
      { role: t('common.revision'), model: enabled('revision') ? (models?.revisionModel ?? null) : null },
    ];
  });

  readonly models = computed<{ led: LedState; label: string }>(() => {
    const roles = this.modelRoles();
    const assigned = roles.filter((entry) => entry.model).length;
    if (assigned === roles.length) return { led: 'ok', label: t('shared.allAssigned') };
    return assigned > 0
      ? { led: 'warning', label: t('shared.partial') }
      : { led: 'error', label: t('shared.noneAssigned') };
  });

  readonly cpu = computed(() => {
    const value = this.state.status()?.cpu_percent;
    return typeof value === 'number' ? `${Math.round(value)}%` : NOT_AVAILABLE;
  });

  readonly ram = computed(() => formatMemory(this.state.status()?.ram));
  readonly vram = computed(() => formatMemory(this.state.status()?.vram));

  constructor() {
    this.state.start();
    if (this.agents.status() === 'idle') {
      this.agents.load().catch(() => undefined);
    }
  }

  toggleModels(): void {
    this.modelsOpen.update((open) => !open);
  }

  toggleLocal(): void {
    this.ollamaMessage.set(null);
    this.localOpen.update((open) => !open);
  }

  async startLocal(): Promise<void> {
    await this.runOllamaAction(() => startOllama(), t('shared.ollamaIsRunning'), true);
  }

  async stopLocal(): Promise<void> {
    await this.runOllamaAction(() => stopOllama(), t('shared.ollamaStopped'), false);
  }

  private async runOllamaAction(
    action: () => Promise<unknown>,
    success: string,
    showBusy: boolean,
  ): Promise<void> {
    this.ollamaMessage.set(null);
    this.ollamaBusy.set(showBusy);
    try {
      await action();
      this.ollamaMessage.set({ kind: 'success', text: success });
    } catch (error) {
      this.ollamaMessage.set({ kind: 'error', text: formatUnknownError(error, t('shared.ollamaActionFailed')) });
    } finally {
      this.ollamaBusy.set(false);
      await this.state.refresh();
    }
  }

  @HostListener('document:pointerdown', ['$event'])
  closeOnOutsidePointer(event: Event): void {
    const target = event.target as Node;
    const host = this.host.nativeElement;
    if (this.modelsOpen() && !host.querySelector('.models-anchor')?.contains(target)) {
      this.modelsOpen.set(false);
    }
    if (this.localOpen() && !host.querySelector('.local-anchor')?.contains(target)) {
      this.localOpen.set(false);
    }
  }

  @HostListener('document:keydown.escape')
  closeOnEscape(): void {
    this.modelsOpen.set(false);
    this.localOpen.set(false);
  }

  ngOnDestroy(): void {
    this.state.stop();
  }
}
