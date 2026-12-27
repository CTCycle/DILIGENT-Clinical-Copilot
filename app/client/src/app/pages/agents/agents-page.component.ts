// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, DestroyRef, OnInit, computed, inject, signal } from '@angular/core';
import { Router, RouterLink } from '@angular/router';

import {
  LucideClipboardCheck,
  LucideFileCheck,
  LucideLock,
  LucidePencil,
  LucidePlus,
  LucideStar,
  LucideStethoscope,
} from '@lucide/angular';

import { Agent, CAPABILITIES, CAPABILITY_LABELS, Capability } from '../../core/models/agent-types';
import { NotificationService } from '../../core/services/notification.service';
import { AgentsStateService } from '../../core/state/agents-state.service';
import { formatAppDateTime } from '../../core/utils/date-formatting';
import { ConfirmDialogComponent } from '../../components/confirm-dialog/confirm-dialog.component';
import { OverflowMenuComponent, OverflowMenuItem } from '../../components/overflow-menu/overflow-menu.component';
import { TranslatePipe } from '../../core/i18n/translate.pipe';
import { t } from '../../core/i18n/i18n';

@Component({
  selector: 'app-agents-page',
  standalone: true,
  imports: [
    RouterLink,
    ConfirmDialogComponent,
    OverflowMenuComponent,
    LucideClipboardCheck,
    LucideFileCheck,
    LucideLock,
    LucidePencil,
    LucidePlus,
    LucideStar,
    LucideStethoscope,
    TranslatePipe,
  ],
  templateUrl: './agents-page.component.html',
  styleUrl: './agents-page.component.scss',
})
export class AgentsPageComponent implements OnInit {
  readonly state = inject(AgentsStateService);
  private readonly router = inject(Router);
  private readonly destroyRef = inject(DestroyRef);
  private readonly notifications = inject(NotificationService);

  readonly capabilities = CAPABILITIES;
  readonly capabilityLabels = CAPABILITY_LABELS;
  readonly search = signal('');
  readonly pendingDelete = signal<Agent | null>(null);
  readonly busy = signal(false);
  readonly message = signal('');
  readonly messageIsError = signal(false);

  readonly visibleAgents = computed(() => {
    const query = this.search().trim().toLowerCase();
    return this.state
      .agents()
      .filter((agent) => !query || this.state.displayName(agent).toLowerCase().includes(query))
      .sort((a, b) => Number(b.is_default) - Number(a.is_default) || a.name.localeCompare(b.name));
  });

  ngOnInit(): void {
    this.state.load({ force: true }).catch(() => undefined);
  }

  formatDate(value: string | null): string {
    return formatAppDateTime(value, t('agents.unknownDate'));
  }

  hasCapability(agent: Agent, capability: Capability): boolean {
    return agent.capabilities.includes(capability);
  }

  /** Why the action is unavailable for this agent, or null when it can run. */
  defaultBlockedReason(agent: Agent): string | null {
    if (agent.is_default) return t('agents.alreadyTheDefaultAgent');
    if (agent.is_archived) return t('agents.restoreThisAgentBeforeMakingIt');
    if (!agent.is_active) return t('agents.reactivateThisAgentBeforeMakingIt');
    return null;
  }

  defaultDescription(agent: Agent): string {
    if (!agent.capabilities.length) {
      return t('agents.eachWorkflowSelectsAnEligibleFallback');
    }
    const workflows = agent.capabilities.map((capability) => t(this.capabilityLabels[capability]));
    return t('agents.preferredForWorkflows', { workflows: workflows.join(', ') });
  }

  archiveBlockedReason(agent: Agent): string | null {
    return agent.is_default && !agent.is_archived
      ? t('agents.makeAnotherAgentTheDefaultBefore')
      : null;
  }

  deleteBlockedReason(agent: Agent): string | null {
    if (agent.is_default) return t('agents.theDefaultAgentCannotBeDeleted');
    if (agent.is_locked) return t('agents.unlockThisAgentBeforeDeletingIt');
    if (agent.reference_count > 0) {
      return t(agent.reference_count === 1 ? 'agents.usedByRunOne' : 'agents.usedByRunMany', { count: agent.reference_count });
    }
    return null;
  }

  menuItems(agent: Agent): OverflowMenuItem[] {
    return [
      { id: 'duplicate', label: t('agents.duplicate') },
      {
        id: 'default',
        label: agent.capabilities.length ? t('agents.setAsDefault') : t('agents.setAsDefaultWorkflowsNeedA'),
        reason: this.defaultBlockedReason(agent),
      },
      { id: 'lock', label: agent.is_locked ? t('agents.unlock') : t('agents.lock') },
      { id: 'archive', label: agent.is_archived ? t('agents.restore') : t('agents.archive'), reason: this.archiveBlockedReason(agent) },
      { id: 'delete', label: t('common.delete'), danger: true, reason: this.deleteBlockedReason(agent) },
    ];
  }

  onMenu(agent: Agent, action: string): void {
    switch (action) {
      case 'duplicate': void this.duplicate(agent); break;
      case 'default': void this.setDefault(agent); break;
      case 'lock': void this.toggleLock(agent); break;
      case 'archive': void this.toggleArchive(agent); break;
      case 'delete': this.pendingDelete.set(agent); break;
    }
  }

  edit(agent: Agent): void {
    void this.router.navigate(['/agents', agent.id]);
  }

  async duplicate(agent: Agent): Promise<void> {
    await this.run(() => this.state.duplicate(agent.id), t('agents.duplicated', { agent: this.state.displayName(agent) }));
  }

  async setDefault(agent: Agent): Promise<void> {
    const message = t('agents.isNowTheDefaultAgent', { agent: this.state.displayName(agent) });
    await this.run(
      () => this.state.setDefault(agent.id),
      agent.capabilities.length ? message : `${message} ${this.defaultDescription(agent)}`,
    );
  }

  async toggleLock(agent: Agent): Promise<void> {
    await this.run(
      () => this.state.setLifecycle(agent.id, { is_locked: !agent.is_locked }),
      t(agent.is_locked ? 'agents.unlockedAgent' : 'agents.lockedAgent', { agent: this.state.displayName(agent) }),
    );
  }

  async toggleArchive(agent: Agent): Promise<void> {
    await this.run(
      () => this.state.setLifecycle(agent.id, { is_archived: !agent.is_archived }),
      t(agent.is_archived ? 'agents.restoredAgent' : 'agents.archivedAgent', { agent: this.state.displayName(agent) }),
    );
  }

  async confirmDelete(): Promise<void> {
    const agent = this.pendingDelete();
    this.pendingDelete.set(null);
    if (agent) await this.run(() => this.state.remove(agent.id), t('agents.deleted', { agent: this.state.displayName(agent) }));
  }

  private async run<T>(action: () => Promise<T>, success: string): Promise<T | null> {
    if (this.busy()) return null;
    this.busy.set(true);
    this.message.set('');
    try {
      const result = await action();
      if (this.destroyRef.destroyed) {
        this.notifications.notify(success, 'success');
        return result;
      }
      this.messageIsError.set(false);
      this.message.set(success);
      return result;
    } catch (error) {
      const message = (error instanceof Error ? error.message : String(error)).replace(/^\[ERROR\]\s*/, '');
      if (this.destroyRef.destroyed) {
        this.notifications.notify(message, 'error');
        return null;
      }
      this.messageIsError.set(true);
      this.message.set(message);
      return null;
    } finally {
      this.busy.set(false);
    }
  }
}
