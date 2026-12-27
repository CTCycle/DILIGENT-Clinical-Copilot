// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Component, DestroyRef, OnInit, computed, effect, inject, signal, untracked } from '@angular/core';
import { ActivatedRoute, Router, RouterLink } from '@angular/router';

import { LucideArrowLeft } from '@lucide/angular';

import {
  Agent,
  AgentConfig,
  AgentLifecycleRequest,
  AgentRevision,
  CAPABILITY_LABELS,
  Capability,
} from '../../core/models/agent-types';
import { ApiHttpError } from '../../core/services/http-api';
import { NotificationService } from '../../core/services/notification.service';
import { UnsavedChangesService } from '../../core/services/unsaved-changes.service';
import { AgentsStateService } from '../../core/state/agents-state.service';
import { ModelConfigStateService } from '../../core/state/model-config-state.service';
import { formatAppDateTime } from '../../core/utils/date-formatting';
import { ConfirmDialogComponent } from '../../components/confirm-dialog/confirm-dialog.component';
import {
  DESCRIPTION_MAX_LENGTH,
  ModelCatalog,
  NAME_MAX_LENGTH,
  ProviderOption,
  defaultNewAgentConfig,
  validateAgentDraft,
} from './agent-form';
import { AssessmentSectionsComponent } from './assessment-sections.component';
import { RevisionSectionsComponent } from './revision-sections.component';
import { TimelineSectionsComponent } from './timeline-sections.component';
import { TranslatePipe } from '../../core/i18n/translate.pipe';
import { MessageKey, t } from '../../core/i18n/i18n';

type EditorTab = 'overview' | Capability;
const TABS: ReadonlyArray<{ id: EditorTab; label: MessageKey }> = [
  { id: 'overview', label: 'agents.overview' },
  { id: 'assessment', label: CAPABILITY_LABELS.assessment },
  { id: 'revision', label: CAPABILITY_LABELS.revision },
  { id: 'timeline', label: CAPABILITY_LABELS.timeline },
];

const stripPrefix = (message: string): string => message.replace(/^\[ERROR\]\s*/, '');

/**
 * Shared create/edit page for one agent: an Overview tab and one tab per independently
 * enabled capability. All tabs edit the same draft; explicit save; lifecycle changes apply
 * immediately and are never blocked by the lock they may be lifting.
 */
@Component({
  selector: 'app-agent-editor',
  standalone: true,
  imports: [
    RouterLink,
    ConfirmDialogComponent,
    AssessmentSectionsComponent,
    RevisionSectionsComponent,
    TimelineSectionsComponent,
    LucideArrowLeft,
    TranslatePipe,
  ],
  styleUrls: ['./agent-sections.scss', './agent-editor.component.scss'],
  templateUrl: './agent-editor.component.html',
})
export class AgentEditorComponent implements OnInit {
  private readonly agents = inject(AgentsStateService);
  private readonly modelConfig = inject(ModelConfigStateService);
  private readonly route = inject(ActivatedRoute);
  private readonly router = inject(Router);

  readonly labels = CAPABILITY_LABELS;
  readonly tabs = TABS;
  readonly activeTab = signal<EditorTab>('overview');
  readonly routeId = signal<string | null>(null);
  /** True for `/agents/new`: nothing is persisted until the first save. */
  readonly creating = computed(() => this.routeId() === 'new');
  readonly agent = computed<Agent | null>(() => {
    const id = this.routeId();
    return id && id !== 'new' ? this.agents.byId(id) : null;
  });
  readonly displayName = computed(() => {
    const agent = this.agent();
    return agent && this.name() === agent.name ? this.agents.displayName(agent) : this.name();
  });
  readonly agentsError = computed(() => stripPrefix(this.agents.error() ?? t('agents.agentsCouldNotBeLoaded')));
  readonly loadState = computed<'loading' | 'ready' | 'error' | 'missing' | 'no-seed'>(() => {
    if (this.agents.status() === 'idle' || this.agents.status() === 'loading') {
      return this.agents.all().length ? 'ready' : 'loading';
    }
    // A failed load is not proof that the agent is gone.
    if (this.agents.status() === 'error' && !this.agents.all().length) return 'error';
    if (this.creating()) return this.seed() ? 'ready' : 'no-seed';
    return this.agent() ? 'ready' : 'missing';
  });
  private readonly seed = computed(() => this.agents.defaultAgent() ?? this.agents.all()[0] ?? null);

  readonly name = signal('');
  readonly description = signal('');
  readonly config = signal<AgentConfig | null>(null);
  private readonly baseline = signal('');
  readonly baseRevision = signal(0);

  readonly saving = signal(false);
  readonly saveError = signal('');
  readonly conflict = signal(false);
  readonly savedNotice = signal('');
  readonly lifecycleBusy = signal(false);
  readonly lifecycleError = signal('');
  readonly revisions = signal<AgentRevision[]>([]);
  readonly leavePrompt = signal<((leave: boolean) => void) | null>(null);

  readonly nameLimit = NAME_MAX_LENGTH;
  readonly descriptionLimit = DESCRIPTION_MAX_LENGTH;
  readonly dirty = computed(() => this.snapshot() !== this.baseline());
  /** New agents are always editable; saved agents follow the server lifecycle rule. */
  readonly editable = computed(() => (this.creating() ? true : (this.agent()?.editable ?? false)));
  readonly readOnlyReason = computed(() => {
    const agent = this.agent();
    if (!agent || agent.editable) return '';
    if (agent.is_archived) return t('agents.thisAgentIsArchivedRestoreIt');
    if (!agent.is_active) return t('agents.thisAgentIsInactiveReactivateIt');
    return t('agents.thisAgentIsLockedUnlockIt');
  });
  /** Short editing-context label shown in the header next to the active tab. */
  readonly stateLabel = computed(() => {
    const agent = this.agent();
    if (this.creating() || agent?.editable) return t('agents.editable');
    if (agent?.is_archived) return t('agents.readOnlyArchived');
    if (agent && !agent.is_active) return t('agents.readOnlyInactive');
    return t('agents.readOnlyLocked');
  });
  readonly capability = computed<Capability | null>(() => {
    const tab = this.activeTab();
    return tab === 'overview' ? null : tab;
  });
  readonly activeTabLabel = computed(() => t(TABS.find((tab) => tab.id === this.activeTab())!.label));
  readonly canSave = computed(
    () => !!this.config() && (this.creating() || this.dirty()) && this.errors().length === 0 && this.editable(),
  );
  readonly errors = computed(() => {
    const config = this.config();
    return config ? validateAgentDraft(this.name(), this.description(), config) : [];
  });

  readonly providerOptions = computed<ProviderOption[]>(() => [
    { value: 'ollama', label: t('agents.ollamaLocal') },
    ...(this.modelConfig.data()?.cloud_providers ?? []).map((p) => ({
      value: p.id,
      label: p.display_name,
    })),
  ]);
  readonly catalog = computed<ModelCatalog>(() => {
    const data = this.modelConfig.data();
    const entries: Array<[string, string[]]> = [
      ['ollama', (data?.local_models ?? []).filter((model) => model.available_in_ollama).map((model) => model.name)],
      ...(data?.cloud_providers ?? []).map((p): [string, string[]] => [p.id, p.models.map((m) => m.id)]),
    ];
    return Object.fromEntries(entries);
  });

  private revisionsRequest = 0;
  private lastResetKey = '';
  private resetAgentId = '';

  private readonly destroyRef = inject(DestroyRef);
  private readonly notifications = inject(NotificationService);

  constructor() {
    // Closing or reloading the tab with unsaved edits asks first.
    inject(UnsavedChangesService).track(() => this.dirty() && !this.saving());
    effect(() => {
      const state = this.loadState();
      const agent = this.agent();
      const creating = this.creating();
      const key = `${state}:${creating ? 'new' : (agent?.id ?? '')}:${agent?.current_revision ?? 0}`;
      if (state !== 'ready' || key === this.lastResetKey) return;
      this.lastResetKey = key;
      untracked(() => {
        // A newer revision of the agent being edited must not wipe unsaved edits.
        if (
          !creating &&
          agent?.id === this.resetAgentId &&
          agent.current_revision !== this.baseRevision() &&
          this.dirty() &&
          !this.saving()
        ) {
          this.conflict.set(true);
          return;
        }
        if (creating) this.resetForCreate();
        else if (agent) this.reset(agent);
      });
    });
    // Cloud catalogs are cache-only on the server: load any never-loaded provider the draft uses.
    effect(() => {
      this.modelConfig.data();
      const config = this.config();
      if (!config) return;
      const refs = [
        config.assessment.models.extraction,
        config.assessment.models.clinical,
        config.revision.models.planning,
        config.timeline.model,
      ];
      const providers = refs.flatMap((ref) => (ref?.provider ? [ref.provider] : []));
      untracked(() => void this.modelConfig.ensureCatalogs(providers));
    });
    this.modelConfig.load().catch(() => undefined);
  }

  ngOnInit(): void {
    this.route.paramMap.subscribe((params) => {
      this.lastResetKey = '';
      this.resetAgentId = '';
      this.routeId.set(params.get('id'));
    });
    this.agents.load({ force: true }).catch(() => undefined);
  }

  formatDate(value: string | null | undefined): string {
    return value ? formatAppDateTime(value, t('agents.unknownDate')) : t('agents.notSavedYet');
  }

  summary(capability: Capability): string {
    const config = this.config();
    if (!config) return '';
    const ref =
      capability === 'assessment'
        ? config.assessment.models.clinical
        : capability === 'revision'
          ? config.revision.models.planning
          : config.timeline.model;
    return ref.model ? `${ref.provider} / ${ref.model}` : t('agents.noModelSelected');
  }

  setCapabilityEnabled(capability: Capability, enabled: boolean): void {
    this.update((draft) => (draft[capability].enabled = enabled));
  }

  setAssessment(value: AgentConfig['assessment']): void {
    this.update((draft) => (draft.assessment = { ...value, enabled: draft.assessment.enabled }));
  }

  setRevision(value: AgentConfig['revision']): void {
    this.update((draft) => (draft.revision = { ...value, enabled: draft.revision.enabled }));
  }

  setTimeline(value: AgentConfig['timeline']): void {
    this.update((draft) => (draft.timeline = { ...value, enabled: draft.timeline.enabled }));
  }

  setName(value: string): void {
    this.name.set(value);
    this.savedNotice.set('');
  }

  setDescription(value: string): void {
    this.description.set(value);
    this.savedNotice.set('');
  }

  async save(): Promise<void> {
    const config = this.config();
    if (!config || this.saving() || !this.canSave()) return;
    this.saving.set(true);
    this.saveError.set('');
    this.conflict.set(false);
    try {
      if (this.creating()) {
        const created = await this.agents.create(this.name().trim(), this.description(), config);
        // The user may have left while the request ran: tell them, but do not pull them back here.
        if (this.destroyRef.destroyed) {
          this.notifications.notify(t('agents.agentWasCreated', { created: created.name }), 'success');
          return;
        }
        this.reset(created);
        await this.router.navigate(['/agents', created.id], { replaceUrl: true });
        this.savedNotice.set(t('agents.agentCreated'));
        return;
      }
      const saved = await this.agents.save(
        this.agent()!.id,
        this.baseRevision(),
        this.name().trim(),
        this.description(),
        config,
      );
      if (this.destroyRef.destroyed) {
        this.notifications.notify(t('agents.agentWasSavedAsRevision', { saved: saved.name, currentRevision: saved.current_revision }), 'success');
        return;
      }
      this.reset(saved);
      this.savedNotice.set(t('agents.savedAsRevision', { currentRevision: saved.current_revision }));
    } catch (error) {
      if (this.destroyRef.destroyed) {
        this.notifications.notify(t('agents.theAgentWasNotSaved', { error: stripPrefix(error instanceof Error ? error.message : String(error)) }), 'error');
        return;
      }
      if (error instanceof ApiHttpError && error.statusCode === 409 && !this.creating()) {
        // 409 means either a newer revision or a lifecycle block (locked, archived, inactive).
        await this.agents.load({ force: true }).catch(() => undefined);
        const fresh = this.agent();
        if (!fresh || fresh.current_revision !== this.baseRevision()) this.conflict.set(true);
        else this.saveError.set(stripPrefix(error.message));
      } else {
        this.saveError.set(stripPrefix(error instanceof Error ? error.message : String(error)));
      }
    } finally {
      this.saving.set(false);
    }
  }

  async reload(): Promise<void> {
    try {
      await this.agents.load({ force: true });
    } catch {
      this.saveError.set(t('agents.couldNotReloadAgentsPleaseRetry'));
      return;
    }
    const fresh = this.agent();
    if (fresh) this.reset(fresh);
  }

  retryLoad(): void {
    this.agents.load({ force: true }).catch(() => undefined);
  }

  async setLifecycle(change: AgentLifecycleRequest, toggle?: HTMLInputElement): Promise<void> {
    const agent = this.agent();
    if (!agent || this.lifecycleBusy()) return;
    this.lifecycleBusy.set(true);
    this.lifecycleError.set('');
    try {
      await this.agents.setLifecycle(agent.id, change);
    } catch (error) {
      // The switch flipped before the request: restore it and show the server's current state.
      if (toggle) toggle.checked = !toggle.checked;
      this.lifecycleError.set(stripPrefix(error instanceof Error ? error.message : String(error)));
      this.agents.load({ force: true }).catch(() => undefined);
    } finally {
      this.lifecycleBusy.set(false);
    }
  }

  selectTab(id: EditorTab): void {
    this.activeTab.set(id);
  }

  onTabKeydown(event: KeyboardEvent, index: number): void {
    const last = this.tabs.length - 1;
    const next =
      event.key === 'ArrowRight' ? (index + 1) % this.tabs.length
        : event.key === 'ArrowLeft' ? (index - 1 + this.tabs.length) % this.tabs.length
        : event.key === 'Home' ? 0
        : event.key === 'End' ? last
        : null;
    if (next === null) return;
    event.preventDefault();
    this.selectTab(this.tabs[next].id);
    queueMicrotask(() => document.getElementById(`agent-tab-${this.tabs[next].id}`)?.focus());
  }

  isCapabilityEnabled(id: EditorTab): boolean {
    const config = this.config();
    return id === 'overview' || !config ? true : config[id].enabled;
  }

  /** Route guard hook: unsaved edits require an explicit confirmation to leave. */
  canLeave(): boolean | Promise<boolean> {
    if (!this.dirty() || this.saving()) return true;
    // A newer navigation supersedes a pending prompt; settle the old one as "stay".
    this.leavePrompt()?.(false);
    return new Promise<boolean>((resolve) => this.leavePrompt.set(resolve));
  }

  resolveLeave(leave: boolean): void {
    this.leavePrompt()?.(leave);
    this.leavePrompt.set(null);
  }

  private update(change: (draft: AgentConfig) => void): void {
    const current = this.config();
    if (!current || !this.editable()) return;
    const draft = structuredClone(current);
    change(draft);
    this.config.set(draft);
    this.savedNotice.set('');
  }

  private snapshot(): string {
    return JSON.stringify([this.name(), this.description(), this.config()]);
  }

  private resetForCreate(): void {
    this.name.set(t('agents.newAgent'));
    this.description.set('');
    this.config.set(defaultNewAgentConfig(this.seed()));
    this.baseRevision.set(0);
    this.baseline.set(this.snapshot());
    this.clearTransient();
    this.revisions.set([]);
  }

  private reset(agent: Agent): void {
    this.name.set(agent.name);
    this.description.set(agent.description);
    this.config.set(structuredClone(agent.revision.configuration));
    this.baseRevision.set(agent.current_revision);
    this.resetAgentId = agent.id;
    this.baseline.set(this.snapshot());
    this.clearTransient();
    void this.loadRevisions(agent.id);
  }

  private clearTransient(): void {
    this.conflict.set(false);
    this.saveError.set('');
    this.lifecycleError.set('');
  }

  private async loadRevisions(id: string): Promise<void> {
    const request = ++this.revisionsRequest;
    try {
      const items = await this.agents.listRevisions(id);
      if (request === this.revisionsRequest) {
        this.revisions.set([...items].sort((a, b) => b.revision_number - a.revision_number));
      }
    } catch {
      if (request === this.revisionsRequest) this.revisions.set([]);
    }
  }
}
