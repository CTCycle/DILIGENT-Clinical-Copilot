// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { MessageKey } from '../i18n/i18n';

export type GuidanceStatus = 'seen' | 'dismissed' | 'skipped' | 'completed';

export type GuidanceId =
  | 'dili-first-assessment'
  | 'dili-assessment-tour';

export interface GuidanceStateEntry {
  version: number;
  status: GuidanceStatus;
  updatedAt: string;
}

export interface PersistedGuidanceState {
  schemaVersion: 1;
  entries: Partial<Record<GuidanceId, GuidanceStateEntry>>;
}

export interface GuidanceDefinition {
  id: GuidanceId;
  version: number;
  title: MessageKey;
  description: MessageKey;
}

export interface GuidedTourStep {
  target: string;
  title: MessageKey;
  body: MessageKey;
  preferredPlacement?: 'top' | 'bottom' | 'left' | 'right';
}

export interface GuidedTourDefinition extends GuidanceDefinition {
  route: string;
  steps: readonly GuidedTourStep[];
}

export type TipAction = 'tour' | 'agents' | 'sessions' | 'data';

export interface TipDefinition {
  id: string;
  title: MessageKey;
  body: MessageKey;
  actionLabel?: MessageKey;
  action?: TipAction;
}
