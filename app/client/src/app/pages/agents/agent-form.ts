// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { Agent, AgentConfig, AgentModelRef } from '../../core/models/agent-types';
import { t } from '../../core/i18n/i18n';

export const INSTRUCTION_MAX_LENGTH = 4000;
export const REPORT_TEMPLATE_MAX_LENGTH = 20000;
export const NAME_MAX_LENGTH = 120;
export const DESCRIPTION_MAX_LENGTH = 2000;

export type ProviderOption = { value: string; label: string };
export type ModelCatalog = Record<string, readonly string[]>;

/** Sensible defaults for a new agent: a copy of the default agent's configuration, all capabilities enabled. */
export function defaultNewAgentConfig(seed: Agent | null): AgentConfig | null {
  if (!seed) return null;
  const config = structuredClone(seed.revision.configuration);
  config.assessment.enabled = true;
  config.revision.enabled = true;
  config.timeline.enabled = true;
  return config;
}

function checkRef(errors: string[], label: string, ref: AgentModelRef | null | undefined): void {
  if (!ref) return;
  if (!ref.provider.trim() || !ref.model.trim()) {
    errors.push(t('agents.chooseProviderAndModel', { label }));
  }
}

function checkInstructions(errors: string[], instructions: object): void {
  for (const text of Object.values(instructions)) {
    if (String(text).length > INSTRUCTION_MAX_LENGTH) {
      errors.push(t('agents.customInstructionsTooLong', { max: INSTRUCTION_MAX_LENGTH }));
    }
  }
}

/**
 * Client-side mirror of the server constraints, so obvious mistakes never reach the API.
 * Every capability is checked, enabled or not, because its values are persisted either way.
 */
export function validateAgentDraft(
  name: string,
  description: string,
  config: AgentConfig,
): string[] {
  const errors: string[] = [];
  if (!name.trim()) errors.push(t('agents.nameIsRequired'));
  if (name.length > NAME_MAX_LENGTH) errors.push(t('agents.nameTooLong', { max: NAME_MAX_LENGTH }));
  if (description.length > DESCRIPTION_MAX_LENGTH) {
    errors.push(t('agents.descriptionTooLong', { max: DESCRIPTION_MAX_LENGTH }));
  }

  const { assessment, revision, timeline } = config;
  checkInstructions(errors, assessment.instructions);
  checkInstructions(errors, revision.instructions);

  const { models, retrieval } = assessment;
  checkRef(errors, t('agents.extractionModel'), models.extraction);
  checkRef(errors, t('agents.clinicalModel'), models.clinical);
  if (!retrieval.reranker_model.trim()) errors.push(t('agents.rerankerModelIsRequired'));
  const counts = [retrieval.retrieval_candidate_count, retrieval.retrieval_selected_count];
  if (counts.some((n) => !Number.isInteger(n) || n < 1 || n > 10000)) {
    errors.push(t('agents.candidateAndSelectedCountsMustBe'));
  } else if (counts[0] < counts[1]) {
    errors.push(t('agents.candidateCountMustBeAtLeast'));
  }
  for (const weight of [retrieval.hybrid_vector_weight, retrieval.hybrid_text_weight]) {
    if (!(weight >= 0 && weight <= 1)) errors.push(t('agents.hybridWeightsMustBeBetween0'));
  }

  checkRef(errors, t('agents.reviewModel'), revision.models.planning);
  checkRef(errors, t('agents.timelineModel'), timeline.model);
  return Array.from(new Set(errors));
}
