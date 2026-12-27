// Copyright © 2023–2025 Thomas Virdis
// Licensed under the GNU General Public License, version 3 or later.

import { API_BASE_URL } from "../constants";
import {
  AccessKeyProvider,
  AccessKeyRecord,
  JobStartResponse,
  ModelConfigStateResponse,
  ModelCatalogOperationResponse,
  CatalogProvider,
  ModelConfigPersistResponse,
  ModelConfigUpdateRequest,
} from "../models/types";
import {
  buildQueryString,
  requestJson,
} from "./http-api";
import { serializeApplicationConfigurationWrite } from "./application-configuration-write-queue";
import { t } from "../i18n/i18n";

const ACCESS_KEYS_TIMEOUT_SECONDS = 15;

export async function fetchModelConfigState(): Promise<ModelConfigStateResponse> {
  return requestJson<ModelConfigStateResponse>(`${API_BASE_URL}/model-config`, {
    method: "GET",
    cache: "no-store",
    headers: {
      "Cache-Control": "no-cache, no-store, max-age=0",
      Pragma: "no-cache",
    },
  });
}

export async function updateModelConfigState(
  payload: ModelConfigUpdateRequest,
): Promise<ModelConfigPersistResponse> {
  return serializeApplicationConfigurationWrite(() =>
    requestJson<ModelConfigPersistResponse>(`${API_BASE_URL}/model-config`, {
      method: "PUT",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    }),
  );
}

export async function loadModelCatalog(
  provider: CatalogProvider,
): Promise<ModelCatalogOperationResponse> {
  return requestJson<ModelCatalogOperationResponse>(
    `${API_BASE_URL}/model-config/catalogs/${encodeURIComponent(provider)}/load`,
    { method: "POST" },
  );
}

export async function refreshModelCatalog(
  provider: CatalogProvider,
): Promise<ModelCatalogOperationResponse> {
  return requestJson<ModelCatalogOperationResponse>(
    `${API_BASE_URL}/model-config/catalogs/${encodeURIComponent(provider)}/refresh`,
    { method: "POST" },
  );
}

export async function startModelPullJob(
  modelName: string,
): Promise<JobStartResponse> {
  const candidate = modelName.trim();
  if (!candidate) {
    throw new Error(t("core.errorEnterAModelNameTo"));
  }
  const queryString = buildQueryString({ name: candidate, stream: "true" });
  return requestJson<JobStartResponse>(
    `${API_BASE_URL}/models/pull/jobs${queryString}`,
    { method: "POST" },
  );
}

export async function fetchAccessKeys(
  provider: AccessKeyProvider,
): Promise<AccessKeyRecord[]> {
  const encodedProvider = encodeURIComponent(provider);
  return requestJson<AccessKeyRecord[]>(
    `${API_BASE_URL}/access-keys?provider=${encodedProvider}`,
    {
      method: "GET",
    },
    ACCESS_KEYS_TIMEOUT_SECONDS,
  );
}

export async function createAccessKey(
  provider: AccessKeyProvider,
  accessKey: string,
): Promise<AccessKeyRecord> {
  return requestJson<AccessKeyRecord>(`${API_BASE_URL}/access-keys`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ provider, access_key: accessKey }),
  });
}

export async function activateAccessKey(
  id: number,
  provider?: AccessKeyProvider,
): Promise<AccessKeyRecord> {
  const providerQuery = provider
    ? `?provider=${encodeURIComponent(provider)}`
    : "";
  return requestJson<AccessKeyRecord>(
    `${API_BASE_URL}/access-keys/${encodeURIComponent(String(id))}/activate${providerQuery}`,
    {
      method: "PUT",
    },
  );
}

export async function deleteAccessKey(
  id: number,
  provider?: AccessKeyProvider,
): Promise<void> {
  const providerQuery = provider
    ? `?provider=${encodeURIComponent(provider)}`
    : "";
  await requestJson<{ status: string; deleted: boolean }>(
    `${API_BASE_URL}/access-keys/${encodeURIComponent(String(id))}${providerQuery}`,
    {
      method: "DELETE",
    },
  );
}
