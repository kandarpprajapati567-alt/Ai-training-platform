import type { FeatureStats, LayerConfig, LossKey, OptimizerKey } from './studioCore';

const DRIVE_API = 'https://www.googleapis.com/drive/v3';
const DRIVE_UPLOAD = 'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart';
const LIBRARY_FOLDER_NAME = 'Neural Studio Library';
const FOLDER_MIME = 'application/vnd.google-apps.folder';

export type DriveItemKind = 'dataset' | 'model';

export interface DriveQuota {
  limit: number;
  usage: number;
  usageInDrive?: number;
}

export interface DriveLibraryItem {
  id: string;
  name: string;
  kind: DriveItemKind;
  size: number;
  modifiedTime: string;
  metaSummary?: string;
}

export interface SavedModelMeta {
  headers: string[];
  featureCount: number;
  loss: LossKey;
  optimizer: OptimizerKey;
  epochsCompleted: number;
  finalLoss: number | null;
  finalAccuracy: number | null;
  normalize: boolean;
  stats: FeatureStats | null;
  layers: LayerConfig[];
  savedAt: string;
}

export interface SavedModelBundle {
  format: 'neural-studio-model-v1';
  name: string;
  meta: SavedModelMeta;
  modelTopology: unknown;
  weightSpecs: unknown[];
  weightDataBase64: string;
}

export class DriveAuthError extends Error {
  constructor(message = 'Your Google Drive session expired. Please sign in again.') {
    super(message);
    this.name = 'DriveAuthError';
  }
}

async function driveFetch(
  url: string,
  token: string,
  init: RequestInit = {}
): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set('Authorization', `Bearer ${token}`);
  const res = await fetch(url, { ...init, headers });
  if (res.status === 401) {
    throw new DriveAuthError();
  }
  if (!res.ok) {
    let detail = `Google Drive request failed (HTTP ${res.status}).`;
    try {
      const json = (await res.json()) as { error?: { message?: string } };
      if (json.error?.message) detail = json.error.message;
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return res;
}

function buildMultipartBody(
  metadata: Record<string, unknown>,
  content: string,
  contentType: string
): { body: string; contentType: string } {
  const boundary = `neural_studio_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const body = [
    `--${boundary}`,
    'Content-Type: application/json; charset=UTF-8',
    '',
    JSON.stringify(metadata),
    `--${boundary}`,
    `Content-Type: ${contentType}; charset=UTF-8`,
    '',
    content,
    `--${boundary}--`,
  ].join('\r\n');
  return {
    body,
    contentType: `multipart/related; boundary=${boundary}`,
  };
}

export async function getDriveQuota(token: string): Promise<DriveQuota | null> {
  try {
    const res = await driveFetch(
      `${DRIVE_API}/about?fields=storageQuota`,
      token
    );
    const data = (await res.json()) as {
      storageQuota?: { limit?: string; usage?: string; usageInDrive?: string };
    };
    const q = data.storageQuota;
    if (!q || !q.limit) return null;
    return {
      limit: Number(q.limit),
      usage: Number(q.usage || 0),
      usageInDrive: q.usageInDrive ? Number(q.usageInDrive) : undefined,
    };
  } catch (err) {
    if (err instanceof DriveAuthError) throw err;
    return null;
  }
}

export async function ensureLibraryFolder(token: string): Promise<string> {
  const q = encodeURIComponent(
    `name='${LIBRARY_FOLDER_NAME}' and mimeType='${FOLDER_MIME}' and trashed=false`
  );
  const res = await driveFetch(
    `${DRIVE_API}/files?q=${q}&fields=files(id,name)&pageSize=5`,
    token
  );
  const data = (await res.json()) as { files?: Array<{ id: string; name: string }> };
  if (data.files && data.files.length > 0) {
    return data.files[0].id;
  }

  const createRes = await driveFetch(`${DRIVE_API}/files?fields=id`, token, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      name: LIBRARY_FOLDER_NAME,
      mimeType: FOLDER_MIME,
      appProperties: { neuralStudioFolder: 'true' },
    }),
  });
  const created = (await createRes.json()) as { id: string };
  return created.id;
}

export async function listLibraryItems(
  token: string,
  folderId: string
): Promise<DriveLibraryItem[]> {
  const q = encodeURIComponent(`'${folderId}' in parents and trashed=false`);
  const res = await driveFetch(
    `${DRIVE_API}/files?q=${q}&orderBy=modifiedTime desc&pageSize=100&fields=files(id,name,size,modifiedTime,mimeType,appProperties)`,
    token
  );
  const data = (await res.json()) as {
    files?: Array<{
      id: string;
      name: string;
      size?: string;
      modifiedTime?: string;
      appProperties?: Record<string, string>;
    }>;
  };

  return (data.files ?? []).map((f) => {
    const kind: DriveItemKind =
      f.appProperties?.kind === 'model' || f.name.endsWith('.nns.json') ? 'model' : 'dataset';
    return {
      id: f.id,
      name: f.name.replace(/\.nns\.json$/i, '').replace(/\.csv$/i, ''),
      kind,
      size: Number(f.size || 0),
      modifiedTime: f.modifiedTime || '',
      metaSummary: f.appProperties?.summary || '',
    };
  });
}

export async function saveDatasetToDrive(
  token: string,
  folderId: string,
  title: string,
  csv: string,
  summary: string
): Promise<DriveLibraryItem> {
  const fileName = title.toLowerCase().endsWith('.csv') ? title : `${title}.csv`;
  const multipart = buildMultipartBody(
    {
      name: fileName,
      parents: [folderId],
      mimeType: 'text/csv',
      appProperties: { kind: 'dataset', summary: summary.slice(0, 120) },
    },
    csv,
    'text/csv'
  );

  const res = await driveFetch(`${DRIVE_UPLOAD}&fields=id,name,size,modifiedTime`, token, {
    method: 'POST',
    headers: { 'Content-Type': multipart.contentType },
    body: multipart.body,
  });
  const saved = (await res.json()) as {
    id: string;
    name: string;
    size?: string;
    modifiedTime?: string;
  };
  return {
    id: saved.id,
    name: title,
    kind: 'dataset',
    size: Number(saved.size || csv.length),
    modifiedTime: saved.modifiedTime || new Date().toISOString(),
    metaSummary: summary,
  };
}

export async function saveModelToDrive(
  token: string,
  folderId: string,
  bundle: SavedModelBundle,
  summary: string
): Promise<DriveLibraryItem> {
  const fileName = `${bundle.name}.nns.json`;
  const jsonText = JSON.stringify(bundle);
  const multipart = buildMultipartBody(
    {
      name: fileName,
      parents: [folderId],
      mimeType: 'application/json',
      appProperties: { kind: 'model', summary: summary.slice(0, 120) },
    },
    jsonText,
    'application/json'
  );

  const res = await driveFetch(`${DRIVE_UPLOAD}&fields=id,name,size,modifiedTime`, token, {
    method: 'POST',
    headers: { 'Content-Type': multipart.contentType },
    body: multipart.body,
  });
  const saved = (await res.json()) as {
    id: string;
    name: string;
    size?: string;
    modifiedTime?: string;
  };
  return {
    id: saved.id,
    name: bundle.name,
    kind: 'model',
    size: Number(saved.size || jsonText.length),
    modifiedTime: saved.modifiedTime || new Date().toISOString(),
    metaSummary: summary,
  };
}

export async function loadFileTextFromDrive(token: string, fileId: string): Promise<string> {
  const res = await driveFetch(
    `${DRIVE_API}/files/${encodeURIComponent(fileId)}?alt=media`,
    token
  );
  return res.text();
}

export async function deleteDriveFile(token: string, fileId: string): Promise<void> {
  await driveFetch(`${DRIVE_API}/files/${encodeURIComponent(fileId)}`, token, {
    method: 'DELETE',
  });
}

export function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}
