import { useState } from 'react';
import {
  Database,
  HardDrive,
  Layers,
  Loader2,
  LogOut,
  RefreshCw,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import type { User } from 'firebase/auth';
import { GoogleSignInButton } from './GoogleSignInButton';
import { ConfirmModal } from './ConfirmModal';
import type { DriveLibraryItem, DriveQuota } from '../lib/drive';
import { formatBytes } from '../lib/studioCore';

interface CloudLibraryPanelProps {
  isCheckingAuth: boolean;
  needsAuth: boolean;
  user: User | null;
  quota: DriveQuota | null;
  items: DriveLibraryItem[];
  isLoadingLibrary: boolean;
  isSavingDataset: boolean;
  isSavingModel: boolean;
  isSigningIn: boolean;
  authNotice: string | null;
  libraryError: string | null;
  librarySuccess: string | null;
  hasValidDataset: boolean;
  hasTrainedModel: boolean;
  onSignIn: () => void;
  onSignOut: () => void;
  onRefresh: () => void;
  onSaveDataset: (name: string) => void;
  onSaveModel: (name: string) => void;
  onLoadItem: (item: DriveLibraryItem) => void;
  onDeleteItem: (item: DriveLibraryItem) => Promise<void>;
}

export function CloudLibraryPanel({
  isCheckingAuth,
  needsAuth,
  user,
  quota,
  items,
  isLoadingLibrary,
  isSavingDataset,
  isSavingModel,
  isSigningIn,
  authNotice,
  libraryError,
  librarySuccess,
  hasValidDataset,
  hasTrainedModel,
  onSignIn,
  onSignOut,
  onRefresh,
  onSaveDataset,
  onSaveModel,
  onLoadItem,
  onDeleteItem,
}: CloudLibraryPanelProps) {
  const [filter, setFilter] = useState<'all' | 'model' | 'dataset'>('all');
  const [datasetName, setDatasetName] = useState('my-dataset');
  const [modelName, setModelName] = useState('my-neural-model');
  const [pendingDelete, setPendingDelete] = useState<DriveLibraryItem | null>(null);
  const [isDeleting, setIsDeleting] = useState(false);

  const filtered = items.filter((item) =>
    filter === 'all' ? true : item.kind === filter
  );

  const quotaPct =
    quota && quota.limit > 0
      ? Math.min(100, Math.round((quota.usage / quota.limit) * 100))
      : 0;

  async function confirmDelete() {
    if (!pendingDelete) return;
    setIsDeleting(true);
    try {
      await onDeleteItem(pendingDelete);
      setPendingDelete(null);
    } finally {
      setIsDeleting(false);
    }
  }

  return (
    <section
      id="section-library"
      className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
      aria-labelledby="heading-library"
    >
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2
            id="heading-library"
            className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
          >
            6. Cloud Library (Google Drive)
          </h2>
          <p className="mt-1 text-[13px] text-[#9AA7BD]">
            Connect your Google Drive storage to keep your own reusable library of
            datasets and trained models.
          </p>
        </div>

        {!needsAuth && user && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRefresh}
              disabled={isLoadingLibrary}
              aria-label="Refresh Google Drive library"
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-[#232C3D] bg-[#171E2C] px-3 py-1.5 text-xs font-medium text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${isLoadingLibrary ? 'animate-spin' : ''}`}
                aria-hidden="true"
              />
              Refresh
            </button>
            <button
              type="button"
              onClick={onSignOut}
              className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg border border-[#232C3D] bg-transparent px-3 py-1.5 text-xs font-medium text-[#9AA7BD] transition-colors hover:bg-[#171E2C] hover:text-[#F0F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
            >
              <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
              Sign out
            </button>
          </div>
        )}
      </div>

      {isCheckingAuth ? (
        <div className="flex items-center gap-2 py-8 text-sm text-[#9AA7BD]">
          <Loader2 className="h-4 w-4 animate-spin text-[#3B82F6]" aria-hidden="true" />
          <span>Checking Google Drive connection...</span>
        </div>
      ) : needsAuth ? (
        <div className="flex flex-col items-start justify-between gap-4 rounded-lg border border-[#232C3D] bg-[#0E131C] p-5 md:flex-row md:items-center">
          <div className="max-w-xl">
            <div className="flex items-center gap-2 text-sm font-semibold text-[#F0F4F8]">
              <HardDrive className="h-4 w-4 text-[#3B82F6]" aria-hidden="true" />
              <span>Connect Google Drive</span>
            </div>
            <p className="mt-1.5 text-[13px] text-[#9AA7BD]">
              Sign in with Google to create a dedicated{' '}
              <span className="font-mono text-[#F0F4F8]">Neural Studio Library</span>{' '}
              folder in your Google Drive. Only files created or opened with this
              studio are accessed.
            </p>
            {authNotice && (
              <div
                role="alert"
                className="mt-3 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
              >
                {authNotice}
              </div>
            )}
          </div>
          <div className="shrink-0">
            <GoogleSignInButton
              onClick={onSignIn}
              disabled={isSigningIn}
              label={isSigningIn ? 'Connecting...' : 'Sign in with Google'}
            />
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {/* Account & Storage Quota Row */}
          <div className="grid grid-cols-1 gap-4 border-y border-[#232C3D] py-3.5 md:grid-cols-2 md:items-center">
            <div className="min-w-0 text-xs text-[#9AA7BD]">
              <span className="text-[#76849D]">Connected account</span>
              <div className="mt-0.5 truncate font-mono text-sm font-medium text-[#F0F4F8]">
                {user?.email || user?.displayName || 'Google Drive connected'}
              </div>
            </div>
            <div>
              <div className="mb-1.5 flex items-center justify-between text-xs">
                <span className="text-[#76849D]">Google Drive storage</span>
                <span className="font-mono text-[#F0F4F8] tabular-nums">
                  {quota
                    ? `${formatBytes(quota.usage)} / ${formatBytes(quota.limit)}`
                    : 'Connected'}
                </span>
              </div>
              {quota && (
                <div className="h-2 w-full overflow-hidden rounded-full border border-[#232C3D] bg-[#0E131C]">
                  <div
                    className="h-full bg-[#3B82F6] transition-all"
                    style={{ width: `${Math.max(1, quotaPct)}%` }}
                  />
                </div>
              )}
            </div>
          </div>

          {/* Save Controls */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-lg border border-[#232C3D] bg-[#0E131C] p-3.5">
              <label
                htmlFor="drive-dataset-name"
                className="mb-1.5 block text-xs font-medium text-[#9AA7BD]"
              >
                Save current dataset (.csv)
              </label>
              <div className="flex gap-2">
                <input
                  id="drive-dataset-name"
                  type="text"
                  value={datasetName}
                  onChange={(e) => setDatasetName(e.target.value)}
                  placeholder="my-dataset"
                  className="min-w-0 flex-1 rounded-lg border border-[#232C3D] bg-[#111620] px-3 py-2 font-mono text-xs text-[#F0F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                />
                <button
                  type="button"
                  disabled={!hasValidDataset || isSavingDataset}
                  onClick={() => onSaveDataset(datasetName)}
                  className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#313E56] bg-[#171E2C] px-3 py-2 text-xs font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                >
                  <UploadCloud className="h-3.5 w-3.5" aria-hidden="true" />
                  {isSavingDataset ? 'Saving...' : 'Save Data'}
                </button>
              </div>
            </div>

            <div className="rounded-lg border border-[#232C3D] bg-[#0E131C] p-3.5">
              <label
                htmlFor="drive-model-name"
                className="mb-1.5 block text-xs font-medium text-[#9AA7BD]"
              >
                Save trained model + weights (.nns.json)
              </label>
              <div className="flex gap-2">
                <input
                  id="drive-model-name"
                  type="text"
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  placeholder="my-neural-model"
                  className="min-w-0 flex-1 rounded-lg border border-[#232C3D] bg-[#111620] px-3 py-2 font-mono text-xs text-[#F0F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                />
                <button
                  type="button"
                  disabled={!hasTrainedModel || isSavingModel}
                  onClick={() => onSaveModel(modelName)}
                  className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg bg-[#3B82F6] px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#2563EB] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                >
                  <UploadCloud className="h-3.5 w-3.5" aria-hidden="true" />
                  {isSavingModel ? 'Saving...' : 'Save Model'}
                </button>
              </div>
            </div>
          </div>

          {libraryError && (
            <div
              role="alert"
              className="rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
            >
              <span className="font-mono font-semibold">Error: </span>
              {libraryError}
            </div>
          )}

          {librarySuccess && (
            <div
              role="status"
              className="rounded-lg border border-[#10B981]/40 bg-[#10B981]/10 px-3 py-2 text-xs text-[#A7F3D0]"
            >
              <span className="font-mono font-semibold">Saved: </span>
              {librarySuccess}
            </div>
          )}

          {/* Filter & Library List */}
          <div>
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex rounded-lg border border-[#232C3D] bg-[#0E131C] p-0.5">
                {(['all', 'model', 'dataset'] as const).map((tab) => (
                  <button
                    key={tab}
                    type="button"
                    onClick={() => setFilter(tab)}
                    className={`whitespace-nowrap rounded-md px-3 py-1 text-xs font-medium capitalize transition-colors focus-visible:outline-2 focus-visible:outline-[#3B82F6] ${
                      filter === tab
                        ? 'bg-[#171E2C] text-[#F0F4F8]'
                        : 'text-[#76849D] hover:text-[#9AA7BD]'
                    }`}
                  >
                    {tab === 'all' ? 'All Items' : `${tab}s`}
                  </button>
                ))}
              </div>
              <span className="font-mono text-xs text-[#76849D] tabular-nums">
                {filtered.length} item{filtered.length === 1 ? '' : 's'}
              </span>
            </div>

            {isLoadingLibrary ? (
              <div className="space-y-2 border-t border-[#232C3D] pt-2">
                {[0, 1].map((i) => (
                  <div
                    key={i}
                    className="h-12 animate-pulse rounded-lg border border-[#232C3D] bg-[#0E131C]"
                  />
                ))}
              </div>
            ) : filtered.length === 0 ? (
              <div className="rounded-lg border border-[#232C3D] bg-[#0E131C] px-4 py-8 text-center text-[13px] text-[#76849D]">
                Your Neural Studio Library folder is empty. Save your current
                dataset or a trained model above to see it here.
              </div>
            ) : (
              <ul className="divide-y divide-[#232C3D] border-t border-[#232C3D]">
                {filtered.map((item) => (
                  <li
                    key={item.id}
                    className="flex flex-wrap items-center justify-between gap-3 py-3"
                  >
                    <div className="flex min-w-0 flex-1 items-center gap-3">
                      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[#232C3D] bg-[#0E131C] text-[#9AA7BD]">
                        {item.kind === 'model' ? (
                          <Layers className="h-4 w-4 text-[#3B82F6]" aria-hidden="true" />
                        ) : (
                          <Database className="h-4 w-4 text-[#10B981]" aria-hidden="true" />
                        )}
                      </div>
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium text-[#F0F4F8]">
                          {item.name}
                        </div>
                        <div className="flex flex-wrap items-center gap-x-2 text-xs text-[#76849D] tabular-nums">
                          <span>{item.kind === 'model' ? 'Model' : 'Dataset'}</span>
                          <span aria-hidden="true">·</span>
                          <span>{formatBytes(item.size)}</span>
                          {item.metaSummary && (
                            <>
                              <span aria-hidden="true">·</span>
                              <span className="truncate">{item.metaSummary}</span>
                            </>
                          )}
                        </div>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <button
                        type="button"
                        onClick={() => onLoadItem(item)}
                        className="min-h-[34px] rounded-lg border border-[#313E56] bg-[#171E2C] px-3 py-1 text-xs font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                      >
                        Load
                      </button>
                      <button
                        type="button"
                        onClick={() => setPendingDelete(item)}
                        aria-label={`Delete ${item.name} from Google Drive`}
                        className="inline-flex h-[34px] w-[34px] items-center justify-center rounded-lg border border-[#232C3D] bg-transparent text-[#9AA7BD] transition-colors hover:border-[#EF4444]/40 hover:bg-[#EF4444]/10 hover:text-[#FCA5A5] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#EF4444]"
                      >
                        <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                      </button>
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      <ConfirmModal
        open={pendingDelete !== null}
        title="Delete from Google Drive?"
        description={
          pendingDelete
            ? `Permanently delete "${pendingDelete.name}" from your Neural Studio Library folder in Google Drive? This action cannot be undone.`
            : ''
        }
        confirmLabel="Delete File"
        busy={isDeleting}
        onCancel={() => setPendingDelete(null)}
        onConfirm={() => void confirmDelete()}
      />
    </section>
  );
}
