import { useMemo, useState } from 'react';
import { Download, ExternalLink, Globe, Link2, Loader2, Search } from 'lucide-react';
import {
  OPEN_DATA_PORTALS,
  OPEN_DATASETS,
  cleanGenericCsvText,
  extractCleanNumericCsv,
  fetchTextWithLimit,
  type OpenDatasetSpec,
} from '../lib/openData';
import type { LossKey } from '../lib/studioCore';

interface WebDataSearchPanelProps {
  onLoadCsv: (csv: string, title: string, suggestedLoss?: LossKey, sourceNote?: string) => void;
}

export function WebDataSearchPanel({ onLoadCsv }: WebDataSearchPanelProps) {
  const [mode, setMode] = useState<'catalog' | 'url'>('catalog');
  const [filterText, setFilterText] = useState('');
  const [taskFilter, setTaskFilter] = useState<'all' | 'regression' | 'binary'>('all');
  const [csvUrl, setCsvUrl] = useState('');
  const [loadingId, setLoadingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loadedNote, setLoadedNote] = useState<string | null>(null);

  const filteredDatasets = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    return OPEN_DATASETS.filter((ds) => {
      if (taskFilter !== 'all' && ds.taskType !== taskFilter) return false;
      if (!q) return true;
      return (
        ds.title.toLowerCase().includes(q) ||
        ds.description.toLowerCase().includes(q) ||
        ds.tags.some((t) => t.includes(q))
      );
    });
  }, [filterText, taskFilter]);

  async function loadCatalogDataset(spec: OpenDatasetSpec) {
    setLoadingId(spec.id);
    setError(null);
    setLoadedNote(null);

    try {
      const { text } = await fetchTextWithLimit(spec.url);
      const cleaned = extractCleanNumericCsv(text, {
        featureCols: spec.featureCols,
        targetCol: spec.targetCol,
        binaryPositiveValue: spec.binaryPositiveValue,
        targetHeader: spec.targetHeader,
        maxRows: spec.maxRows,
      });
      if (!cleaned.ok) {
        throw new Error(cleaned.error);
      }
      onLoadCsv(
        cleaned.csv,
        spec.title,
        spec.suggestedLoss,
        `Loaded ${cleaned.rowCount} rows from ${spec.sourceLabel}`
      );
      setLoadedNote(`Loaded "${spec.title}" (${cleaned.rowCount} rows) from ${spec.sourceLabel}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not download dataset.');
    } finally {
      setLoadingId(null);
    }
  }

  async function fetchFromUrl(targetUrl: string) {
    const trimmed = targetUrl.trim();
    if (!trimmed) {
      setError('Paste a public http:// or https:// raw CSV URL.');
      return;
    }

    setLoadingId('url');
    setError(null);
    setLoadedNote(null);

    try {
      const { text, url } = await fetchTextWithLimit(trimmed);
      const cleaned = cleanGenericCsvText(text);
      const fileName = trimmed.split('/').pop()?.replace(/\?.*$/, '') || 'Remote CSV';
      onLoadCsv(cleaned, fileName, undefined, `Fetched directly from ${url}`);
      setLoadedNote(`Loaded CSV from ${fileName}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch CSV URL.');
    } finally {
      setLoadingId(null);
    }
  }

  return (
    <div className="mt-4 border-t border-[#232C3D] pt-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 text-xs font-semibold text-[#F0F4F8]">
          <Globe className="h-3.5 w-3.5 text-[#3B82F6]" aria-hidden="true" />
          <span>Free Online Datasets</span>
        </div>
        <div
          className="inline-flex rounded-lg border border-[#232C3D] bg-[#0E131C] p-0.5"
          role="tablist"
          aria-label="Online data source"
        >
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'catalog'}
            onClick={() => {
              setMode('catalog');
              setError(null);
            }}
            className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#3B82F6] ${
              mode === 'catalog'
                ? 'bg-[#171E2C] text-[#F0F4F8]'
                : 'text-[#76849D] hover:text-[#9AA7BD]'
            }`}
          >
            Open Data
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === 'url'}
            onClick={() => {
              setMode('url');
              setError(null);
            }}
            className={`whitespace-nowrap rounded-md px-2.5 py-1 text-xs font-medium transition-colors focus-visible:outline-2 focus-visible:outline-[#3B82F6] ${
              mode === 'url'
                ? 'bg-[#171E2C] text-[#F0F4F8]'
                : 'text-[#76849D] hover:text-[#9AA7BD]'
            }`}
          >
            CSV URL
          </button>
        </div>
      </div>

      {mode === 'catalog' ? (
        <div>
          <div className="mb-2.5 flex flex-col gap-2 sm:flex-row">
            <div className="relative min-w-0 flex-1">
              <Search
                className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#76849D]"
                aria-hidden="true"
              />
              <input
                type="text"
                aria-label="Filter free online datasets"
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                placeholder="Filter datasets (house, diabetes, study...)"
                className="w-full rounded-lg border border-[#232C3D] bg-[#0E131C] py-2 pl-8 pr-3 text-xs text-[#F0F4F8] placeholder-[#76849D] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
              />
            </div>
            <select
              aria-label="Filter by task type"
              value={taskFilter}
              onChange={(e) =>
                setTaskFilter(e.target.value as 'all' | 'regression' | 'binary')
              }
              className="rounded-lg border border-[#232C3D] bg-[#0E131C] px-2.5 py-2 text-xs text-[#F0F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
            >
              <option value="all">All tasks</option>
              <option value="regression">Regression</option>
              <option value="binary">Binary 0/1</option>
            </select>
          </div>

          {filteredDatasets.length === 0 ? (
            <div className="rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-4 text-center text-xs text-[#76849D]">
              No matching built-in datasets. Try a different word or download a CSV from the portals below.
            </div>
          ) : (
            <div className="max-h-[210px] divide-y divide-[#232C3D] overflow-y-auto rounded-lg border border-[#232C3D] bg-[#0E131C]">
              {filteredDatasets.map((ds) => {
                const isThisLoading = loadingId === ds.id;
                return (
                  <div
                    key={ds.id}
                    className="flex items-center justify-between gap-3 px-3 py-2.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                        <span className="truncate text-xs font-semibold text-[#F0F4F8]">
                          {ds.title}
                        </span>
                        <span className="font-mono text-[10px] text-[#76849D]">
                          {ds.taskType === 'binary' ? 'Binary 0/1' : 'Regression'}
                        </span>
                      </div>
                      <p className="mt-0.5 truncate text-[11px] text-[#9AA7BD]">
                        {ds.description}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={loadingId !== null}
                      onClick={() => void loadCatalogDataset(ds)}
                      className="inline-flex min-h-[32px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#313E56] bg-[#171E2C] px-2.5 py-1 text-[11px] font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                    >
                      {isThisLoading ? (
                        <>
                          <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                          Loading
                        </>
                      ) : (
                        <>
                          <Download className="h-3 w-3" aria-hidden="true" />
                          Load
                        </>
                      )}
                    </button>
                  </div>
                );
              })}
            </div>
          )}

          <div className="mt-2.5 flex flex-wrap items-center gap-x-2.5 gap-y-1">
            <span className="text-[11px] font-medium text-[#76849D]">More free data:</span>
            {OPEN_DATA_PORTALS.map((portal, idx) => (
              <span key={portal.url} className="inline-flex items-center gap-2.5">
                {idx > 0 && (
                  <span className="text-[11px] text-[#313E56]" aria-hidden="true">
                    ·
                  </span>
                )}
                <a
                  href={portal.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  title={portal.description}
                  className="inline-flex items-center gap-1 text-[11px] text-[#9AA7BD] underline decoration-[#313E56] underline-offset-4 transition-colors hover:text-[#F0F4F8] hover:decoration-[#3B82F6]"
                >
                  <span>{portal.name}</span>
                  <ExternalLink className="h-2.5 w-2.5 shrink-0" aria-hidden="true" />
                </a>
              </span>
            ))}
          </div>
        </div>
      ) : (
        <div>
          <label htmlFor="remote-csv-url" className="mb-1.5 block text-xs font-medium text-[#9AA7BD]">
            Public raw CSV file URL (CORS-enabled, e.g. GitHub Raw)
          </label>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              id="remote-csv-url"
              type="url"
              value={csvUrl}
              onChange={(e) => setCsvUrl(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  void fetchFromUrl(csvUrl);
                }
              }}
              placeholder="https://raw.githubusercontent.com/.../data.csv"
              className="min-w-0 flex-1 rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 font-mono text-xs text-[#F0F4F8] placeholder-[#76849D] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
            />
            <button
              type="button"
              disabled={loadingId !== null}
              onClick={() => void fetchFromUrl(csvUrl)}
              className="inline-flex min-h-[38px] shrink-0 items-center justify-center gap-1.5 whitespace-nowrap rounded-lg border border-[#313E56] bg-[#171E2C] px-3.5 py-2 text-xs font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
            >
              {loadingId === 'url' ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                  Fetching...
                </>
              ) : (
                <>
                  <Link2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Fetch CSV
                </>
              )}
            </button>
          </div>
          <p className="mt-2 text-[11px] text-[#76849D]">
            Loads straight in your browser with no server needed. If a site blocks direct browser loading, download the file and use Upload CSV above.
          </p>
        </div>
      )}

      {loadedNote && !error && (
        <div className="mt-2.5 rounded-lg border border-[#10B981]/35 bg-[#10B981]/10 px-3 py-2 text-xs text-[#A7F3D0]">
          {loadedNote}
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mt-2.5 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
        >
          <span className="font-mono font-semibold">Error: </span>
          {error}
        </div>
      )}
    </div>
  );
}
