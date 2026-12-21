import type { LossKey } from './studioCore';

export interface OpenDatasetSpec {
  id: string;
  title: string;
  description: string;
  taskType: 'regression' | 'binary';
  suggestedLoss: LossKey;
  url: string;
  sourceLabel: string;
  featureCols: string[];
  targetCol: string;
  binaryPositiveValue?: string;
  targetHeader?: string;
  maxRows?: number;
  tags: string[];
}

export interface OpenDataPortal {
  name: string;
  description: string;
  url: string;
}

export const OPEN_DATASETS: OpenDatasetSpec[] = [
  {
    id: 'student-scores',
    title: 'Study Hours vs Exam Score',
    description: '25 real student observations mapping daily study hours to final score.',
    taskType: 'regression',
    suggestedLoss: 'meanSquaredError',
    url: 'https://raw.githubusercontent.com/AdiPersonalWorks/Random/master/student_scores%20-%20student_scores.csv',
    sourceLabel: 'GitHub Public Dataset',
    featureCols: ['Hours'],
    targetCol: 'Scores',
    maxRows: 100,
    tags: ['education', 'hours', 'score', 'exam', 'student', 'simple', 'linear'],
  },
  {
    id: 'tips',
    title: 'Restaurant Bill vs Tip',
    description: 'Total bill and party size predicting tip amount across dining records.',
    taskType: 'regression',
    suggestedLoss: 'meanSquaredError',
    url: 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv',
    sourceLabel: 'Seaborn Data',
    featureCols: ['total_bill', 'size'],
    targetCol: 'tip',
    maxRows: 250,
    tags: ['finance', 'restaurant', 'bill', 'tip', 'money', 'price'],
  },
  {
    id: 'auto-mpg',
    title: 'Car Engine vs Fuel Economy (MPG)',
    description: 'Cylinders, horsepower, and vehicle weight predicting miles per gallon.',
    taskType: 'regression',
    suggestedLoss: 'meanSquaredError',
    url: 'https://raw.githubusercontent.com/plotly/datasets/master/auto-mpg.csv',
    sourceLabel: 'Plotly Datasets (UCI)',
    featureCols: ['cylinders', 'horsepower', 'weight'],
    targetCol: 'mpg',
    maxRows: 300,
    tags: ['car', 'auto', 'mpg', 'fuel', 'horsepower', 'weight', 'engine'],
  },
  {
    id: 'boston-housing',
    title: 'Housing Price Benchmark',
    description: 'Rooms, neighborhood income indicator, teacher ratio, and crime predicting home value.',
    taskType: 'regression',
    suggestedLoss: 'meanSquaredError',
    url: 'https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv',
    sourceLabel: 'Public ML Archive',
    featureCols: ['rm', 'lstat', 'ptratio', 'crim'],
    targetCol: 'medv',
    maxRows: 300,
    tags: ['house', 'housing', 'price', 'real estate', 'home', 'rooms'],
  },
  {
    id: 'pima-diabetes',
    title: 'Diabetes Risk Screening (0/1)',
    description: 'Glucose, BMI, age, and pregnancies predicting positive diagnosis (0 or 1).',
    taskType: 'binary',
    suggestedLoss: 'binaryCrossentropy',
    url: 'https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv',
    sourceLabel: 'Plotly Datasets (NIDDK)',
    featureCols: ['Glucose', 'BMI', 'Age', 'Pregnancies'],
    targetCol: 'Outcome',
    maxRows: 300,
    tags: ['health', 'medical', 'diabetes', 'binary', 'classification', 'clinical'],
  },
  {
    id: 'iris-binary',
    title: 'Iris Flower Classifier (Setosa 0/1)',
    description: 'Four flower petal and sepal measurements classifying Setosa (1) vs others (0).',
    taskType: 'binary',
    suggestedLoss: 'binaryCrossentropy',
    url: 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv',
    sourceLabel: 'Seaborn Data (UCI)',
    featureCols: ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'],
    targetCol: 'species',
    binaryPositiveValue: 'setosa',
    targetHeader: 'is_setosa',
    maxRows: 150,
    tags: ['iris', 'flower', 'biology', 'species', 'binary', 'classification'],
  },
];

export const OPEN_DATA_PORTALS: OpenDataPortal[] = [
  {
    name: 'Kaggle Datasets',
    description: 'Free community CSV datasets',
    url: 'https://www.kaggle.com/datasets',
  },
  {
    name: 'UCI ML Repository',
    description: 'Classic research benchmarks',
    url: 'https://archive.ics.uci.edu/',
  },
  {
    name: 'Data.gov.in',
    description: 'Open Indian public datasets',
    url: 'https://www.data.gov.in/',
  },
  {
    name: 'World Bank Data',
    description: 'Global GDP & economy CSVs',
    url: 'https://data.worldbank.org/',
  },
];

export function isPublicFetchUrl(rawUrl: string): { ok: true; url: URL } | { ok: false; error: string } {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl.trim());
  } catch {
    return { ok: false, error: 'Enter a valid http:// or https:// URL.' };
  }

  if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
    return { ok: false, error: 'Only http:// and https:// URLs are supported.' };
  }

  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host === '0.0.0.0' ||
    host === '::1' ||
    host === 'metadata.google.internal' ||
    /^127\./.test(host) ||
    /^10\./.test(host) ||
    /^192\.168\./.test(host) ||
    /^169\.254\./.test(host) ||
    /^172\.(1[6-9]|2\d|3[0-1])\./.test(host)
  ) {
    return { ok: false, error: 'Local or private network URLs are not allowed.' };
  }

  return { ok: true, url: parsed };
}

function parseQuotedCsvLine(line: string): string[] {
  const out: string[] = [];
  let cur = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        cur += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  out.push(cur.trim());
  return out;
}

export interface ExtractOptions {
  featureCols: string[];
  targetCol: string;
  binaryPositiveValue?: string;
  targetHeader?: string;
  maxRows?: number;
}

export function extractCleanNumericCsv(
  rawCsv: string,
  options: ExtractOptions
): { ok: true; csv: string; rowCount: number } | { ok: false; error: string } {
  const lines = rawCsv
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (lines.length < 3) {
    return { ok: false, error: 'Dataset has too few rows to load.' };
  }

  const headerCells = parseQuotedCsvLine(lines[0]).map((h) => h.trim());
  const lowerHeaders = headerCells.map((h) => h.toLowerCase());

  const featureIndices = options.featureCols.map((col) =>
    lowerHeaders.indexOf(col.toLowerCase())
  );
  const targetIndex = lowerHeaders.indexOf(options.targetCol.toLowerCase());

  if (featureIndices.some((i) => i < 0) || targetIndex < 0) {
    return { ok: false, error: 'Expected numeric columns were missing from the CSV header.' };
  }

  const cleanHeaders = [
    ...options.featureCols,
    options.targetHeader || options.targetCol,
  ];
  const outputRows: string[] = [cleanHeaders.join(',')];
  const limit = options.maxRows ?? 300;

  for (let i = 1; i < lines.length && outputRows.length - 1 < limit; i++) {
    const cells = parseQuotedCsvLine(lines[i]);
    if (cells.length <= Math.max(...featureIndices, targetIndex)) continue;

    const featureVals: number[] = [];
    let valid = true;
    for (const fi of featureIndices) {
      const raw = cells[fi];
      if (raw === '') {
        valid = false;
        break;
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) {
        valid = false;
        break;
      }
      featureVals.push(num);
    }
    if (!valid) continue;

    const rawTarget = cells[targetIndex];
    let targetVal: number;
    if (options.binaryPositiveValue !== undefined) {
      if (rawTarget === '') continue;
      targetVal =
        rawTarget.toLowerCase() === options.binaryPositiveValue.toLowerCase() ? 1 : 0;
    } else {
      if (rawTarget === '') continue;
      const num = Number(rawTarget);
      if (!Number.isFinite(num)) continue;
      targetVal = num;
    }

    outputRows.push([...featureVals, targetVal].join(','));
  }

  if (outputRows.length < 4) {
    return { ok: false, error: 'Not enough valid numeric rows remained after cleaning.' };
  }

  return {
    ok: true,
    csv: outputRows.join('\n'),
    rowCount: outputRows.length - 1,
  };
}

export function cleanGenericCsvText(rawCsv: string, maxRows = 400): string {
  const lines = rawCsv
    .replace(/^\uFEFF/, '')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  if (lines.length <= maxRows + 1) return lines.join('\n');
  return [lines[0], ...lines.slice(1, maxRows + 1)].join('\n');
}

export async function fetchTextWithLimit(
  targetUrl: string,
  maxBytes = 1_500_000,
  timeoutMs = 10_000
): Promise<{ text: string; url: string }> {
  const check = isPublicFetchUrl(targetUrl);
  if (!check.ok) {
    throw new Error(check.error);
  }

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(check.url.toString(), {
      method: 'GET',
      signal: controller.signal,
      headers: { Accept: 'text/csv, text/plain, */*;q=0.1' },
    });

    if (!res.ok) {
      throw new Error(`Remote server responded with HTTP ${res.status}.`);
    }

    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (
      contentType.includes('image/') ||
      contentType.includes('video/') ||
      contentType.includes('audio/') ||
      contentType.includes('application/pdf') ||
      contentType.includes('application/zip') ||
      contentType.includes('text/html')
    ) {
      throw new Error(`URL returned unsupported content (${contentType.split(';')[0]}). Use a raw .csv file link.`);
    }

    const contentLength = Number(res.headers.get('content-length') || '0');
    if (contentLength > maxBytes) {
      throw new Error('CSV file exceeds the 1.5 MB browser limit.');
    }

    const text = await res.text();
    if (new TextEncoder().encode(text).byteLength > maxBytes) {
      throw new Error('CSV file exceeds the 1.5 MB browser limit.');
    }
    if (!text.trim() || !text.includes(',')) {
      throw new Error('Downloaded file does not appear to contain comma-separated CSV rows.');
    }

    return { text, url: res.url || check.url.toString() };
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Request timed out after 10 seconds.');
    }
    if (err instanceof TypeError) {
      throw new Error(
        'Blocked by browser CORS or network error. Download the .csv file and load it using Upload CSV.'
      );
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}
