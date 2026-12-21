export type ActivationFn = 'relu' | 'sigmoid' | 'tanh' | 'linear';
export type OptimizerKey = 'adam' | 'sgd';
export type LossKey = 'meanSquaredError' | 'binaryCrossentropy';

export interface LayerConfig {
  type: 'Dense';
  units: number;
  activation: ActivationFn;
}

export interface FeatureStats {
  means: number[];
  stds: number[];
}

export interface TrainingConfig {
  learningRate: number | string;
  epochs: number | string;
  optimizer: OptimizerKey;
  loss: LossKey;
  normalize: boolean;
}

export type ParsedDataset =
  | {
      ok: true;
      headers: string[];
      featureCount: number;
      rowCount: number;
      xs: number[][];
      ys: number[];
    }
  | {
      ok: false;
      error: string;
    };

export interface SampleDataset {
  name: string;
  description: string;
  csv: string;
  recommendedLayers: LayerConfig[];
  hyperparams: TrainingConfig;
  defaultTestInput: string;
}

export const VALID_ACTIVATIONS: ActivationFn[] = ['relu', 'sigmoid', 'tanh', 'linear'];
export const VALID_OPTIMIZERS: OptimizerKey[] = ['adam', 'sgd'];
export const VALID_LOSSES: LossKey[] = ['meanSquaredError', 'binaryCrossentropy'];

export const SAMPLE_DATASETS: Record<string, SampleDataset> = {
  linear: {
    name: 'Linear Regression (y = 2x + 1)',
    description: '24 samples mapping x to approximately 2x + 1.',
    csv: [
      'x,y',
      '-5,-9.1',
      '-4,-6.9',
      '-3,-5.2',
      '-2,-2.8',
      '-1,-1.1',
      '0,1.1',
      '1,2.9',
      '2,5.2',
      '3,6.8',
      '4,9.1',
      '5,11.0',
      '6,12.8',
      '7,15.2',
      '8,16.9',
      '9,19.1',
      '10,20.8',
      '11,23.2',
      '12,25.0',
      '13,26.8',
      '14,29.1',
      '15,31.0',
      '16,32.9',
      '17,35.2',
      '18,36.8',
    ].join('\n'),
    recommendedLayers: [
      { type: 'Dense', units: 8, activation: 'relu' },
      { type: 'Dense', units: 1, activation: 'linear' },
    ],
    hyperparams: {
      learningRate: 0.05,
      epochs: 120,
      optimizer: 'adam',
      loss: 'meanSquaredError',
      normalize: true,
    },
    defaultTestInput: '20',
  },
  binary: {
    name: 'Binary Classification (x1, x2 -> 0 or 1)',
    description: '36 two-feature samples separated into class 0 and class 1.',
    csv: [
      'x1,x2,y',
      '0.5,0.8,0',
      '1.0,1.2,0',
      '1.2,0.5,0',
      '1.5,1.8,0',
      '1.8,1.1,0',
      '2.0,2.1,0',
      '2.2,0.9,0',
      '2.5,1.6,0',
      '2.8,1.2,0',
      '1.1,2.5,0',
      '1.6,2.8,0',
      '2.1,2.9,0',
      '2.6,2.2,0',
      '0.8,2.0,0',
      '1.9,0.4,0',
      '2.9,1.8,0',
      '3.0,0.9,0',
      '1.4,1.3,0',
      '5.2,5.0,1',
      '5.5,4.2,1',
      '5.8,5.5,1',
      '6.0,4.8,1',
      '6.2,5.9,1',
      '6.5,4.5,1',
      '4.8,5.8,1',
      '5.1,6.1,1',
      '6.8,5.2,1',
      '7.0,6.0,1',
      '4.9,4.9,1',
      '5.7,6.3,1',
      '6.4,6.4,1',
      '5.3,4.6,1',
      '6.1,3.9,1',
      '4.6,5.3,1',
      '7.2,4.8,1',
      '5.9,5.1,1',
    ].join('\n'),
    recommendedLayers: [
      { type: 'Dense', units: 8, activation: 'relu' },
      { type: 'Dense', units: 4, activation: 'relu' },
      { type: 'Dense', units: 1, activation: 'sigmoid' },
    ],
    hyperparams: {
      learningRate: 0.05,
      epochs: 80,
      optimizer: 'adam',
      loss: 'binaryCrossentropy',
      normalize: true,
    },
    defaultTestInput: '6.0, 5.5',
  },
  sine: {
    name: 'Non-Linear Wave (y = sin x)',
    description: '33 samples across [-pi, pi] following a sine wave.',
    csv: (() => {
      const rows = ['x,y'];
      const count = 33;
      for (let i = 0; i < count; i++) {
        const x = -Math.PI + (i / (count - 1)) * Math.PI * 2;
        const y = Math.sin(x);
        rows.push(`${x.toFixed(3)},${y.toFixed(4)}`);
      }
      return rows.join('\n');
    })(),
    recommendedLayers: [
      { type: 'Dense', units: 16, activation: 'tanh' },
      { type: 'Dense', units: 16, activation: 'tanh' },
      { type: 'Dense', units: 1, activation: 'linear' },
    ],
    hyperparams: {
      learningRate: 0.03,
      epochs: 160,
      optimizer: 'adam',
      loss: 'meanSquaredError',
      normalize: true,
    },
    defaultTestInput: '1.57',
  },
};

function parseCsvLine(line: string): string[] {
  return line
    .split(',')
    .map((cell) => cell.trim())
    .filter((cell, _idx, arr) => !(arr.length === 1 && cell === ''));
}

export function isNumericToken(token: unknown): boolean {
  if (token === '' || token === null || token === undefined) return false;
  const n = Number(token);
  return Number.isFinite(n);
}

export function parseCsvDataset(rawText: string): ParsedDataset {
  if (typeof rawText !== 'string' || rawText.trim() === '') {
    return {
      ok: false,
      error: 'Enter at least 2 rows of numeric CSV data (e.g. x,y) or fetch a dataset from Web Search.',
    };
  }

  const rawLines = rawText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  if (rawLines.length < 2) {
    return {
      ok: false,
      error: 'Need at least 2 data rows to train a model.',
    };
  }

  const firstCells = parseCsvLine(rawLines[0]);
  if (firstCells.length < 2) {
    return {
      ok: false,
      error: 'Each row must contain at least 2 comma-separated columns (X and Y).',
    };
  }

  const hasHeader = firstCells.some((c) => !isNumericToken(c));
  const headers = hasHeader
    ? firstCells.map((c, i) => c || (i === firstCells.length - 1 ? 'y' : `x${i + 1}`))
    : firstCells.map((_, i) =>
        i === firstCells.length - 1 ? 'y' : firstCells.length === 2 ? 'x' : `x${i + 1}`
      );

  const startIdx = hasHeader ? 1 : 0;
  const dataLines = rawLines.slice(startIdx);

  if (dataLines.length < 2) {
    return {
      ok: false,
      error: 'Header detected, but at least 2 numeric data rows are required below it.',
    };
  }

  const expectedCols = headers.length;
  const xs: number[][] = [];
  const ys: number[] = [];

  for (let i = 0; i < dataLines.length; i++) {
    const lineNum = startIdx + i + 1;
    const cells = parseCsvLine(dataLines[i]);

    if (cells.length !== expectedCols) {
      return {
        ok: false,
        error: `Row ${lineNum} has ${cells.length} column(s), expected ${expectedCols}.`,
      };
    }

    const nums: number[] = [];
    for (let c = 0; c < cells.length; c++) {
      if (!isNumericToken(cells[c])) {
        return {
          ok: false,
          error: `Row ${lineNum}, column ${c + 1} ("${cells[c]}") is not a valid finite number.`,
        };
      }
      nums.push(Number(cells[c]));
    }

    xs.push(nums.slice(0, expectedCols - 1));
    ys.push(nums[expectedCols - 1]);
  }

  return {
    ok: true,
    headers,
    featureCount: expectedCols - 1,
    rowCount: xs.length,
    xs,
    ys,
  };
}

export function computeFeatureStats(xs: number[][]): FeatureStats {
  if (!Array.isArray(xs) || xs.length === 0) {
    return { means: [], stds: [] };
  }
  const dims = xs[0].length;
  const means = new Array(dims).fill(0);
  const stds = new Array(dims).fill(1);

  for (let d = 0; d < dims; d++) {
    let sum = 0;
    for (let i = 0; i < xs.length; i++) {
      sum += xs[i][d];
    }
    means[d] = sum / xs.length;
  }

  for (let d = 0; d < dims; d++) {
    let sqSum = 0;
    for (let i = 0; i < xs.length; i++) {
      const diff = xs[i][d] - means[d];
      sqSum += diff * diff;
    }
    const variance = sqSum / xs.length;
    const std = Math.sqrt(variance);
    stds[d] = std > 1e-8 ? std : 1;
  }

  return { means, stds };
}

export function applyNormalization(xs: number[][], stats: FeatureStats | null): number[][] {
  if (!stats || !stats.means || stats.means.length === 0) {
    return xs.map((row) => row.slice());
  }
  return xs.map((row) => row.map((val, d) => (val - stats.means[d]) / stats.stds[d]));
}

export function validateArchitecture(
  layers: LayerConfig[],
  featureCount: number
): { ok: true; totalParams: number; layerParams: number[] } | { ok: false; error: string } {
  if (!Array.isArray(layers) || layers.length === 0) {
    return { ok: false, error: 'Add at least one Dense layer before training.' };
  }
  if (!Number.isInteger(featureCount) || featureCount < 1) {
    return { ok: false, error: 'Load valid training data to determine the input shape.' };
  }

  let prevUnits = featureCount;
  let totalParams = 0;
  const layerParams: number[] = [];

  for (let i = 0; i < layers.length; i++) {
    const layer = layers[i];
    if (!layer || layer.type !== 'Dense') {
      return { ok: false, error: `Layer ${i + 1} has an unsupported type.` };
    }
    const units = Number(layer.units);
    if (!Number.isInteger(units) || units < 1 || units > 512) {
      return {
        ok: false,
        error: `Layer ${i + 1} units must be a whole number between 1 and 512.`,
      };
    }
    if (!VALID_ACTIVATIONS.includes(layer.activation)) {
      return { ok: false, error: `Layer ${i + 1} activation "${layer.activation}" is invalid.` };
    }
    const params = prevUnits * units + units;
    layerParams.push(params);
    totalParams += params;
    prevUnits = units;
  }

  const lastLayer = layers[layers.length - 1];
  if (lastLayer.units !== 1) {
    return {
      ok: false,
      error: `The final output layer must have 1 unit to match target Y (currently ${lastLayer.units}).`,
    };
  }

  return { ok: true, totalParams, layerParams };
}

export function validateTrainingConfig(
  dataset: ParsedDataset | null,
  layers: LayerConfig[],
  config: TrainingConfig
): { ok: true; totalParams: number } | { ok: false; error: string } {
  if (!dataset || !dataset.ok) {
    return {
      ok: false,
      error: dataset && !dataset.ok ? dataset.error : 'Load valid training data first.',
    };
  }

  const archCheck = validateArchitecture(layers, dataset.featureCount);
  if (!archCheck.ok) return archCheck;

  const lr = Number(config.learningRate);
  if (!Number.isFinite(lr) || lr <= 0 || lr > 1) {
    return {
      ok: false,
      error: 'Learning rate must be a number greater than 0 and at most 1.',
    };
  }

  const epochs = Number(config.epochs);
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 2000) {
    return {
      ok: false,
      error: 'Epochs must be a whole number between 1 and 2000.',
    };
  }

  if (!VALID_OPTIMIZERS.includes(config.optimizer)) {
    return { ok: false, error: 'Select either Adam or SGD optimizer.' };
  }

  if (!VALID_LOSSES.includes(config.loss)) {
    return { ok: false, error: 'Select either meanSquaredError or binaryCrossentropy loss.' };
  }

  if (config.loss === 'binaryCrossentropy') {
    const invalidTarget = dataset.ys.find((y) => y < 0 || y > 1);
    if (invalidTarget !== undefined) {
      return {
        ok: false,
        error: `binaryCrossentropy requires target Y values between 0 and 1 (found ${invalidTarget}). Switch loss to meanSquaredError or load Binary Classification data.`,
      };
    }
  }

  return { ok: true, totalParams: archCheck.totalParams };
}

export function getOutputLayerWarning(layers: LayerConfig[], loss: LossKey): string | null {
  if (!Array.isArray(layers) || layers.length === 0) return null;
  const last = layers[layers.length - 1];
  if (last.units !== 1) {
    return `Output layer has ${last.units} units; single-target Y requires 1 unit.`;
  }
  if (loss === 'binaryCrossentropy' && last.activation !== 'sigmoid') {
    return 'binaryCrossentropy works best with a sigmoid activation on the final layer.';
  }
  if (loss === 'meanSquaredError' && last.activation === 'sigmoid') {
    return 'A sigmoid output restricts predictions to (0, 1). Use linear activation for general regression.';
  }
  return null;
}

export function parseTestInput(
  rawText: string,
  featureCount: number
): { ok: true; values: number[] } | { ok: false; error: string } {
  if (typeof rawText !== 'string' || rawText.trim() === '') {
    return {
      ok: false,
      error:
        featureCount === 1
          ? 'Enter a numeric test value (e.g. 10).'
          : `Enter ${featureCount} comma-separated numeric values.`,
    };
  }

  const parts = rawText
    .split(',')
    .map((p) => p.trim())
    .filter((p) => p.length > 0);

  if (parts.length !== featureCount) {
    return {
      ok: false,
      error: `Expected ${featureCount} value${featureCount === 1 ? '' : 's'}, received ${parts.length}.`,
    };
  }

  const values: number[] = [];
  for (let i = 0; i < parts.length; i++) {
    if (!isNumericToken(parts[i])) {
      return {
        ok: false,
        error: `"${parts[i]}" is not a valid finite number.`,
      };
    }
    values.push(Number(parts[i]));
  }

  return { ok: true, values };
}

export function formatPrediction(
  rawOutput: number,
  loss: LossKey
): {
  displayValue: string;
  detail: string;
  probability: number | null;
  predictedClass: number | null;
} {
  if (!Number.isFinite(rawOutput)) {
    return {
      displayValue: 'NaN',
      detail: 'Model output diverged. Lower the learning rate and retrain.',
      probability: null,
      predictedClass: null,
    };
  }

  if (loss === 'binaryCrossentropy') {
    const clamped = Math.max(0, Math.min(1, rawOutput));
    const predictedClass = clamped >= 0.5 ? 1 : 0;
    const confidencePct = (predictedClass === 1 ? clamped : 1 - clamped) * 100;
    return {
      displayValue: `Class ${predictedClass}`,
      detail: `Probability: ${(clamped * 100).toFixed(1)}% · Confidence: ${confidencePct.toFixed(1)}%`,
      probability: clamped,
      predictedClass,
    };
  }

  return {
    displayValue: rawOutput.toFixed(4),
    detail: 'Predicted continuous value (regression)',
    probability: null,
    predictedClass: null,
  };
}

export function computeLayerParamCounts(
  layers: LayerConfig[],
  featureCount: number
): { counts: number[]; total: number } {
  const inputDims = Number.isInteger(featureCount) && featureCount > 0 ? featureCount : 1;
  let prev = inputDims;
  let total = 0;
  const counts: number[] = [];
  for (let i = 0; i < layers.length; i++) {
    const units = Number(layers[i].units);
    if (Number.isInteger(units) && units > 0) {
      const p = prev * units + units;
      counts.push(p);
      total += p;
      prev = units;
    } else {
      counts.push(0);
    }
  }
  return { counts, total };
}

export function formatBytes(bytes: number | string | undefined | null): string {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return '--';
  if (n < 1024) return `${n} B`;
  const kb = n / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  const mb = kb / 1024;
  if (mb < 1024) return `${mb.toFixed(1)} MB`;
  const gb = mb / 1024;
  return `${gb.toFixed(2)} GB`;
}

export function sanitizeLibraryName(raw: string, fallback: string): string {
  const cleaned = raw.trim().replace(/[^a-zA-Z0-9 _.-]+/g, '').slice(0, 64).trim();
  return cleaned || fallback;
}
