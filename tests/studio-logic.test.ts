import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SAMPLE_DATASETS,
  applyNormalization,
  computeFeatureStats,
  computeLayerParamCounts,
  formatBytes,
  formatPrediction,
  getOutputLayerWarning,
  parseCsvDataset,
  parseTestInput,
  sanitizeLibraryName,
  validateArchitecture,
  validateTrainingConfig,
} from '../src/lib/studioCore';
import {
  cleanGenericCsvText,
  extractCleanNumericCsv,
  isPublicFetchUrl,
} from '../src/lib/openData';

test('parses valid CSV with header and single feature', () => {
  const parsed = parseCsvDataset('x,y\n1,3\n2,5\n3,7');
  assert.equal(parsed.ok, true);
  if (!parsed.ok) return;
  assert.deepEqual(parsed.headers, ['x', 'y']);
  assert.equal(parsed.featureCount, 1);
  assert.equal(parsed.rowCount, 3);
  assert.deepEqual(parsed.xs, [[1], [2], [3]]);
  assert.deepEqual(parsed.ys, [3, 5, 7]);
});

test('parses valid CSV without header and multiple features', () => {
  const parsed = parseCsvDataset('1,2,0\n3,4,1\n5,6,1');
  assert.equal(parsed.ok, true);
  if (!parsed.ok) return;
  assert.deepEqual(parsed.headers, ['x1', 'x2', 'y']);
  assert.equal(parsed.featureCount, 2);
  assert.deepEqual(parsed.ys, [0, 1, 1]);
});

test('rejects invalid CSV inputs with helpful errors', () => {
  assert.equal(parseCsvDataset('').ok, false);
  assert.equal(parseCsvDataset('x,y\n1,2').ok, false);
  assert.equal(parseCsvDataset('1,2\n3,4,5').ok, false);
  assert.equal(parseCsvDataset('x,y\n1,abc\n2,4').ok, false);
  assert.equal(parseCsvDataset('123\n456').ok, false);
});

test('all built-in sample datasets parse cleanly and pass validation', () => {
  for (const [key, preset] of Object.entries(SAMPLE_DATASETS)) {
    const parsed = parseCsvDataset(preset.csv);
    assert.equal(parsed.ok, true, `Sample dataset ${key} should parse`);
    const valid = validateTrainingConfig(parsed, preset.recommendedLayers, preset.hyperparams);
    assert.equal(valid.ok, true, `Sample dataset ${key} should validate`);
  }
});

test('normalizes features and guards constant columns', () => {
  const xs = [[10], [20], [30]];
  const stats = computeFeatureStats(xs);
  assert.equal(stats.means[0], 20);
  const norm = applyNormalization(xs, stats);
  assert.equal(Math.round(norm[1][0] * 1e6), 0);

  const constantStats = computeFeatureStats([[5], [5], [5]]);
  assert.equal(constantStats.stds[0], 1);
  assert.deepEqual(applyNormalization([[5], [5]], constantStats), [[0], [0]]);
});

test('validates layer stack architecture and parameter counts', () => {
  const arch = computeLayerParamCounts(
    [
      { type: 'Dense', units: 8, activation: 'relu' },
      { type: 'Dense', units: 1, activation: 'linear' },
    ],
    2
  );
  assert.deepEqual(arch.counts, [24, 9]);
  assert.equal(arch.total, 33);

  assert.equal(validateArchitecture([], 1).ok, false);
  assert.equal(
    validateArchitecture([{ type: 'Dense', units: 4, activation: 'relu' }], 1).ok,
    false
  );
});

test('enforces binaryCrossentropy bounds and warns on output mismatch', () => {
  const linearDs = parseCsvDataset(SAMPLE_DATASETS.linear.csv);
  const check = validateTrainingConfig(
    linearDs,
    [
      { type: 'Dense', units: 8, activation: 'relu' },
      { type: 'Dense', units: 1, activation: 'sigmoid' },
    ],
    {
      learningRate: 0.05,
      epochs: 50,
      optimizer: 'adam',
      loss: 'binaryCrossentropy',
      normalize: true,
    }
  );
  assert.equal(check.ok, false);
  assert.ok(
    getOutputLayerWarning(
      [{ type: 'Dense', units: 1, activation: 'linear' }],
      'binaryCrossentropy'
    )
  );
  assert.equal(
    getOutputLayerWarning(
      [{ type: 'Dense', units: 1, activation: 'sigmoid' }],
      'binaryCrossentropy'
    ),
    null
  );
});

test('formats predictions, storage sizes, and Drive library filenames safely', () => {
  assert.deepEqual(parseTestInput('12.5', 1), { ok: true, values: [12.5] });
  assert.equal(parseTestInput('abc', 1).ok, false);
  assert.equal(formatPrediction(21.123456, 'meanSquaredError').displayValue, '21.1235');
  assert.equal(formatPrediction(0.87, 'binaryCrossentropy').displayValue, 'Class 1');
  assert.equal(formatPrediction(NaN, 'meanSquaredError').displayValue, 'NaN');

  assert.equal(formatBytes(512), '512 B');
  assert.equal(formatBytes(400 * 1024 * 1024 * 1024), '400.00 GB');
  assert.equal(sanitizeLibraryName('My Model / v1: <test>', 'fallback'), 'My Model  v1 test');
  assert.equal(sanitizeLibraryName('///', 'default-name'), 'default-name');
});

test('validates public CSV fetch URLs and blocks local or private hosts', () => {
  assert.equal(isPublicFetchUrl('https://raw.githubusercontent.com/user/repo/main/data.csv').ok, true);
  assert.equal(isPublicFetchUrl('http://localhost:3000/data.csv').ok, false);
  assert.equal(isPublicFetchUrl('http://127.0.0.1/secret').ok, false);
  assert.equal(isPublicFetchUrl('http://192.168.1.5/file.csv').ok, false);
  assert.equal(isPublicFetchUrl('file:///etc/passwd').ok, false);
  assert.equal(isPublicFetchUrl('not-a-url').ok, false);
});

test('extracts clean numeric CSV columns with quoted fields and binary mapping', () => {
  const sample = [
    '"sepal_length","petal_length","species"',
    '5.1,1.4,"setosa"',
    '4.9,1.4,"setosa"',
    '6.4,4.5,"versicolor"',
    ',4.2,"versicolor"',
    '6.7,5.2,"virginica"',
  ].join('\n');

  const extracted = extractCleanNumericCsv(sample, {
    featureCols: ['sepal_length', 'petal_length'],
    targetCol: 'species',
    binaryPositiveValue: 'setosa',
    targetHeader: 'is_setosa',
  });
  assert.equal(extracted.ok, true);
  if (!extracted.ok) return;
  assert.equal(extracted.rowCount, 4);
  assert.equal(
    extracted.csv,
    [
      'sepal_length,petal_length,is_setosa',
      '5.1,1.4,1',
      '4.9,1.4,1',
      '6.4,4.5,0',
      '6.7,5.2,0',
    ].join('\n')
  );
  assert.equal(cleanGenericCsvText('a,b\n1,2\n3,4\n5,6', 2), 'a,b\n1,2\n3,4');
});
