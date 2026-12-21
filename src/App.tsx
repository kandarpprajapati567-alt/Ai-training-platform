import { useEffect, useMemo, useRef, useState } from 'react';
import * as tf from '@tensorflow/tfjs';
import {
  Chart,
  Filler,
  Legend,
  LinearScale,
  CategoryScale,
  LineController,
  LineElement,
  PointElement,
  ScatterController,
  Tooltip,
  type ChartDataset,
} from 'chart.js';
import type { User } from 'firebase/auth';
import { Cloud, Download, Plus, Upload } from 'lucide-react';
import {
  SAMPLE_DATASETS,
  VALID_ACTIVATIONS,
  applyNormalization,
  computeFeatureStats,
  computeLayerParamCounts,
  formatPrediction,
  getOutputLayerWarning,
  parseCsvDataset,
  parseTestInput,
  sanitizeLibraryName,
  validateArchitecture,
  validateTrainingConfig,
  type ActivationFn,
  type FeatureStats,
  type LayerConfig,
  type LossKey,
  type OptimizerKey,
} from './lib/studioCore';
import {
  clearCachedToken,
  googleSignIn,
  initAuth,
  logout,
} from './lib/auth';
import {
  DriveAuthError,
  arrayBufferToBase64,
  base64ToArrayBuffer,
  deleteDriveFile,
  ensureLibraryFolder,
  getDriveQuota,
  listLibraryItems,
  loadFileTextFromDrive,
  saveDatasetToDrive,
  saveModelToDrive,
  type DriveLibraryItem,
  type DriveQuota,
  type SavedModelBundle,
} from './lib/drive';
import { WebDataSearchPanel } from './components/WebDataSearchPanel';
import { CloudLibraryPanel } from './components/CloudLibraryPanel';

Chart.register(
  LineController,
  ScatterController,
  LineElement,
  PointElement,
  LinearScale,
  CategoryScale,
  Filler,
  Tooltip,
  Legend
);

interface LogEntry {
  id: number;
  time: string;
  kind: 'info' | 'epoch' | 'ok' | 'warn' | 'err';
  message: string;
}

interface TrainedMeta {
  featureCount: number;
  headers: string[];
  loss: LossKey;
  optimizer: OptimizerKey;
  normalize: boolean;
  stats: FeatureStats | null;
  epochsCompleted: number;
  finalLoss: number | null;
  finalAccuracy: number | null;
}

function nowTimeStr(): string {
  return new Date().toTimeString().slice(0, 8);
}

const LOG_LABELS: Record<LogEntry['kind'], string> = {
  info: 'INFO',
  epoch: 'EPOCH',
  ok: 'READY',
  warn: 'WARN',
  err: 'ERROR',
};

const LOG_COLORS: Record<LogEntry['kind'], string> = {
  info: 'text-[#93C5FD]',
  epoch: 'text-[#9AA7BD]',
  ok: 'text-[#6EE7B7]',
  warn: 'text-[#FCD34D]',
  err: 'text-[#FCA5A5]',
};

export default function App() {
  // Data state
  const [sampleKey, setSampleKey] = useState<string>('linear');
  const [csvText, setCsvText] = useState<string>('');
  const [dataError, setDataError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Architecture state
  const [layers, setLayers] = useState<LayerConfig[]>([
    { type: 'Dense', units: 8, activation: 'relu' },
    { type: 'Dense', units: 1, activation: 'linear' },
  ]);
  const [showAddLayer, setShowAddLayer] = useState(false);
  const [newLayerUnits, setNewLayerUnits] = useState('8');
  const [newLayerActivation, setNewLayerActivation] = useState<ActivationFn>('relu');
  const [archError, setArchError] = useState<string | null>(null);

  // Training hyperparameter state
  const [learningRate, setLearningRate] = useState('0.05');
  const [epochs, setEpochs] = useState('120');
  const [optimizer, setOptimizer] = useState<OptimizerKey>('adam');
  const [lossFn, setLossFn] = useState<LossKey>('meanSquaredError');
  const [normalize, setNormalize] = useState(true);
  const [trainError, setTrainError] = useState<string | null>(null);

  // Training runtime state
  const modelRef = useRef<tf.LayersModel | null>(null);
  const stopFlagRef = useRef(false);
  const [trainedMeta, setTrainedMeta] = useState<TrainedMeta | null>(null);
  const [isTraining, setIsTraining] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [progressStatus, setProgressStatus] = useState('Idle');
  const [statusLabel, setStatusLabel] = useState<'Ready' | 'Training' | 'Trained' | 'Stopped' | 'Error'>('Ready');
  const [epochDisplay, setEpochDisplay] = useState('0 / 0');
  const [lossDisplay, setLossDisplay] = useState('--');
  const [accDisplay, setAccDisplay] = useState('--');
  const [chartMetricsNote, setChartMetricsNote] = useState('Waiting for run');
  const [hasMetricsCurve, setHasMetricsCurve] = useState(false);

  // Charts refs
  const metricsCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const metricsChartRef = useRef<Chart | null>(null);
  const fitCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fitChartRef = useRef<Chart | null>(null);
  const epochLabelsRef = useRef<number[]>([]);
  const lossHistoryRef = useRef<Array<number | null>>([]);
  const accHistoryRef = useRef<Array<number | null>>([]);

  // Logs
  const logIdRef = useRef(1);
  const logBoxRef = useRef<HTMLDivElement | null>(null);
  const [logs, setLogs] = useState<LogEntry[]>([
    {
      id: 0,
      time: nowTimeStr(),
      kind: 'ok',
      message:
        'Studio ready. Load sample data, pull a free online dataset, upload CSV, or connect your Google Drive Library.',
    },
  ]);

  // Inference & export state
  const [testInput, setTestInput] = useState('');
  const [predictError, setPredictError] = useState<string | null>(null);
  const [predictionOutput, setPredictionOutput] = useState('--');
  const [predictionDetail, setPredictionDetail] = useState(
    'Train or load a model to unlock live predictions.'
  );
  const [predictionProb, setPredictionProb] = useState<number | null>(null);
  const [lastTestPoint, setLastTestPoint] = useState<{ x: number[]; y: number } | null>(null);
  const [predictionHistory, setPredictionHistory] = useState<Array<{ input: string; output: string }>>([]);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  // Google Drive Auth & Library state
  const [isCheckingAuth, setIsCheckingAuth] = useState(true);
  const [needsAuth, setNeedsAuth] = useState(true);
  const [driveUser, setDriveUser] = useState<User | null>(null);
  const [driveToken, setDriveToken] = useState<string | null>(null);
  const [driveFolderId, setDriveFolderId] = useState<string | null>(null);
  const [driveQuota, setDriveQuota] = useState<DriveQuota | null>(null);
  const [libraryItems, setLibraryItems] = useState<DriveLibraryItem[]>([]);
  const [isSigningIn, setIsSigningIn] = useState(false);
  const [isLoadingLibrary, setIsLoadingLibrary] = useState(false);
  const [isSavingDataset, setIsSavingDataset] = useState(false);
  const [isSavingModel, setIsSavingModel] = useState(false);
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [librarySuccess, setLibrarySuccess] = useState<string | null>(null);

  function addLog(kind: LogEntry['kind'], message: string) {
    setLogs((prev) => {
      const next = [...prev, { id: logIdRef.current++, time: nowTimeStr(), kind, message }];
      return next.length > 250 ? next.slice(next.length - 250) : next;
    });
  }

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [logs]);

  // Derived parsed dataset
  const parsedDataset = useMemo(() => {
    if (!csvText.trim()) return null;
    return parseCsvDataset(csvText);
  }, [csvText]);

  useEffect(() => {
    if (parsedDataset && !parsedDataset.ok) {
      setDataError(parsedDataset.error);
    } else {
      setDataError(null);
    }
  }, [parsedDataset]);

  const featureCount = parsedDataset && parsedDataset.ok ? parsedDataset.featureCount : 1;
  const paramSummary = useMemo(
    () => computeLayerParamCounts(layers, featureCount),
    [layers, featureCount]
  );
  const archWarning = useMemo(
    () => getOutputLayerWarning(layers, lossFn),
    [layers, lossFn]
  );

  const isBinaryLoss = lossFn === 'binaryCrossentropy';

  // Init Firebase Auth listener
  useEffect(() => {
    const unsubscribe = initAuth(
      (signedInUser, token) => {
        setDriveUser(signedInUser);
        setDriveToken(token);
        setNeedsAuth(false);
        setIsCheckingAuth(false);
      },
      () => {
        setDriveUser(null);
        setDriveToken(null);
        setDriveFolderId(null);
        setDriveQuota(null);
        setLibraryItems([]);
        setNeedsAuth(true);
        setIsCheckingAuth(false);
      }
    );
    return unsubscribe;
  }, []);

  // Load Drive folder, quota, and library whenever token becomes active
  useEffect(() => {
    if (!driveToken) return;
    void refreshDriveLibrary(driveToken);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [driveToken]);

  // Cleanup TF.js model and charts on unmount
  useEffect(() => {
    return () => {
      metricsChartRef.current?.destroy();
      fitChartRef.current?.destroy();
      if (modelRef.current) {
        try {
          modelRef.current.dispose();
        } catch {
          // ignore
        }
      }
    };
  }, []);

  // Re-render Data & Fit chart whenever dataset, trainedMeta, or test point changes
  useEffect(() => {
    renderFitChart();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [parsedDataset, trainedMeta, lastTestPoint]);

  function disposeCurrentModel() {
    if (modelRef.current) {
      try {
        modelRef.current.dispose();
      } catch {
        // ignore
      }
      modelRef.current = null;
    }
    setTrainedMeta(null);
    setLastTestPoint(null);
    setPredictionOutput('--');
    setPredictionDetail('Train or load a model to unlock live predictions.');
    setPredictionProb(null);
    setExportStatus(null);
    setExportError(null);
    setPredictError(null);
  }

  function resetDashboard() {
    epochLabelsRef.current = [];
    lossHistoryRef.current = [];
    accHistoryRef.current = [];
    setHasMetricsCurve(false);
    setStatusLabel('Ready');
    setEpochDisplay('0 / 0');
    setLossDisplay('--');
    setAccDisplay('--');
    setChartMetricsNote('Waiting for run');
    setProgressPct(0);
    setProgressStatus('Idle');
    if (metricsChartRef.current) {
      metricsChartRef.current.destroy();
      metricsChartRef.current = null;
    }
  }

  function initMetricsChart(isBinary: boolean) {
    const canvas = metricsCanvasRef.current;
    if (!canvas) return;
    metricsChartRef.current?.destroy();

    const datasets: ChartDataset<'line', Array<number | null>>[] = [
      {
        label: 'Loss',
        data: lossHistoryRef.current,
        borderColor: '#3b82f6',
        backgroundColor: 'rgba(59, 130, 246, 0.14)',
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0,
        pointHoverRadius: 4,
        fill: true,
        yAxisID: 'yLoss',
      },
    ];

    const scales: Record<string, unknown> = {
      x: {
        grid: { color: 'rgba(148, 163, 184, 0.08)' },
        ticks: {
          color: '#76849d',
          font: { family: 'JetBrains Mono, monospace', size: 11 },
          maxTicksLimit: 8,
        },
      },
      yLoss: {
        type: 'linear',
        position: 'left',
        beginAtZero: true,
        grid: { color: 'rgba(148, 163, 184, 0.10)' },
        ticks: {
          color: '#93c5fd',
          font: { family: 'JetBrains Mono, monospace', size: 11 },
          maxTicksLimit: 6,
        },
      },
    };

    if (isBinary) {
      datasets.push({
        label: 'Accuracy (%)',
        data: accHistoryRef.current,
        borderColor: '#10b981',
        backgroundColor: 'rgba(16, 185, 129, 0.08)',
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0,
        pointHoverRadius: 4,
        fill: false,
        yAxisID: 'yAcc',
      });
      scales.yAcc = {
        type: 'linear',
        position: 'right',
        min: 0,
        max: 100,
        grid: { drawOnChartArea: false },
        ticks: {
          color: '#6ee7b7',
          font: { family: 'JetBrains Mono, monospace', size: 11 },
          callback: (v: string | number) => `${v}%`,
          maxTicksLimit: 5,
        },
      };
    }

    setHasMetricsCurve(true);
    metricsChartRef.current = new Chart(canvas, {
      type: 'line',
      data: { labels: epochLabelsRef.current, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'end',
            labels: {
              color: '#9aa7bd',
              boxWidth: 10,
              boxHeight: 2,
              font: { family: 'DM Sans, sans-serif', size: 12 },
            },
          },
          tooltip: {
            backgroundColor: '#111620',
            titleColor: '#f0f4f8',
            bodyColor: '#cbd5e1',
            borderColor: '#313e56',
            borderWidth: 1,
          },
        },
        scales: scales as never,
      },
    });
  }

  function compute1DCurvePoints() {
    if (!modelRef.current || !trainedMeta || !parsedDataset || !parsedDataset.ok) return [];
    if (parsedDataset.featureCount !== 1 || trainedMeta.featureCount !== 1) return [];

    const xs = parsedDataset.xs.map((r) => r[0]);
    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    if (lastTestPoint && lastTestPoint.x.length === 1) {
      minX = Math.min(minX, lastTestPoint.x[0]);
      maxX = Math.max(maxX, lastTestPoint.x[0]);
    }
    const span = Math.max(1e-3, maxX - minX);
    const steps = 40;
    const samples: number[][] = [];
    for (let i = 0; i <= steps; i++) {
      samples.push([minX + (span * i) / steps]);
    }

    const prepared = trainedMeta.normalize
      ? applyNormalization(samples, trainedMeta.stats)
      : samples;

    let preds: number[] = [];
    tf.tidy(() => {
      const inputTensor = tf.tensor2d(prepared, [samples.length, 1]);
      const outTensor = modelRef.current!.predict(inputTensor) as tf.Tensor;
      preds = Array.from(outTensor.dataSync());
    });

    return samples.map((row, idx) => ({
      x: row[0],
      y: Number.isFinite(preds[idx]) ? preds[idx] : null,
    }));
  }

  function renderFitChart() {
    const canvas = fitCanvasRef.current;
    if (!canvas) return;
    fitChartRef.current?.destroy();
    fitChartRef.current = null;

    if (!parsedDataset || !parsedDataset.ok || parsedDataset.featureCount > 2) return;

    const ds = parsedDataset;
    const chartDatasets: ChartDataset<'scatter' | 'line', Array<{ x: number; y: number | null }>>[] = [];

    if (ds.featureCount === 1) {
      chartDatasets.push({
        label: 'Training Data',
        type: 'scatter',
        data: ds.xs.map((r, i) => ({ x: r[0], y: ds.ys[i] })),
        backgroundColor: 'rgba(148, 163, 184, 0.78)',
        borderColor: '#cbd5e1',
        pointRadius: 3.5,
        borderWidth: 1,
      });

      if (modelRef.current && trainedMeta && trainedMeta.featureCount === 1) {
        chartDatasets.push({
          label: 'Model Fit',
          type: 'line',
          data: compute1DCurvePoints(),
          borderColor: '#3b82f6',
          backgroundColor: '#3b82f6',
          borderWidth: 2,
          pointRadius: 0,
          pointStyle: 'line',
          tension: 0.15,
        });
      }

      if (lastTestPoint && lastTestPoint.x.length === 1) {
        chartDatasets.push({
          label: 'Prediction',
          type: 'scatter',
          data: [{ x: lastTestPoint.x[0], y: lastTestPoint.y }],
          backgroundColor: '#10b981',
          borderColor: '#ffffff',
          borderWidth: 1.5,
          pointRadius: 6,
        });
      }
    } else {
      const class0: Array<{ x: number; y: number }> = [];
      const class1: Array<{ x: number; y: number }> = [];
      ds.xs.forEach((r, i) => {
        const pt = { x: r[0], y: r[1] };
        if (ds.ys[i] >= 0.5) class1.push(pt);
        else class0.push(pt);
      });
      chartDatasets.push({
        label: 'Class 0',
        type: 'scatter',
        data: class0,
        backgroundColor: 'rgba(59, 130, 246, 0.75)',
        borderColor: '#93c5fd',
        borderWidth: 1,
        pointRadius: 4,
      });
      chartDatasets.push({
        label: 'Class 1',
        type: 'scatter',
        data: class1,
        backgroundColor: 'rgba(16, 185, 129, 0.78)',
        borderColor: '#6ee7b7',
        borderWidth: 1,
        pointRadius: 4,
      });
      if (lastTestPoint && lastTestPoint.x.length === 2) {
        chartDatasets.push({
          label: 'Test Point',
          type: 'scatter',
          data: [{ x: lastTestPoint.x[0], y: lastTestPoint.x[1] }],
          backgroundColor: '#f59e0b',
          borderColor: '#ffffff',
          borderWidth: 1.5,
          pointRadius: 7,
        });
      }
    }

    fitChartRef.current = new Chart(canvas, {
      type: 'scatter',
      data: { datasets: chartDatasets as never },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        plugins: {
          legend: {
            display: true,
            position: 'top',
            align: 'end',
            labels: {
              color: '#9aa7bd',
              boxWidth: 10,
              boxHeight: 8,
              padding: 12,
              usePointStyle: true,
              font: { family: 'DM Sans, sans-serif', size: 11 },
            },
          },
          tooltip: {
            backgroundColor: '#111620',
            titleColor: '#f0f4f8',
            bodyColor: '#cbd5e1',
            borderColor: '#313e56',
            borderWidth: 1,
          },
        },
        scales: {
          x: {
            title: {
              display: true,
              text: ds.headers[0] || 'X1',
              color: '#76849d',
              font: { family: 'JetBrains Mono, monospace', size: 11 },
            },
            grid: { color: 'rgba(148, 163, 184, 0.08)' },
            ticks: {
              color: '#76849d',
              font: { family: 'JetBrains Mono, monospace', size: 11 },
              maxTicksLimit: 6,
            },
          },
          y: {
            title: {
              display: true,
              text: ds.headers[1] || 'Y',
              color: '#76849d',
              font: { family: 'JetBrains Mono, monospace', size: 11 },
            },
            grid: { color: 'rgba(148, 163, 184, 0.10)' },
            ticks: {
              color: '#76849d',
              font: { family: 'JetBrains Mono, monospace', size: 11 },
              maxTicksLimit: 6,
            },
          },
        },
      },
    });
  }

  function handleLoadSample() {
    const preset = SAMPLE_DATASETS[sampleKey];
    if (!preset) return;
    disposeCurrentModel();
    setPredictionHistory([]);
    setCsvText(preset.csv);
    setLayers(preset.recommendedLayers.map((l) => ({ ...l })));
    setLearningRate(String(preset.hyperparams.learningRate));
    setEpochs(String(preset.hyperparams.epochs));
    setOptimizer(preset.hyperparams.optimizer);
    setLossFn(preset.hyperparams.loss);
    setNormalize(preset.hyperparams.normalize);
    setTestInput(preset.defaultTestInput);
    setTrainError(null);
    setArchError(null);
    resetDashboard();
    addLog('info', `Loaded sample "${preset.name}".`);
  }

  function handleLoadExternalCsv(
    csv: string,
    title: string,
    suggestedLoss?: LossKey,
    sourceNote?: string
  ) {
    disposeCurrentModel();
    setPredictionHistory([]);
    setCsvText(csv);
    if (suggestedLoss) {
      setLossFn(suggestedLoss);
      const parsed = parseCsvDataset(csv);
      if (parsed.ok) {
        if (suggestedLoss === 'binaryCrossentropy') {
          setLayers([
            { type: 'Dense', units: 8, activation: 'relu' },
            { type: 'Dense', units: 4, activation: 'relu' },
            { type: 'Dense', units: 1, activation: 'sigmoid' },
          ]);
        } else {
          setLayers([
            { type: 'Dense', units: 12, activation: 'relu' },
            { type: 'Dense', units: 1, activation: 'linear' },
          ]);
        }
      }
    }
    setTestInput('');
    setTrainError(null);
    setArchError(null);
    resetDashboard();
    addLog('ok', `Loaded "${title}"${sourceNote ? ` (${sourceNote})` : ''}.`);
  }

  function handleUploadCsvFile(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      handleLoadExternalCsv(String(reader.result || ''), file.name, undefined, 'local CSV');
    };
    reader.onerror = () => {
      setDataError(`Could not read file "${file.name}".`);
    };
    reader.readAsText(file);
    e.target.value = '';
  }

  function handleAddLayerConfirm() {
    const units = parseInt(newLayerUnits, 10);
    if (!Number.isInteger(units) || units < 1 || units > 512) {
      setArchError('Units must be a whole number between 1 and 512.');
      return;
    }
    setArchError(null);
    const layer: LayerConfig = { type: 'Dense', units, activation: newLayerActivation };
    setLayers((prev) => {
      if (prev.length > 0 && prev[prev.length - 1].units === 1) {
        return [...prev.slice(0, -1), layer, prev[prev.length - 1]];
      }
      return [...prev, layer];
    });
    setShowAddLayer(false);
    addLog('info', `Added Dense layer (${units} units, ${newLayerActivation}).`);
  }

  function handleFixOutputLayer() {
    const targetAct: ActivationFn = isBinaryLoss ? 'sigmoid' : 'linear';
    setLayers((prev) => {
      if (prev.length === 0) return [{ type: 'Dense', units: 1, activation: targetAct }];
      return [...prev.slice(0, -1), { ...prev[prev.length - 1], units: 1, activation: targetAct }];
    });
    setArchError(null);
    addLog('info', `Updated output layer to 1 unit (${targetAct}).`);
  }

  async function handleTrainModel() {
    if (isTraining) return;

    const config = {
      learningRate,
      epochs,
      optimizer,
      loss: lossFn,
      normalize,
    };
    const check = validateTrainingConfig(parsedDataset, layers, config);
    if (!check.ok || !parsedDataset || !parsedDataset.ok) {
      const msg = !check.ok ? check.error : 'Load valid training data first.';
      setTrainError(msg);
      setStatusLabel('Error');
      addLog('err', msg);
      return;
    }

    setTrainError(null);
    setArchError(null);
    setExportStatus(null);
    setExportError(null);

    const ds = parsedDataset;
    const lr = Number(learningRate);
    const totalEpochs = Number(epochs);
    const binaryMode = lossFn === 'binaryCrossentropy';

    disposeCurrentModel();
    resetDashboard();
    initMetricsChart(binaryMode);
    setIsTraining(true);
    stopFlagRef.current = false;
    setStatusLabel('Training');
    setEpochDisplay(`0 / ${totalEpochs}`);
    setChartMetricsNote(`${optimizer.toUpperCase()} · lr ${lr}`);
    setProgressStatus(`Starting (${totalEpochs} epochs)...`);

    addLog(
      'info',
      `Training started: ${layers.length} layer(s), ${check.totalParams} params, ${optimizer.toUpperCase()}(lr=${lr}), ${lossFn}, ${totalEpochs} epochs.`
    );

    let xTensor: tf.Tensor2D | null = null;
    let yTensor: tf.Tensor2D | null = null;

    try {
      const stats = normalize ? computeFeatureStats(ds.xs) : null;
      const preparedX = normalize ? applyNormalization(ds.xs, stats) : ds.xs;

      const model = tf.sequential();
      layers.forEach((layer, idx) => {
        model.add(
          tf.layers.dense({
            units: Number(layer.units),
            activation: layer.activation,
            ...(idx === 0 ? { inputShape: [ds.featureCount] } : {}),
          })
        );
      });

      const opt = optimizer === 'adam' ? tf.train.adam(lr) : tf.train.sgd(lr);
      model.compile({
        optimizer: opt,
        loss: lossFn,
        metrics: binaryMode ? ['accuracy'] : [],
      });

      xTensor = tf.tensor2d(preparedX, [ds.rowCount, ds.featureCount]);
      yTensor = tf.tensor2d(
        ds.ys.map((y) => [y]),
        [ds.rowCount, 1]
      );

      modelRef.current = model;
      const batchSize = Math.min(ds.rowCount, Math.max(8, Math.min(32, ds.rowCount)));
      const logEvery = totalEpochs <= 20 ? 1 : Math.max(1, Math.floor(totalEpochs / 15));

      const summary: { epochsCompleted: number; lastLoss: number | null; lastAcc: number | null } = {
        epochsCompleted: 0,
        lastLoss: null,
        lastAcc: null,
      };

      await model.fit(xTensor, yTensor, {
        epochs: totalEpochs,
        batchSize,
        shuffle: true,
        callbacks: {
          onEpochEnd: async (epoch, logsObj) => {
            const epNum = epoch + 1;
            const lossVal = logsObj?.loss ?? NaN;
            const accRaw =
              logsObj && logsObj.acc !== undefined
                ? Number(logsObj.acc)
                : logsObj && logsObj.accuracy !== undefined
                  ? Number(logsObj.accuracy)
                  : NaN;
            const accPct = binaryMode && Number.isFinite(accRaw) ? accRaw * 100 : null;

            summary.epochsCompleted = epNum;
            summary.lastLoss = Number.isFinite(lossVal) ? lossVal : null;
            summary.lastAcc = accPct;

            epochLabelsRef.current.push(epNum);
            lossHistoryRef.current.push(summary.lastLoss);
            if (binaryMode) accHistoryRef.current.push(accPct);
            metricsChartRef.current?.update('none');

            setEpochDisplay(`${epNum} / ${totalEpochs}`);
            setLossDisplay(summary.lastLoss !== null ? summary.lastLoss.toFixed(4) : 'NaN');
            if (binaryMode) {
              setAccDisplay(accPct !== null ? `${accPct.toFixed(1)}%` : '--');
            } else {
              setAccDisplay(
                summary.lastLoss !== null && summary.lastLoss >= 0
                  ? Math.sqrt(summary.lastLoss).toFixed(4)
                  : '--'
              );
            }
            setProgressPct(Math.round((epNum / totalEpochs) * 100));
            setProgressStatus(`Epoch ${epNum} of ${totalEpochs}`);

            if (epNum === 1 || epNum === totalEpochs || epNum % logEvery === 0 || stopFlagRef.current) {
              const extra = binaryMode && accPct !== null ? ` · acc ${accPct.toFixed(1)}%` : '';
              addLog(
                'epoch',
                `${epNum}/${totalEpochs} — loss ${summary.lastLoss !== null ? summary.lastLoss.toFixed(4) : 'NaN'}${extra}`
              );
            }

            if (stopFlagRef.current) {
              model.stopTraining = true;
            }
            await tf.nextFrame();
          },
        },
      });

      setTrainedMeta({
        featureCount: ds.featureCount,
        headers: ds.headers,
        loss: lossFn,
        optimizer,
        normalize,
        stats,
        epochsCompleted: summary.epochsCompleted,
        finalLoss: summary.lastLoss,
        finalAccuracy: summary.lastAcc,
      });

      if (stopFlagRef.current) {
        setStatusLabel('Stopped');
        setProgressStatus(`Stopped at epoch ${summary.epochsCompleted}`);
        addLog('warn', `Training stopped at epoch ${summary.epochsCompleted}/${totalEpochs}.`);
      } else {
        setStatusLabel('Trained');
        setProgressPct(100);
        setProgressStatus(`Completed (${totalEpochs} epochs)`);
        addLog(
          'ok',
          `Training complete. Final loss: ${summary.lastLoss !== null ? summary.lastLoss.toFixed(4) : 'NaN'}. Ready to predict, export, or save to Google Drive.`
        );
      }
      setPredictionDetail('Enter a test input above and click Predict.');
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setTrainError(msg);
      setStatusLabel('Error');
      setProgressStatus('Failed');
      addLog('err', `Training failed: ${msg}`);
      disposeCurrentModel();
    } finally {
      xTensor?.dispose();
      yTensor?.dispose();
      setIsTraining(false);
    }
  }

  function handlePredict() {
    if (!modelRef.current || !trainedMeta) {
      setPredictError('Train or load a model first before running predictions.');
      return;
    }
    const parsed = parseTestInput(testInput, trainedMeta.featureCount);
    if (!parsed.ok) {
      setPredictError(parsed.error);
      return;
    }
    setPredictError(null);
    try {
      const prepared = trainedMeta.normalize
        ? applyNormalization([parsed.values], trainedMeta.stats)
        : [parsed.values];

      let rawOut = NaN;
      tf.tidy(() => {
        const input = tf.tensor2d(prepared, [1, trainedMeta.featureCount]);
        const output = modelRef.current!.predict(input) as tf.Tensor;
        rawOut = output.dataSync()[0];
      });

      const formatted = formatPrediction(rawOut, trainedMeta.loss);
      setPredictionOutput(formatted.displayValue);
      setPredictionDetail(formatted.detail);
      setPredictionProb(formatted.probability);
      setLastTestPoint({ x: parsed.values, y: rawOut });
      setPredictionHistory((prev) =>
        [{ input: parsed.values.join(', '), output: formatted.displayValue }, ...prev].slice(0, 5)
      );
      addLog('info', `Predict([${parsed.values.join(', ')}]) → ${formatted.displayValue}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setPredictError(msg);
      addLog('err', `Prediction error: ${msg}`);
    }
  }

  async function handleDownloadLocalModel() {
    if (!modelRef.current) return;
    setExportError(null);
    setExportStatus(null);
    try {
      await modelRef.current.save('downloads://my-custom-ai-model');
      setExportStatus('Saved my-custom-ai-model.json and weights file to your browser downloads.');
      addLog('ok', "Model exported via model.save('downloads://my-custom-ai-model').");
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setExportError(msg);
      addLog('err', `Model export failed: ${msg}`);
    }
  }

  // Google Drive Handlers
  async function handleGoogleSignIn() {
    setIsSigningIn(true);
    setAuthNotice(null);
    setLibraryError(null);
    try {
      const { user, accessToken } = await googleSignIn();
      setDriveUser(user);
      setDriveToken(accessToken);
      setNeedsAuth(false);
      addLog('ok', `Connected Google Drive (${user.email || 'account'}).`);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Sign-in was cancelled or blocked. Allow pop-ups and try again.';
      setAuthNotice(msg);
    } finally {
      setIsSigningIn(false);
    }
  }

  async function handleSignOut() {
    await logout();
    clearCachedToken();
    setDriveUser(null);
    setDriveToken(null);
    setDriveFolderId(null);
    setDriveQuota(null);
    setLibraryItems([]);
    setNeedsAuth(true);
    setLibraryError(null);
    setLibrarySuccess(null);
    addLog('info', 'Disconnected Google Drive.');
  }

  function handleDriveAuthError() {
    clearCachedToken();
    setDriveToken(null);
    setNeedsAuth(true);
    setAuthNotice('Your Google Drive session expired. Please sign in again.');
  }

  async function refreshDriveLibrary(tokenOverride?: string) {
    const token = tokenOverride || driveToken;
    if (!token) return;
    setIsLoadingLibrary(true);
    setLibraryError(null);
    try {
      const [folderId, quota] = await Promise.all([
        ensureLibraryFolder(token),
        getDriveQuota(token),
      ]);
      setDriveFolderId(folderId);
      setDriveQuota(quota);
      const items = await listLibraryItems(token, folderId);
      setLibraryItems(items);
    } catch (err) {
      if (err instanceof DriveAuthError) {
        handleDriveAuthError();
      } else {
        setLibraryError(err instanceof Error ? err.message : 'Could not load Google Drive library.');
      }
    } finally {
      setIsLoadingLibrary(false);
    }
  }

  async function handleSaveDatasetToDrive(rawName: string) {
    if (!driveToken || !driveFolderId || !parsedDataset || !parsedDataset.ok) return;
    const name = sanitizeLibraryName(rawName, 'dataset');
    setIsSavingDataset(true);
    setLibraryError(null);
    setLibrarySuccess(null);
    try {
      const summary = `${parsedDataset.rowCount} rows · ${parsedDataset.featureCount} feature${parsedDataset.featureCount === 1 ? '' : 's'}`;
      await saveDatasetToDrive(driveToken, driveFolderId, name, csvText.trim(), summary);
      setLibrarySuccess(`Dataset "${name}" saved to Google Drive.`);
      addLog('ok', `Saved dataset "${name}.csv" to Google Drive Library.`);
      await refreshDriveLibrary();
    } catch (err) {
      if (err instanceof DriveAuthError) handleDriveAuthError();
      else setLibraryError(err instanceof Error ? err.message : 'Failed to save dataset.');
    } finally {
      setIsSavingDataset(false);
    }
  }

  async function handleSaveModelToDrive(rawName: string) {
    if (!driveToken || !driveFolderId || !modelRef.current || !trainedMeta) return;
    const name = sanitizeLibraryName(rawName, 'my-neural-model');
    setIsSavingModel(true);
    setLibraryError(null);
    setLibrarySuccess(null);
    try {
      let artifacts: tf.io.ModelArtifacts | null = null;
      await modelRef.current.save(
        tf.io.withSaveHandler(async (savedArtifacts) => {
          artifacts = savedArtifacts;
          return {
            modelArtifactsInfo: {
              dateSaved: new Date(),
              modelTopologyType: 'JSON',
              modelTopologyBytes: JSON.stringify(savedArtifacts.modelTopology ?? {}).length,
              weightDataBytes:
                savedArtifacts.weightData instanceof ArrayBuffer
                  ? savedArtifacts.weightData.byteLength
                  : 0,
            },
          };
        })
      );

      if (!artifacts) {
        throw new Error('Could not serialize model artifacts.');
      }
      const typedArtifacts = artifacts as tf.io.ModelArtifacts;
      const weightBuffer =
        typedArtifacts.weightData instanceof ArrayBuffer
          ? typedArtifacts.weightData
          : Array.isArray(typedArtifacts.weightData)
            ? await new Blob(typedArtifacts.weightData).arrayBuffer()
            : new ArrayBuffer(0);

      const bundle: SavedModelBundle = {
        format: 'neural-studio-model-v1',
        name,
        meta: {
          headers: trainedMeta.headers,
          featureCount: trainedMeta.featureCount,
          loss: trainedMeta.loss,
          optimizer: trainedMeta.optimizer,
          epochsCompleted: trainedMeta.epochsCompleted,
          finalLoss: trainedMeta.finalLoss,
          finalAccuracy: trainedMeta.finalAccuracy,
          normalize: trainedMeta.normalize,
          stats: trainedMeta.stats,
          layers,
          savedAt: new Date().toISOString(),
        },
        modelTopology: typedArtifacts.modelTopology,
        weightSpecs: (typedArtifacts.weightSpecs ?? []) as unknown[],
        weightDataBase64: arrayBufferToBase64(weightBuffer),
      };

      const summary = `${layers.length} layers · loss ${trainedMeta.finalLoss !== null ? trainedMeta.finalLoss.toFixed(4) : '--'}`;
      await saveModelToDrive(driveToken, driveFolderId, bundle, summary);
      setLibrarySuccess(`Model "${name}" saved with weights to Google Drive.`);
      addLog('ok', `Saved model "${name}" (${summary}) to Google Drive Library.`);
      await refreshDriveLibrary();
    } catch (err) {
      if (err instanceof DriveAuthError) handleDriveAuthError();
      else setLibraryError(err instanceof Error ? err.message : 'Failed to save model.');
    } finally {
      setIsSavingModel(false);
    }
  }

  async function handleLoadLibraryItem(item: DriveLibraryItem) {
    if (!driveToken) return;
    setLibraryError(null);
    setLibrarySuccess(null);
    try {
      const content = await loadFileTextFromDrive(driveToken, item.id);
      if (item.kind === 'dataset') {
        handleLoadExternalCsv(content, item.name, undefined, 'Google Drive');
        setLibrarySuccess(`Loaded dataset "${item.name}" into Training Data.`);
      } else {
        const bundle = JSON.parse(content) as SavedModelBundle;
        if (bundle.format !== 'neural-studio-model-v1' || !bundle.modelTopology) {
          throw new Error('Unrecognized model bundle format.');
        }
        const weightBuffer = base64ToArrayBuffer(bundle.weightDataBase64 || '');
        const loaded = await tf.loadLayersModel(
          tf.io.fromMemory({
            modelTopology: bundle.modelTopology as tf.io.ModelArtifacts['modelTopology'],
            weightSpecs: (bundle.weightSpecs ?? []) as tf.io.WeightsManifestEntry[],
            weightData: weightBuffer,
          })
        );
        disposeCurrentModel();
        modelRef.current = loaded;
        setLayers(bundle.meta.layers);
        setLossFn(bundle.meta.loss);
        setOptimizer(bundle.meta.optimizer);
        setNormalize(bundle.meta.normalize);
        setTrainedMeta({
          featureCount: bundle.meta.featureCount,
          headers: bundle.meta.headers,
          loss: bundle.meta.loss,
          optimizer: bundle.meta.optimizer,
          normalize: bundle.meta.normalize,
          stats: bundle.meta.stats,
          epochsCompleted: bundle.meta.epochsCompleted,
          finalLoss: bundle.meta.finalLoss,
          finalAccuracy: bundle.meta.finalAccuracy,
        });
        setStatusLabel('Trained');
        setEpochDisplay(`${bundle.meta.epochsCompleted} / ${bundle.meta.epochsCompleted}`);
        setLossDisplay(
          bundle.meta.finalLoss !== null ? bundle.meta.finalLoss.toFixed(4) : '--'
        );
        setAccDisplay(
          bundle.meta.finalAccuracy !== null ? `${bundle.meta.finalAccuracy.toFixed(1)}%` : '--'
        );
        setPredictionDetail(`Loaded "${item.name}" from Drive. Enter input and click Predict.`);
        setLibrarySuccess(`Loaded model "${item.name}" from Google Drive — ready to predict.`);
        addLog('ok', `Loaded saved model "${item.name}" from Google Drive.`);
      }
    } catch (err) {
      if (err instanceof DriveAuthError) handleDriveAuthError();
      else setLibraryError(err instanceof Error ? err.message : 'Failed to load item from Drive.');
    }
  }

  async function handleDeleteLibraryItem(item: DriveLibraryItem) {
    if (!driveToken) return;
    setLibraryError(null);
    setLibrarySuccess(null);
    try {
      await deleteDriveFile(driveToken, item.id);
      setLibraryItems((prev) => prev.filter((x) => x.id !== item.id));
      setLibrarySuccess(`Deleted "${item.name}" from Google Drive.`);
      addLog('info', `Deleted "${item.name}" from Google Drive Library.`);
    } catch (err) {
      if (err instanceof DriveAuthError) handleDriveAuthError();
      else setLibraryError(err instanceof Error ? err.message : 'Failed to delete item.');
    }
  }

  const predictInputLabel = useMemo(() => {
    const dims = trainedMeta?.featureCount ?? (parsedDataset?.ok ? parsedDataset.featureCount : 1);
    const headers = trainedMeta?.headers ?? (parsedDataset?.ok ? parsedDataset.headers : ['X']);
    if (dims === 1) return `Test input value (${headers[0] || 'X'})`;
    return `Test input values (${headers.slice(0, dims).join(', ')})`;
  }, [trainedMeta, parsedDataset]);

  return (
    <div className="min-h-screen bg-[#0B0E14] text-[#F0F4F8]">
      {/* Clean 3-zone Top Bar Contract */}
      <header className="sticky top-0 z-40 flex h-[58px] items-center justify-between gap-6 border-b border-[#232C3D] bg-[#0B0E14]/92 px-6 backdrop-blur-md">
        <a
          href="#top"
          className="shrink-0 whitespace-nowrap font-display text-base font-bold tracking-tight text-[#F0F4F8]"
        >
          Neural Studio
        </a>
        <nav
          className="hidden items-center gap-7 md:flex"
          aria-label="Studio sections"
        >
          <a
            href="#section-data"
            className="shrink-0 whitespace-nowrap border-b border-transparent py-1 text-[13px] font-medium text-[#9AA7BD] transition-colors hover:border-[#313E56] hover:text-[#F0F4F8]"
          >
            Data
          </a>
          <a
            href="#section-architecture"
            className="shrink-0 whitespace-nowrap border-b border-transparent py-1 text-[13px] font-medium text-[#9AA7BD] transition-colors hover:border-[#313E56] hover:text-[#F0F4F8]"
          >
            Architecture
          </a>
          <a
            href="#section-dashboard"
            className="shrink-0 whitespace-nowrap border-b border-transparent py-1 text-[13px] font-medium text-[#9AA7BD] transition-colors hover:border-[#313E56] hover:text-[#F0F4F8]"
          >
            Dashboard
          </a>
          <a
            href="#section-predict"
            className="shrink-0 whitespace-nowrap border-b border-transparent py-1 text-[13px] font-medium text-[#9AA7BD] transition-colors hover:border-[#313E56] hover:text-[#F0F4F8]"
          >
            Predict
          </a>
          <a
            href="#section-library"
            className="shrink-0 whitespace-nowrap border-b border-transparent py-1 text-[13px] font-medium text-[#9AA7BD] transition-colors hover:border-[#313E56] hover:text-[#F0F4F8]"
          >
            Library
          </a>
        </nav>
        <a
          href="#section-library"
          className="inline-flex min-h-[38px] shrink-0 items-center gap-1.5 whitespace-nowrap rounded-lg border border-[#313E56] bg-[#171E2C] px-3.5 py-2 text-xs font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
        >
          <Cloud className="h-3.5 w-3.5 text-[#3B82F6]" aria-hidden="true" />
          {needsAuth ? 'Connect Drive' : 'My Library'}
        </a>
      </header>

      <main id="top" className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6 sm:pb-14">
        <div className="mb-5 flex flex-col items-start justify-between gap-3 border-b border-[#232C3D] pb-4 md:flex-row md:items-end">
          <div>
            <h1 className="font-display text-[clamp(1.5rem,2.4vw,2rem)] font-bold leading-tight tracking-tight text-[#F0F4F8]">
              No-Code Neural Network Studio
            </h1>
            <p className="mt-1 max-w-[65ch] text-sm text-[#9AA7BD]">
              Train custom neural networks from scratch, pull real datasets from
              the web, and save your own model library in Google Drive.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 whitespace-nowrap text-xs text-[#76849D]">
            <span>TensorFlow.js</span>
            <span aria-hidden="true">·</span>
            <span>Free open datasets</span>
            <span aria-hidden="true">·</span>
            <span>Google Drive library</span>
          </div>
        </div>

        <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-[510px_minmax(0,1fr)]">
          {/* Left Column */}
          <div className="flex min-w-0 flex-col gap-5">
            {/* 1. Training Data + Web Search */}
            <section
              id="section-data"
              className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
              aria-labelledby="heading-data"
            >
              <div className="mb-4 flex items-start justify-between gap-3">
                <div>
                  <h2
                    id="heading-data"
                    className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
                  >
                    1. Training Data
                  </h2>
                  <p className="mt-1 text-[13px] text-[#9AA7BD]">
                    Load a starter dataset, upload CSV, paste rows, or fetch real
                    data online.
                  </p>
                </div>
                <span className="shrink-0 whitespace-nowrap font-mono text-xs text-[#76849D] tabular-nums">
                  {parsedDataset && parsedDataset.ok
                    ? `${parsedDataset.rowCount} rows`
                    : parsedDataset && !parsedDataset.ok
                      ? 'Invalid'
                      : '0 rows'}
                </span>
              </div>

              <label
                htmlFor="sample-preset"
                className="mb-1.5 block text-xs font-medium text-[#9AA7BD]"
              >
                Sample dataset
              </label>
              <div className="mb-3 flex flex-col gap-2 sm:flex-row">
                <select
                  id="sample-preset"
                  value={sampleKey}
                  onChange={(e) => setSampleKey(e.target.value)}
                  className="min-w-0 flex-1 rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 text-[13px] text-[#F0F4F8] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                >
                  <option value="linear">Linear Regression (y = 2x + 1)</option>
                  <option value="binary">Binary Classification (x1, x2 → 0 or 1)</option>
                  <option value="sine">Non-Linear Wave (y = sin x)</option>
                </select>
                <button
                  type="button"
                  disabled={isTraining}
                  onClick={handleLoadSample}
                  className="min-h-[40px] shrink-0 whitespace-nowrap rounded-lg border border-[#313E56] bg-[#171E2C] px-4 py-2 text-[13px] font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                >
                  Load Sample Data
                </button>
              </div>

              <label
                htmlFor="csv-input"
                className="mb-1.5 block text-xs font-medium text-[#9AA7BD]"
              >
                CSV training data (X..., Y)
              </label>
              <textarea
                id="csv-input"
                spellCheck={false}
                disabled={isTraining}
                value={csvText}
                onChange={(e) => setCsvText(e.target.value)}
                placeholder={'x,y\n1,3\n2,5\n3,7\n4,9'}
                className="min-h-[104px] w-full resize-y rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2.5 font-mono text-[13px] leading-relaxed text-[#F0F4F8] placeholder-[#76849D] tabular-nums focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6] disabled:opacity-50"
              />

              <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-xs text-[#9AA7BD] tabular-nums">
                  {parsedDataset && parsedDataset.ok
                    ? `${parsedDataset.rowCount} rows · ${parsedDataset.featureCount} feature${parsedDataset.featureCount === 1 ? '' : 's'} · target ${parsedDataset.headers[parsedDataset.headers.length - 1]}`
                    : parsedDataset && !parsedDataset.ok
                      ? 'Check CSV formatting'
                      : 'No data loaded yet'}
                </span>
                <div className="flex items-center gap-1">
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".csv,text/csv,text/plain"
                    className="sr-only"
                    tabIndex={-1}
                    aria-hidden="true"
                    onChange={handleUploadCsvFile}
                  />
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={() => fileInputRef.current?.click()}
                    className="inline-flex min-h-[36px] items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#9AA7BD] transition-colors hover:bg-[#171E2C] hover:text-[#F0F4F8] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-[#3B82F6]"
                  >
                    <Upload className="h-3.5 w-3.5" aria-hidden="true" />
                    Upload CSV
                  </button>
                  <button
                    type="button"
                    disabled={isTraining}
                    onClick={() => {
                      disposeCurrentModel();
                      setPredictionHistory([]);
                      setCsvText('');
                      resetDashboard();
                      addLog('info', 'Cleared training data.');
                    }}
                    className="min-h-[36px] rounded-lg px-2.5 py-1.5 text-xs font-semibold text-[#9AA7BD] transition-colors hover:bg-[#171E2C] hover:text-[#F0F4F8] disabled:opacity-45 focus-visible:outline-2 focus-visible:outline-[#3B82F6]"
                  >
                    Clear
                  </button>
                </div>
              </div>

              {dataError && (
                <div
                  role="alert"
                  className="mt-3 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-[13px] text-[#FECACA]"
                >
                  <span className="font-mono text-xs font-semibold">Invalid data: </span>
                  {dataError}
                </div>
              )}

              {parsedDataset && parsedDataset.ok && (
                <div className="mt-3.5 overflow-x-auto border-t border-[#232C3D] pt-3">
                  <table className="w-full border-collapse font-mono text-xs tabular-nums" aria-label="Parsed CSV data preview">
                    <thead>
                      <tr className="border-b border-[#232C3D] text-[11px] font-medium text-[#76849D]">
                        <th className="py-1.5 pr-2 text-left">#</th>
                        {parsedDataset.headers.map((h) => (
                          <th key={h} className="whitespace-nowrap px-2 py-1.5 text-right">
                            {h}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {parsedDataset.xs.slice(0, 5).map((row, idx) => (
                        <tr key={idx} className="border-b border-[#232C3D] last:border-b-0">
                          <td className="py-1.5 pr-2 text-left text-[#76849D]">{idx + 1}</td>
                          {row.map((val, c) => (
                            <td key={c} className="whitespace-nowrap px-2 py-1.5 text-right text-[#F0F4F8]">
                              {Number.isInteger(val) ? val : val.toFixed(3)}
                            </td>
                          ))}
                          <td className="whitespace-nowrap px-2 py-1.5 text-right font-medium text-[#93C5FD]">
                            {Number.isInteger(parsedDataset.ys[idx])
                              ? parsedDataset.ys[idx]
                              : parsedDataset.ys[idx].toFixed(3)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Live Online Dataset Search & Public CSV Fetcher */}
              <WebDataSearchPanel onLoadCsv={handleLoadExternalCsv} />
            </section>

            {/* 2. Model Architecture */}
            <section
              id="section-architecture"
              className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
              aria-labelledby="heading-architecture"
            >
              <div className="mb-3.5 flex items-start justify-between gap-3">
                <div>
                  <h2
                    id="heading-architecture"
                    className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
                  >
                    2. Model Architecture
                  </h2>
                  <p className="mt-1 text-[13px] text-[#9AA7BD]">
                    Stack Dense layers from input to output and adjust units or
                    activations.
                  </p>
                </div>
                <span className="shrink-0 whitespace-nowrap font-mono text-xs text-[#76849D] tabular-nums">
                  {paramSummary.total.toLocaleString()} params
                </span>
              </div>

              <div
                className="mb-3 flex items-center gap-1.5 overflow-x-auto rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2.5"
                aria-label="Visual neural network layer flow"
              >
                <div className="flex min-w-[66px] flex-1 flex-col items-center rounded-md border border-[#94A3B8]/40 bg-[#171E2C] px-2 py-1.5 text-center">
                  <span className="whitespace-nowrap text-[11px] font-semibold text-[#F0F4F8]">
                    Input
                  </span>
                  <span className="whitespace-nowrap font-mono text-[11px] text-[#76849D] tabular-nums">
                    {featureCount} feat{featureCount === 1 ? '' : 's'}
                  </span>
                </div>
                {layers.map((layer, idx) => {
                  const isOut = idx === layers.length - 1;
                  return (
                    <div key={idx} className="flex min-w-0 flex-1 items-center gap-1.5">
                      <span className="shrink-0 text-xs text-[#76849D]" aria-hidden="true">
                        →
                      </span>
                      <div
                        className={`flex min-w-[68px] flex-1 flex-col items-center rounded-md border px-2 py-1.5 text-center ${
                          isOut
                            ? 'border-[#3B82F6]/65 bg-[#3B82F6]/10'
                            : 'border-[#313E56] bg-[#171E2C]'
                        }`}
                      >
                        <span className="whitespace-nowrap text-[11px] font-semibold text-[#F0F4F8]">
                          {isOut ? 'Output' : `Dense ${idx + 1}`}
                        </span>
                        <span className="whitespace-nowrap font-mono text-[11px] text-[#76849D] tabular-nums">
                          {layer.units} · {layer.activation}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="border-t border-[#232C3D]">
                {layers.length === 0 ? (
                  <p className="py-5 text-center text-[13px] text-[#76849D]">
                    No layers in stack. Click + Add Layer to build your network.
                  </p>
                ) : (
                  layers.map((layer, idx) => {
                    const isOut = idx === layers.length - 1;
                    return (
                      <div
                        key={idx}
                        className="grid grid-cols-2 items-end gap-2 border-b border-[#232C3D] py-2.5 sm:grid-cols-[48px_minmax(70px,1fr)_68px_minmax(88px,1fr)_auto]"
                      >
                        <div className="col-span-2 flex items-center justify-between sm:col-span-1 sm:min-h-[36px] sm:flex-col sm:items-start sm:justify-center">
                          <span className="text-xs font-semibold text-[#F0F4F8]">
                            {isOut ? 'Output' : `L${idx + 1}`}
                          </span>
                          <span className="font-mono text-[11px] text-[#76849D] tabular-nums">
                            {paramSummary.counts[idx]}p
                          </span>
                        </div>
                        <div>
                          <label htmlFor={`lt-${idx}`} className="mb-1 block text-[11px] text-[#76849D]">
                            Type
                          </label>
                          <select
                            id={`lt-${idx}`}
                            value={layer.type}
                            onChange={() => undefined}
                            aria-label={`Layer ${idx + 1} type`}
                            className="min-h-[36px] w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-2 py-1.5 text-xs text-[#F0F4F8]"
                          >
                            <option value="Dense">Dense</option>
                          </select>
                        </div>
                        <div>
                          <label htmlFor={`lu-${idx}`} className="mb-1 block text-[11px] text-[#76849D]">
                            Units
                          </label>
                          <input
                            id={`lu-${idx}`}
                            type="number"
                            min={1}
                            max={512}
                            step={1}
                            value={layer.units}
                            aria-label={`Layer ${idx + 1} units`}
                            onChange={(e) => {
                              const v = parseInt(e.target.value, 10);
                              if (!Number.isInteger(v) || v < 1 || v > 512) {
                                setArchError(`Layer ${idx + 1} units must be 1–512.`);
                                return;
                              }
                              setArchError(null);
                              setLayers((prev) =>
                                prev.map((l, i) => (i === idx ? { ...l, units: v } : l))
                              );
                            }}
                            className="min-h-[36px] w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-2 py-1.5 font-mono text-xs text-[#F0F4F8] tabular-nums"
                          />
                        </div>
                        <div>
                          <label htmlFor={`la-${idx}`} className="mb-1 block text-[11px] text-[#76849D]">
                            Activation
                          </label>
                          <select
                            id={`la-${idx}`}
                            value={layer.activation}
                            aria-label={`Layer ${idx + 1} activation`}
                            onChange={(e) => {
                              const val = e.target.value as ActivationFn;
                              setLayers((prev) =>
                                prev.map((l, i) => (i === idx ? { ...l, activation: val } : l))
                              );
                            }}
                            className="min-h-[36px] w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-2 py-1.5 text-xs text-[#F0F4F8]"
                          >
                            {VALID_ACTIVATIONS.map((act) => (
                              <option key={act} value={act}>
                                {act}
                              </option>
                            ))}
                          </select>
                        </div>
                        <div className="col-span-2 flex items-center justify-end gap-0.5 sm:col-span-1 sm:min-h-[36px]">
                          <button
                            type="button"
                            disabled={idx === 0}
                            aria-label={`Move layer ${idx + 1} up`}
                            onClick={() =>
                              setLayers((prev) => {
                                const copy = [...prev];
                                [copy[idx - 1], copy[idx]] = [copy[idx], copy[idx - 1]];
                                return copy;
                              })
                            }
                            className="inline-flex h-8 w-7 items-center justify-center rounded-md text-xs text-[#9AA7BD] hover:bg-[#1D2638] hover:text-[#F0F4F8] disabled:opacity-35"
                          >
                            ↑
                          </button>
                          <button
                            type="button"
                            disabled={idx === layers.length - 1}
                            aria-label={`Move layer ${idx + 1} down`}
                            onClick={() =>
                              setLayers((prev) => {
                                const copy = [...prev];
                                [copy[idx + 1], copy[idx]] = [copy[idx], copy[idx + 1]];
                                return copy;
                              })
                            }
                            className="inline-flex h-8 w-7 items-center justify-center rounded-md text-xs text-[#9AA7BD] hover:bg-[#1D2638] hover:text-[#F0F4F8] disabled:opacity-35"
                          >
                            ↓
                          </button>
                          <button
                            type="button"
                            aria-label={`Remove layer ${idx + 1}`}
                            onClick={() =>
                              setLayers((prev) => prev.filter((_, i) => i !== idx))
                            }
                            className="inline-flex h-8 w-7 items-center justify-center rounded-md text-sm text-[#9AA7BD] hover:bg-[#EF4444]/15 hover:text-[#FCA5A5]"
                          >
                            ×
                          </button>
                        </div>
                      </div>
                    );
                  })
                )}
              </div>

              {showAddLayer && (
                <div className="mt-3 rounded-lg border border-[#313E56] bg-[#0E131C] p-3.5">
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                    <div>
                      <label htmlFor="new-lt" className="mb-1 block text-xs text-[#9AA7BD]">
                        Layer type
                      </label>
                      <select
                        id="new-lt"
                        value="Dense"
                        onChange={() => undefined}
                        className="w-full rounded-lg border border-[#232C3D] bg-[#111620] px-2.5 py-2 text-xs text-[#F0F4F8]"
                      >
                        <option value="Dense">Dense</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="new-lu" className="mb-1 block text-xs text-[#9AA7BD]">
                        Units
                      </label>
                      <input
                        id="new-lu"
                        type="number"
                        min={1}
                        max={512}
                        step={1}
                        value={newLayerUnits}
                        onChange={(e) => setNewLayerUnits(e.target.value)}
                        className="w-full rounded-lg border border-[#232C3D] bg-[#111620] px-2.5 py-2 font-mono text-xs text-[#F0F4F8]"
                      />
                    </div>
                    <div>
                      <label htmlFor="new-la" className="mb-1 block text-xs text-[#9AA7BD]">
                        Activation
                      </label>
                      <select
                        id="new-la"
                        value={newLayerActivation}
                        onChange={(e) => setNewLayerActivation(e.target.value as ActivationFn)}
                        className="w-full rounded-lg border border-[#232C3D] bg-[#111620] px-2.5 py-2 text-xs text-[#F0F4F8]"
                      >
                        {VALID_ACTIVATIONS.map((act) => (
                          <option key={act} value={act}>
                            {act}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="mt-3 flex justify-end gap-2">
                    <button
                      type="button"
                      onClick={() => setShowAddLayer(false)}
                      className="min-h-[34px] rounded-lg px-3 py-1.5 text-xs font-semibold text-[#9AA7BD] hover:bg-[#171E2C] hover:text-[#F0F4F8]"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={handleAddLayerConfirm}
                      className="min-h-[34px] rounded-lg bg-[#3B82F6] px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-[#2563EB]"
                    >
                      Insert Layer
                    </button>
                  </div>
                </div>
              )}

              <div className="mt-3.5 flex items-center justify-between gap-3">
                <button
                  type="button"
                  disabled={isTraining}
                  onClick={() => setShowAddLayer(true)}
                  className="inline-flex min-h-[38px] items-center gap-1.5 rounded-lg border border-[#313E56] bg-[#171E2C] px-3.5 py-2 text-xs font-semibold text-[#F0F4F8] hover:bg-[#1D2638] disabled:opacity-45"
                >
                  <Plus className="h-3.5 w-3.5" aria-hidden="true" />
                  Add Layer
                </button>
                <span className="font-mono text-xs text-[#76849D] tabular-nums">
                  {layers.length} layer{layers.length === 1 ? '' : 's'}
                </span>
              </div>

              {archWarning && (
                <div className="mt-3 flex items-center justify-between gap-3 rounded-lg border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-3 py-2 text-xs text-[#FDE68A]">
                  <span>
                    <strong className="font-mono">Tip:</strong> {archWarning}
                  </span>
                  <button
                    type="button"
                    onClick={handleFixOutputLayer}
                    className="shrink-0 whitespace-nowrap rounded-md border border-[#F59E0B]/40 bg-[#171E2C] px-2.5 py-1 font-semibold text-[#F0F4F8] hover:bg-[#1D2638]"
                  >
                    Fix Output
                  </button>
                </div>
              )}

              {archError && (
                <div
                  role="alert"
                  className="mt-3 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
                >
                  <strong className="font-mono">Error:</strong> {archError}
                </div>
              )}
            </section>

            {/* 3. Training Controls */}
            <section
              id="section-train"
              className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
              aria-labelledby="heading-train"
            >
              <h2
                id="heading-train"
                className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
              >
                3. Training Controls
              </h2>
              <p className="mt-1 mb-4 text-[13px] text-[#9AA7BD]">
                Configure optimizer settings and launch browser training from
                scratch.
              </p>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label htmlFor="input-lr" className="mb-1.5 block text-xs font-medium text-[#9AA7BD]">
                    Learning rate
                  </label>
                  <input
                    id="input-lr"
                    type="number"
                    min={0.0001}
                    max={1}
                    step="any"
                    value={learningRate}
                    onChange={(e) => setLearningRate(e.target.value)}
                    className="w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 font-mono text-[13px] text-[#F0F4F8] tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="input-epochs" className="mb-1.5 block text-xs font-medium text-[#9AA7BD]">
                    Epochs
                  </label>
                  <input
                    id="input-epochs"
                    type="number"
                    min={1}
                    max={2000}
                    step={1}
                    value={epochs}
                    onChange={(e) => setEpochs(e.target.value)}
                    className="w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 font-mono text-[13px] text-[#F0F4F8] tabular-nums"
                  />
                </div>
                <div>
                  <label htmlFor="select-opt" className="mb-1.5 block text-xs font-medium text-[#9AA7BD]">
                    Optimizer
                  </label>
                  <select
                    id="select-opt"
                    value={optimizer}
                    onChange={(e) => setOptimizer(e.target.value as OptimizerKey)}
                    className="w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 text-[13px] text-[#F0F4F8]"
                  >
                    <option value="adam">Adam</option>
                    <option value="sgd">SGD</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="select-loss" className="mb-1.5 block text-xs font-medium text-[#9AA7BD]">
                    Loss function
                  </label>
                  <select
                    id="select-loss"
                    value={lossFn}
                    onChange={(e) => setLossFn(e.target.value as LossKey)}
                    className="w-full rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 text-[13px] text-[#F0F4F8]"
                  >
                    <option value="meanSquaredError">meanSquaredError</option>
                    <option value="binaryCrossentropy">binaryCrossentropy</option>
                  </select>
                </div>
              </div>

              <label className="mt-3.5 flex cursor-pointer items-center gap-2 text-[13px] text-[#9AA7BD] select-none">
                <input
                  type="checkbox"
                  checked={normalize}
                  onChange={(e) => setNormalize(e.target.checked)}
                  className="h-4 w-4 accent-[#3B82F6]"
                />
                <span>Normalize input features for faster, stable convergence</span>
              </label>

              {trainError && (
                <div
                  role="alert"
                  className="mt-3 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-[13px] text-[#FECACA]"
                >
                  <strong className="font-mono text-xs">Cannot train:</strong> {trainError}
                </div>
              )}

              <div className="mt-4 flex gap-2.5">
                <button
                  type="button"
                  disabled={isTraining}
                  onClick={() => void handleTrainModel()}
                  className="min-h-[44px] flex-1 rounded-lg bg-[#3B82F6] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#2563EB] disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#3B82F6]"
                >
                  {isTraining ? 'Training...' : 'Train Model'}
                </button>
                <button
                  type="button"
                  disabled={!isTraining}
                  onClick={() => {
                    stopFlagRef.current = true;
                    setProgressStatus('Stopping...');
                  }}
                  className="min-h-[44px] rounded-lg border border-[#232C3D] px-4 py-2.5 text-sm font-semibold text-[#9AA7BD] transition-colors hover:border-[#EF4444]/45 hover:bg-[#EF4444]/10 hover:text-[#FCA5A5] disabled:opacity-40"
                >
                  Stop
                </button>
              </div>

              <div className="mt-3.5">
                <div className="mb-1.5 flex items-center justify-between font-mono text-xs text-[#9AA7BD] tabular-nums">
                  <span>{progressStatus}</span>
                  <span>{progressPct}%</span>
                </div>
                <div
                  role="progressbar"
                  aria-label="Training progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progressPct}
                  className="h-2 w-full overflow-hidden rounded-full border border-[#232C3D] bg-[#0E131C]"
                >
                  <div
                    className={`h-full transition-all duration-150 ${
                      statusLabel === 'Trained' ? 'bg-[#10B981]' : 'bg-[#3B82F6]'
                    }`}
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>
            </section>
          </div>

          {/* Right Column */}
          <div className="flex min-w-0 flex-col gap-5">
            {/* 4. Live Training Dashboard */}
            <section
              id="section-dashboard"
              className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
              aria-labelledby="heading-dashboard"
            >
              <div className="mb-4 flex items-start justify-between gap-3">
                <div>
                  <h2
                    id="heading-dashboard"
                    className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
                  >
                    4. Live Training Dashboard
                  </h2>
                  <p className="mt-1 text-[13px] text-[#9AA7BD]">
                    Real-time epoch metrics, model fit visualization, and training
                    log.
                  </p>
                </div>
                <span className="shrink-0 whitespace-nowrap font-mono text-xs text-[#76849D]">
                  {isBinaryLoss ? 'Binary CE' : 'MSE'}
                </span>
              </div>

              <div className="mb-4 grid grid-cols-2 border-y border-[#232C3D] sm:grid-cols-4">
                <div className="py-3 pr-3">
                  <div className="text-xs text-[#76849D]">Status</div>
                  <div
                    className={`mt-1 font-mono text-xl font-semibold tabular-nums ${
                      statusLabel === 'Trained'
                        ? 'text-[#10B981]'
                        : statusLabel === 'Training'
                          ? 'text-[#93C5FD]'
                          : statusLabel === 'Error'
                            ? 'text-[#FCA5A5]'
                            : 'text-[#F0F4F8]'
                    }`}
                  >
                    {statusLabel}
                  </div>
                </div>
                <div className="border-l border-[#232C3D] py-3 pl-4 pr-3">
                  <div className="text-xs text-[#76849D]">Epoch</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#F0F4F8] tabular-nums">
                    {epochDisplay}
                  </div>
                </div>
                <div className="border-t border-[#232C3D] py-3 pr-3 sm:border-l sm:border-t-0 sm:pl-4">
                  <div className="text-xs text-[#76849D]">Current loss</div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#F0F4F8] tabular-nums">
                    {lossDisplay}
                  </div>
                </div>
                <div className="border-l border-t border-[#232C3D] py-3 pl-4 sm:border-t-0">
                  <div className="text-xs text-[#76849D]">
                    {isBinaryLoss ? 'Accuracy' : 'RMSE'}
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold text-[#F0F4F8] tabular-nums">
                    {accDisplay}
                  </div>
                </div>
              </div>

              <div className="mb-4 grid grid-cols-1 gap-5 lg:grid-cols-[1.35fr_1fr]">
                <div className="min-w-0">
                  <div className="mb-2 flex items-baseline justify-between gap-2">
                    <span className="text-[13px] font-semibold text-[#F0F4F8]">
                      Loss &amp; Accuracy per Epoch
                    </span>
                    <span className="whitespace-nowrap font-mono text-[11px] text-[#76849D]">
                      {chartMetricsNote}
                    </span>
                  </div>
                  <div className="relative h-[250px] w-full rounded-lg border border-[#232C3D] bg-[#0E131C] p-2.5">
                    <canvas ref={metricsCanvasRef} data-testid="metrics-chart" aria-label="Training loss and accuracy line chart" />
                    {!hasMetricsCurve && (
                      <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-5 text-center text-[13px] text-[#76849D]">
                        Train a model to plot live loss and accuracy curves across
                        epochs.
                      </div>
                    )}
                  </div>
                </div>

                <div className="min-w-0">
                  <div className="mb-2 flex items-baseline justify-between gap-2">
                    <span className="text-[13px] font-semibold text-[#F0F4F8]">
                      Data &amp; Model Fit
                    </span>
                    <span className="whitespace-nowrap font-mono text-[11px] text-[#76849D]">
                      {parsedDataset && parsedDataset.ok
                        ? parsedDataset.featureCount === 1
                          ? trainedMeta && trainedMeta.featureCount === 1
                            ? 'Data vs Fit'
                            : `${parsedDataset.rowCount} points`
                          : parsedDataset.featureCount === 2
                            ? '2D feature map'
                            : `${parsedDataset.featureCount} features`
                        : 'Preview'}
                    </span>
                  </div>
                  <div className="relative h-[250px] w-full rounded-lg border border-[#232C3D] bg-[#0E131C] p-2.5">
                    <canvas ref={fitCanvasRef} data-testid="fit-chart" aria-label="Training data and model prediction chart" />
                    {(!parsedDataset || !parsedDataset.ok || parsedDataset.featureCount > 2) && (
                      <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-5 text-center text-[13px] text-[#76849D]">
                        {parsedDataset && parsedDataset.ok && parsedDataset.featureCount > 2
                          ? `${parsedDataset.featureCount}-feature dataset loaded. Evaluate using Loss chart & Predict panel.`
                          : 'Load sample data, pull a free online dataset, or paste CSV rows to preview points.'}
                      </div>
                    )}
                  </div>
                </div>
              </div>

              <div className="border-t border-[#232C3D] pt-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-[13px] font-semibold text-[#F0F4F8]">
                    Training Log Console
                  </span>
                  <button
                    type="button"
                    onClick={() => setLogs([])}
                    className="rounded-lg px-2.5 py-1 text-xs font-semibold text-[#9AA7BD] hover:bg-[#171E2C] hover:text-[#F0F4F8]"
                  >
                    Clear Log
                  </button>
                </div>
                <div
                  ref={logBoxRef}
                  role="log"
                  aria-live="polite"
                  aria-label="Training log console"
                  className="h-[168px] overflow-y-auto rounded-lg border border-[#232C3D] bg-[#0E131C] px-3.5 py-2.5 font-mono text-xs leading-relaxed tabular-nums"
                >
                  {logs.map((entry) => (
                    <div key={entry.id} className="flex gap-2.5 py-0.5">
                      <span className="shrink-0 text-[#76849D]">{entry.time}</span>
                      <span className={`min-w-[46px] shrink-0 font-semibold ${LOG_COLORS[entry.kind]}`}>
                        {LOG_LABELS[entry.kind]}
                      </span>
                      <span className="break-words text-[#F0F4F8]">{entry.message}</span>
                    </div>
                  ))}
                </div>
              </div>
            </section>

            {/* 5. Inference & Model Export */}
            <section
              id="section-predict"
              className="rounded-xl border border-[#232C3D] bg-[#111620] p-5"
              aria-labelledby="heading-predict"
            >
              <h2
                id="heading-predict"
                className="font-display text-base font-semibold tracking-tight text-[#F0F4F8]"
              >
                5. Inference &amp; Local Export
              </h2>
              <p className="mt-1 mb-4 text-[13px] text-[#9AA7BD]">
                Test predictions on unseen inputs and export your trained model.
              </p>

              <div className="grid grid-cols-1 gap-6 md:grid-cols-[1.2fr_0.8fr]">
                <div>
                  <label
                    htmlFor="predict-input"
                    className="mb-1.5 block text-xs font-medium text-[#9AA7BD]"
                  >
                    {predictInputLabel}
                  </label>
                  <div className="flex flex-col gap-2 sm:flex-row">
                    <input
                      id="predict-input"
                      type="text"
                      value={testInput}
                      onChange={(e) => setTestInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && trainedMeta) {
                          e.preventDefault();
                          handlePredict();
                        }
                      }}
                      placeholder="Train or load a model, then enter e.g. 20"
                      className="min-w-0 flex-1 rounded-lg border border-[#232C3D] bg-[#0E131C] px-3 py-2 font-mono text-[13px] text-[#F0F4F8] placeholder-[#76849D] tabular-nums"
                    />
                    <button
                      type="button"
                      disabled={!trainedMeta}
                      onClick={handlePredict}
                      className="min-h-[40px] shrink-0 rounded-lg bg-[#3B82F6] px-4 py-2 text-[13px] font-semibold text-white transition-colors hover:bg-[#2563EB] disabled:opacity-45"
                    >
                      Predict
                    </button>
                  </div>

                  {predictError && (
                    <div
                      role="alert"
                      className="mt-3 rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
                    >
                      <strong className="font-mono">Invalid input:</strong> {predictError}
                    </div>
                  )}

                  <div className="mt-3.5 rounded-lg border border-[#232C3D] bg-[#0E131C] px-4 py-3.5">
                    <div className="text-xs text-[#76849D]">Model output</div>
                    <div className="mt-1 font-mono text-2xl font-semibold text-[#F0F4F8] tabular-nums">
                      {predictionOutput}
                    </div>
                    <div className="mt-1 font-mono text-xs text-[#9AA7BD] tabular-nums">
                      {predictionDetail}
                    </div>
                    {predictionProb !== null && (
                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#171E2C]">
                        <div
                          className="h-full bg-[#10B981] transition-all"
                          style={{ width: `${(predictionProb * 100).toFixed(1)}%` }}
                        />
                      </div>
                    )}
                  </div>

                  {predictionHistory.length > 0 && (
                    <ul
                      className="mt-3 divide-y divide-[#232C3D] border-t border-[#232C3D] font-mono text-xs tabular-nums"
                      aria-label="Recent predictions"
                    >
                      {predictionHistory.map((item, idx) => (
                        <li key={idx} className="flex items-center justify-between py-2">
                          <span className="text-[#9AA7BD]">x = {item.input}</span>
                          <span className="font-semibold text-[#F0F4F8]">→ {item.output}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>

                <div className="flex flex-col gap-3 border-t border-[#232C3D] pt-5 md:border-l md:border-t-0 md:pl-6 md:pt-0">
                  <h3 className="font-display text-sm font-semibold text-[#F0F4F8]">
                    Download Model Files
                  </h3>
                  <p className="text-[13px] text-[#9AA7BD]">
                    Export topology JSON and binary weights directly to disk, or
                    save inside your Google Drive Library below.
                  </p>
                  <button
                    type="button"
                    disabled={!trainedMeta}
                    onClick={() => void handleDownloadLocalModel()}
                    className="inline-flex min-h-[42px] items-center justify-center gap-2 rounded-lg border border-[#313E56] bg-[#171E2C] px-4 py-2 text-[13px] font-semibold text-[#F0F4F8] transition-colors hover:bg-[#1D2638] disabled:opacity-45"
                  >
                    <Download className="h-4 w-4" aria-hidden="true" />
                    Download Model
                  </button>
                  <span className="font-mono text-xs text-[#76849D]">
                    Target: downloads://my-custom-ai-model
                  </span>
                  {exportStatus && (
                    <div
                      role="status"
                      className="rounded-lg border border-[#10B981]/40 bg-[#10B981]/10 px-3 py-2 text-xs text-[#A7F3D0]"
                    >
                      <strong className="font-mono">Exported:</strong> {exportStatus}
                    </div>
                  )}
                  {exportError && (
                    <div
                      role="alert"
                      className="rounded-lg border border-[#EF4444]/40 bg-[#EF4444]/10 px-3 py-2 text-xs text-[#FECACA]"
                    >
                      <strong className="font-mono">Export error:</strong> {exportError}
                    </div>
                  )}
                </div>
              </div>
            </section>

            {/* 6. Google Drive Cloud Library */}
            <CloudLibraryPanel
              isCheckingAuth={isCheckingAuth}
              needsAuth={needsAuth}
              user={driveUser}
              quota={driveQuota}
              items={libraryItems}
              isLoadingLibrary={isLoadingLibrary}
              isSavingDataset={isSavingDataset}
              isSavingModel={isSavingModel}
              isSigningIn={isSigningIn}
              authNotice={authNotice}
              libraryError={libraryError}
              librarySuccess={librarySuccess}
              hasValidDataset={Boolean(parsedDataset && parsedDataset.ok)}
              hasTrainedModel={Boolean(trainedMeta)}
              onSignIn={() => void handleGoogleSignIn()}
              onSignOut={() => void handleSignOut()}
              onRefresh={() => void refreshDriveLibrary()}
              onSaveDataset={(name) => void handleSaveDatasetToDrive(name)}
              onSaveModel={(name) => void handleSaveModelToDrive(name)}
              onLoadItem={(item) => void handleLoadLibraryItem(item)}
              onDeleteItem={handleDeleteLibraryItem}
            />
          </div>
        </div>
      </main>

      <footer className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 border-t border-[#232C3D] px-6 py-5 text-xs text-[#76849D]">
        <span>No-Code Neural Network Studio</span>
        <span>TensorFlow.js · Chart.js · Live Web Data · Google Drive Library</span>
      </footer>
    </div>
  );
}
