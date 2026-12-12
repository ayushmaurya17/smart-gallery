import { registerPlugin, Capacitor, type PluginListenerHandle } from '@capacitor/core';

export interface SmartVisionLabel {
  text: string;
  confidence: number;
  index: number;
}

export interface ClipCategoryScore {
  category: string;
  score: number;
}

export interface SmartVisionResult {
  labels: SmartVisionLabel[];
  extractedText: string;
  width: number;
  height: number;
  isScreenshot?: boolean;
  clipCategory?: string;
  clipConfidence?: number;
  clipScores?: ClipCategoryScore[];
  embedding?: number[];
}

export interface VlmModelStatus {
  ready: boolean;
  loaded?: boolean;
  path: string;
  sizeBytes: number;
}

export interface VlmClassificationResult {
  category: string;
  subject: string;
  confidence: number;
  rawResponse?: string;
}

export interface VlmDownloadProgress {
  percent: number;
  downloadedBytes: number;
  totalBytes: number;
}

interface SmartVisionPlugin {
  analyzeImage(options: { dataUrl?: string; uri?: string }): Promise<SmartVisionResult>;
  getVlmModelStatus(): Promise<VlmModelStatus>;
  downloadVlmModel(options: { url: string }): Promise<VlmModelStatus>;
  classifyWithVlm(options: { dataUrl?: string; uri?: string }): Promise<VlmClassificationResult>;
  unloadVlm(): Promise<{ unloaded: boolean }>;
  addListener(
    eventName: 'vlmDownloadProgress',
    listenerFunc: (progress: VlmDownloadProgress) => void
  ): Promise<PluginListenerHandle>;
}

const SmartVision = registerPlugin<SmartVisionPlugin>('SmartVision');

export type SortCategory =
  | 'Health'
  | 'Vehicles'
  | 'Fashion'
  | 'Products'
  | 'Glasses'
  | 'Shoes'
  | 'Gadgets'
  | 'AI'
  | 'Books'
  | 'Travel'
  | 'Food'
  | 'People'
  | 'Info'
  | 'Uncategorized';

export interface ClassificationResult {
  category: SortCategory;
  confidence: number;
  needsReview: boolean;
  topCandidates: { category: SortCategory; score: number }[];
  extractedText: string;
  subject?: string;
  embedding?: number[];
}

type ActiveCategory = Exclude<SortCategory, 'Uncategorized'>;

const ALL_ACTIVE_CATEGORIES: ActiveCategory[] = [
  'Health',
  'Vehicles',
  'Fashion',
  'Products',
  'Glasses',
  'Shoes',
  'Gadgets',
  'AI',
  'Books',
  'Travel',
  'Food',
  'People',
  'Info',
];

// Default Hugging Face direct download URL for Gemma-3n E2B multimodal MediaPipe .task bundle
export const DEFAULT_VLM_MODEL_URL =
  'https://huggingface.co/google/gemma-3n-E2B-it-litert-preview/resolve/main/gemma-3n-E2B-it-int4.task';

export async function checkVlmReady(): Promise<VlmModelStatus> {
  if (!Capacitor.isNativePlatform()) {
    return { ready: false, loaded: false, path: '', sizeBytes: 0 };
  }
  return SmartVision.getVlmModelStatus();
}

export async function downloadLocalVlm(
  url: string = DEFAULT_VLM_MODEL_URL,
  onProgress?: (progress: VlmDownloadProgress) => void
): Promise<VlmModelStatus> {
  if (!Capacitor.isNativePlatform()) {
    throw new Error('Local VLM download is only supported on Android');
  }

  let handle: PluginListenerHandle | null = null;
  if (onProgress) {
    handle = await SmartVision.addListener('vlmDownloadProgress', onProgress);
  }

  try {
    return await SmartVision.downloadVlmModel({ url });
  } finally {
    if (handle) {
      await handle.remove();
    }
  }
}

export async function unloadLocalVlm(): Promise<void> {
  if (Capacitor.isNativePlatform()) {
    await SmartVision.unloadVlm();
  }
}

function mapVlmCategoryToSortCategory(rawCategory: string): SortCategory {
  const c = (rawCategory || '').trim().toLowerCase();
  if (c.includes('health') || c.includes('med')) return 'Health';
  if (c.includes('vehicle') || c.includes('car') || c.includes('bike')) return 'Vehicles';
  if (c.includes('fashion') || c.includes('cloth')) return 'Fashion';
  if (c.includes('glass') || c.includes('eyewear')) return 'Glasses';
  if (c.includes('shoe') || c.includes('footwear')) return 'Shoes';
  if (c.includes('gadget') || c.includes('tech') || c.includes('electronic')) return 'Gadgets';
  if (c === 'ai' || c.includes('ai & code') || c.includes('code')) return 'AI';
  if (c.includes('book')) return 'Books';
  if (c.includes('travel') || c.includes('place')) return 'Travel';
  if (c.includes('food') || c.includes('drink')) return 'Food';
  if (c.includes('people') || c.includes('person') || c.includes('portrait')) return 'People';
  if (c.includes('info') || c.includes('receipt') || c.includes('document')) return 'Info';
  if (c.includes('home') || c.includes('decor') || c.includes('product')) return 'Products';
  return 'Uncategorized';
}

async function toCompactDataUrl(imageUrl: string, maxDimension = 640): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const origW = img.naturalWidth || img.width;
      const origH = img.naturalHeight || img.height;
      const scale = Math.min(1, maxDimension / Math.max(origW, origH));
      const targetW = Math.max(1, Math.round(origW * scale));
      const targetH = Math.max(1, Math.round(origH * scale));

      const canvas = document.createElement('canvas');
      canvas.width = targetW;
      canvas.height = targetH;

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Canvas context unavailable'));
        return;
      }

      ctx.drawImage(img, 0, 0, targetW, targetH);
      resolve(canvas.toDataURL('image/jpeg', 0.88));
    };
    img.onerror = () => reject(new Error('Failed to decode image'));
    img.src = imageUrl;
  });
}

export async function initAIEngines(onStatus?: (msg: string) => void) {
  if (Capacitor.isNativePlatform()) {
    const status = await checkVlmReady();
    if (status.ready) {
      onStatus?.('On-Device VLM + MobileCLIP2-S0 ready...');
    } else {
      onStatus?.('Local VLM model not downloaded yet (using MobileCLIP2-S0 fallback)...');
    }
  } else {
    onStatus?.('Running in Web preview mode (build Android APK for Local VLM)...');
  }
}

// Fallback MobileCLIP normalization when the local VLM .task file is not downloaded yet
function normalizeClipScores(clipScores: ClipCategoryScore[]): Map<ActiveCategory, number> {
  const result = new Map<ActiveCategory, number>();
  for (const cat of ALL_ACTIVE_CATEGORIES) {
    result.set(cat, 0);
  }
  if (!clipScores || clipScores.length === 0) return result;

  const valid = clipScores.filter((s): s is { category: ActiveCategory; score: number } =>
    ALL_ACTIVE_CATEGORIES.includes(s.category as ActiveCategory)
  );
  if (valid.length === 0) return result;

  const temperature = 0.03;
  const maxSim = Math.max(...valid.map((v) => v.score));
  const exps = valid.map((v) => ({
    category: v.category,
    val: Math.exp((v.score - maxSim) / temperature),
  }));
  const sumExp = exps.reduce((acc, item) => acc + item.val, 0);

  for (const item of exps) {
    const prob = sumExp > 0 ? item.val / sumExp : 0;
    result.set(item.category, Math.min(0.95, prob));
  }
  return result;
}

export async function classifyImageOffline(imageUrl: string): Promise<ClassificationResult> {
  const dataUrl = await toCompactDataUrl(imageUrl, 640);

  if (!Capacitor.isNativePlatform()) {
    return {
      category: 'Uncategorized',
      confidence: 0,
      needsReview: true,
      topCandidates: [],
      extractedText: '',
    };
  }

  // Run fast MobileCLIP + ML Kit OCR in parallel for instant search embeddings & text
  const baseAnalysis = await SmartVision.analyzeImage({ dataUrl });
  const extractedText = (baseAnalysis.extractedText || '').replace(/\s+/g, ' ').trim();
  const embedding = baseAnalysis.embedding;

  // Check if the 100% local on-device VLM model is downloaded
  const vlmStatus = await SmartVision.getVlmModelStatus();
  if (vlmStatus.ready) {
    const vlmRes = await SmartVision.classifyWithVlm({ dataUrl });
    const mappedCategory = mapVlmCategoryToSortCategory(vlmRes.category);
    const confidence = Math.max(0, Math.min(0.99, Number(vlmRes.confidence) || 0.9));
    const isLowConfidence = mappedCategory === 'Uncategorized' || confidence < 0.55;

    return {
      category: mappedCategory,
      confidence,
      needsReview: isLowConfidence,
      topCandidates:
        mappedCategory === 'Uncategorized'
          ? []
          : [{ category: mappedCategory, score: confidence }],
      extractedText: (vlmRes.subject ? `${vlmRes.subject} — ${extractedText}` : extractedText).slice(0, 300),
      subject: vlmRes.subject || '',
      embedding,
    };
  }

  // Fallback to pure MobileCLIP2-S0 (zero fragile regex overrides) if VLM model is not downloaded yet
  const clipProbs = normalizeClipScores(baseAnalysis.clipScores || []);
  const ranked = Array.from(clipProbs.entries())
    .map(([category, score]) => ({ category, score }))
    .sort((a, b) => b.score - a.score);

  const best = ranked[0];
  const isLowConfidence = !best || best.score < 0.40;

  return {
    category: isLowConfidence ? 'Uncategorized' : best.category,
    confidence: best ? Math.min(0.99, best.score) : 0,
    needsReview: true,
    topCandidates: ranked.filter((r) => r.score > 0.12).slice(0, 2),
    extractedText: extractedText.slice(0, 300),
    embedding,
  };
}