import { pipeline, env } from '@huggingface/transformers';
import { createWorker, type Worker } from 'tesseract.js';

// Download quantized model weights once and cache locally in browser/WebView storage
env.allowLocalModels = false;
env.useBrowserCache = true;

export type SortCategory =
  | 'Travel'
  | 'Products'
  | 'Books'
  | 'Glasses'
  | 'Shoes'
  | 'AI'
  | 'Info'
  | 'Uncategorized';

export interface ClassificationResult {
  category: SortCategory;
  confidence: number;
  needsReview: boolean;
  topCandidates: { category: SortCategory; score: number }[];
  extractedText: string;
}

const CATEGORY_PROMPTS: { category: Exclude<SortCategory, 'Uncategorized'>; prompt: string }[] = [
  { category: 'Travel', prompt: 'a travel photo of scenery, mountains, beach, monument, hotel, flight ticket, or map' },
  { category: 'Products', prompt: 'an online shopping product listing, gadget, clothes, price tag, or e-commerce app screenshot' },
  { category: 'Books', prompt: 'a physical book cover, open book pages, novel, textbook, or reading quote screenshot' },
  { category: 'Glasses', prompt: 'eyeglasses, sunglasses, spectacles frames, or eyewear product photo' },
  { category: 'Shoes', prompt: 'shoes, sneakers, running footwear, sandals, or boots' },
  { category: 'AI', prompt: 'artificial intelligence chat interface, ChatGPT, Claude, Gemini, code editor, or tech diagram' },
  { category: 'Info', prompt: 'a text document, receipt, bill, bank transaction, notes, list, or informational screenshot' },
];

// eslint-disable-next-line @typescript-eslint/no-explicit-any
let classifierInstance: any = null;
let ocrWorkerInstance: Worker | null = null;

/**
 * Downscales any huge 4K/upscaled image to a tiny canvas data URL in memory.
 * Prevents 2020-era phones (3-4GB RAM) from freezing or running out of memory.
 */
async function downscaleImage(
  imageUrl: string,
  maxDimension: number
): Promise<{ dataUrl: string; width: number; height: number }> {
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
      resolve({
        dataUrl: canvas.toDataURL('image/jpeg', 0.82),
        width: origW,
        height: origH,
      });
    };
    img.onerror = () => reject(new Error('Failed to decode image'));
    img.src = imageUrl;
  });
}

export async function initAIEngines(onStatus?: (msg: string) => void) {
  try {
    if (!classifierInstance) {
      onStatus?.('Loading offline CLIP Vision AI (cached locally)...');
      classifierInstance = await pipeline(
        'zero-shot-image-classification',
        'Xenova/clip-vit-base-patch32',
        { dtype: 'q8' }
      );
    }

    if (!ocrWorkerInstance) {
      onStatus?.('Initializing fast OCR engine...');
      ocrWorkerInstance = await createWorker('eng');
    }
  } catch (err) {
    console.error('AI Engine init failed:', err);
    throw err;
  }
}

function cleanOcrText(rawText: string, ocrConfidence: number): string {
  if (ocrConfidence < 58) return '';
  const cleaned = rawText.replace(/\s+/g, ' ').trim();
  if (cleaned.length < 12) return '';

  const alphanumericCount = (cleaned.match(/[a-zA-Z0-9]/g) || []).length;
  if (alphanumericCount / cleaned.length < 0.55) return '';

  return cleaned;
}

export async function classifyImageOffline(imageUrl: string): Promise<ClassificationResult> {
  await initAIEngines();

  // 1. Shrink to 256px thumbnail first so 50MP / 4x-upscaled images process in ~5ms
  const thumb = await downscaleImage(imageUrl, 256);

  // 2. Run MobileCLIP Vision on the tiny 256px thumbnail
  const candidateLabels = CATEGORY_PROMPTS.map((c) => c.prompt);
  const visionOutputs: { label: string; score: number }[] = await classifierInstance(
    thumb.dataUrl,
    candidateLabels
  );

  const scoreMap = new Map<Exclude<SortCategory, 'Uncategorized'>, number>();
  for (const out of visionOutputs) {
    const matched = CATEGORY_PROMPTS.find((c) => c.prompt === out.label);
    if (matched) {
      scoreMap.set(matched.category, out.score);
    }
  }

  const initialTop = Array.from(scoreMap.values()).sort((a, b) => b - a)[0] || 0;
  const aspectRatio = thumb.height / Math.max(1, thumb.width);
  const looksLikePhoneScreenshot = aspectRatio >= 1.65 || aspectRatio <= 0.62;

  // 3. Smart Conditional OCR: Only run OCR if it looks like a screenshot OR Vision isn't confident yet
  let extractedText = '';
  if (ocrWorkerInstance && (looksLikePhoneScreenshot || initialTop < 0.52)) {
    try {
      const ocrImage = await downscaleImage(imageUrl, 720);
      const { data } = await ocrWorkerInstance.recognize(ocrImage.dataUrl);
      extractedText = cleanOcrText(data.text || '', data.confidence || 0);
    } catch {
      extractedText = '';
    }
  }

  const lowerText = extractedText.toLowerCase();
  if (lowerText.length > 0) {
    const boost = (cat: Exclude<SortCategory, 'Uncategorized'>, amount: number) => {
      scoreMap.set(cat, Math.min(0.99, (scoreMap.get(cat) || 0) + amount));
    };

    if (/(chatgpt|claude|gemini|prompt|llm|github|python|typescript|api|ollama)/.test(lowerText)) {
      boost('AI', 0.22);
    }
    if (/(add to cart|buy now|mrp|₹|rs\.|amazon|flipkart|myntra|discount|delivery)/.test(lowerText)) {
      boost('Products', 0.2);
    }
    if (/(chapter|author|isbn|page \d+|novel|edition|published)/.test(lowerText)) {
      boost('Books', 0.2);
    }
    if (/(pnr|flight|boarding|irctc|check-in|booking|itinerary|hotel)/.test(lowerText)) {
      boost('Travel', 0.22);
    }
    if (/(sneaker|footwear|uk \d+|size \d+|nike|adidas|puma)/.test(lowerText)) {
      boost('Shoes', 0.18);
    }
    if (/(lenskart|eyeglass|sunglass|frame|lens|power)/.test(lowerText)) {
      boost('Glasses', 0.2);
    }
    if (/(upi|paid to|transaction|invoice|receipt|total|date|otp)/.test(lowerText)) {
      boost('Info', 0.18);
    }
  }

  // 4. Rank categories & detect ambiguity ("Needs Review")
  const ranked = Array.from(scoreMap.entries())
    .map(([category, score]) => ({ category, score }))
    .sort((a, b) => b.score - a.score);

  const best = ranked[0];
  const second = ranked[1];

  const isLowConfidence = !best || best.score < 0.28;
  const isTooClose = best && second && best.score - second.score < 0.06 && best.score < 0.5;
  const needsReview = Boolean(isLowConfidence || isTooClose);

  return {
    category: isLowConfidence ? 'Uncategorized' : best.category,
    confidence: best ? best.score : 0,
    needsReview,
    topCandidates: ranked.slice(0, 2),
    extractedText: extractedText.slice(0, 300),
  };
}