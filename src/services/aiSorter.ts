import { registerPlugin, Capacitor } from '@capacitor/core';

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

interface SmartVisionPlugin {
  analyzeImage(options: { dataUrl?: string; uri?: string }): Promise<SmartVisionResult>;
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

async function toCompactDataUrl(imageUrl: string, maxDimension = 512): Promise<string> {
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
      resolve(canvas.toDataURL('image/jpeg', 0.85));
    };
    img.onerror = () => reject(new Error('Failed to decode image'));
    img.src = imageUrl;
  });
}

export async function initAIEngines(onStatus?: (msg: string) => void) {
  if (Capacitor.isNativePlatform()) {
    onStatus?.('Native MobileCLIP2-S0 + ML Kit OCR ready...');
  } else {
    onStatus?.('Running in Web preview mode (build Android APK for MobileCLIP + ML Kit)...');
  }
}

// Convert raw MobileCLIP cosine similarities (~0.18-0.34) into calibrated 0-1 probabilities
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

function scoreSignals(
  labels: SmartVisionLabel[],
  extractedText: string,
  isScreenshot: boolean,
  clipScores: ClipCategoryScore[]
): Map<ActiveCategory, number> {
  const clipProbs = normalizeClipScores(clipScores);
  const mlKitMax = new Map<ActiveCategory, number>();
  const ocrMax = new Map<ActiveCategory, number>();

  for (const cat of ALL_ACTIVE_CATEGORIES) {
    mlKitMax.set(cat, 0);
    ocrMax.set(cat, 0);
  }

  const setMlKit = (cat: ActiveCategory, score: number) => {
    if (score > (mlKitMax.get(cat) || 0)) {
      mlKitMax.set(cat, Math.min(0.95, score));
    }
  };

  const setOcr = (cat: ActiveCategory, score: number) => {
    if (score > (ocrMax.get(cat) || 0)) {
      ocrMax.set(cat, Math.min(0.96, score));
    }
  };

  // 1. Visual Object Labels (ML Kit fallback/reinforcement)
  for (const lbl of labels) {
    const t = lbl.text.toLowerCase();
    const c = lbl.confidence;

    if (/\b(shoe|sneaker|footwear|boot|sandal|slipper)\b/.test(t)) {
      setMlKit('Shoes', c * 0.85);
    }
    if (/\b(glasses|sunglasses|eyewear|goggles|spectacles)\b/.test(t)) {
      setMlKit('Glasses', c * 0.92);
    }
    if (/\b(vehicle|car|motorcycle|bicycle|scooter|tire|wheel|automobile|motor vehicle)\b/.test(t)) {
      setMlKit('Vehicles', c * 0.82);
    }
    if (/\b(medicine|pill|capsule|cosmetics|skin care|lotion|perfume|tube|jar|bottle)\b/.test(t)) {
      setMlKit('Health', c * 0.80);
    }
    if (/\b(book|publication|comic|novel|magazine|notebook)\b/.test(t)) {
      setMlKit('Books', c * 0.84);
    }
    if (/\b(clothing|shirt|jacket|jeans|trousers|dress|hat|cap|backpack|handbag|fashion|apparel)\b/.test(t)) {
      setMlKit('Fashion', c * 0.82);
    }
    if (/\b(food|meal|dish|snack|drink|coffee|tea|fruit|vegetable|dessert|cake|pizza|burger|cuisine)\b/.test(t)) {
      setMlKit('Food', c * 0.90);
    }
    if (/\b(mountain|beach|sea|ocean|monument|temple|church|mosque|architecture|nature|landscape|forest|river|waterfall|airplane|train)\b/.test(t)) {
      setMlKit('Travel', c * 0.84);
    }
    if (/\b(computer|laptop|keyboard|mouse|monitor|headphones|watch|clock|electronics|gadget|circuit|hardware)\b/.test(t)) {
      const weight = isScreenshot && t === 'electronics' ? 0.30 : 0.84;
      setMlKit('Gadgets', c * weight);
    }
    if (/\b(person|portrait|selfie|face|smile|man|woman|human)\b/.test(t)) {
      setMlKit('People', c * 0.78);
    }
    if (/\b(product|packaging|furniture|chair|desk|lamp|toy|tool)\b/.test(t)) {
      setMlKit('Products', c * 0.70);
    }
    if (/\b(document|receipt|poster|menu|handwriting)\b/.test(t)) {
      setMlKit('Info', c * 0.72);
    }
  }

  // 2. High-Authority OCR Rules
  const text = extractedText.toLowerCase().replace(/\s+/g, ' ').trim();
  if (text.length >= 3) {
    if (/(capsule|capsules|tablet|tablets|syrup|\bmg\b|\bmcg\b|\biu\b|astaxanthin|magnesium|omega|vitamin|protein|supplement|dosage|prescription|\brx\b|pharmacy|\bspf\b|serum|moisturizer|sunscreen|cleanser|face\s?wash|ointment|ace\.blend)/.test(text)) {
      setOcr('Health', 0.92);
    }
    if (/(lenskart|eyeglass|sunglass|spectacle|blue\s?cut|zero\s?power|anti-glare|powered\s+blu|lenses|frames)/.test(text)) {
      setOcr('Glasses', 0.94);
    }
    if (/(\bbike\b|\bbikes\b|motorcycle|scooter|helmet|ex-showroom|on-road|mileage|\bcc\b|\bbhp\b|torque|km\/l|kmpl|\babs\b|alloy|tyre|yamaha|royal\s?enfield|ktm|honda|mahindra|tata|suv|sedan)/.test(text)) {
      setOcr('Vehicles', 0.91);
    }
    if (/(\bmouse\b|\bdpi\b|keyboard|smartwatch|smart\s?watch|earbuds|headphone|gpu|rtx|gtx|nvidia|ryzen|intel|motherboard|cabinet|ram|ssd|monitor|usb|wireless|steps)/.test(text)) {
      setOcr('Gadgets', 0.89);
    }
    if (/(chatgpt|claude|gemini|openai|anthropic|\bllm\b|system\s+prompt|github|python|typescript|javascript|react|\bapi\b|ollama|vscode|terminal|localhost)/.test(text)) {
      setOcr('AI', 0.90);
    }
    if (/(sneaker|footwear|uk\s?\d+|us\s?\d+|eu\s?\d+|nike|adidas|puma|jordan|reebok|new\s?balance|converse)/.test(text)) {
      setOcr('Shoes', 0.91);
    }
    if (/(cotton|linen|oversized|hoodie|t-shirt|shirt|trouser|denim|kurta|myntra|ajio|zara|h&m)/.test(text)) {
      setOcr('Fashion', 0.86);
    }
    if (/(pnr|flight|boarding|irctc|check-in|check-out|booking\s?id|itinerary|hotel|resort|terminal|gate|ghat|tour)/.test(text)) {
      setOcr('Travel', 0.90);
    }
    if (/(swiggy|zomato|kcal|calories|ingredients|veg|non-veg|restaurant|cafe|menu|order\s?food)/.test(text)) {
      setOcr('Food', 0.90);
    }
    if (/(chapter\s?\d+|isbn|author|published\s?by|edition|novel|paperback|hardcover|table\s?of\s?contents)/.test(text)) {
      setOcr('Books', 0.90);
    }
    if (/(upi|paid\s?to|debited|credited|transaction\s?id|\butr\b|invoice|tax\s?invoice|\bgst\b|receipt|total\s?amount|\botp\b|aadhaar|pan\s?card|roll\s?no|exam|syllabus)/.test(text)) {
      setOcr('Info', 0.91);
    }
    if (/(add\s?to\s?cart|buy\s?now|shop\s?now|price\s?crash|\bmrp\b|₹|rs\.|amazon|flipkart|meesho|discount|%\s?off|free\s?delivery)/.test(text)) {
      setOcr('Products', 0.78);
    }
  }

  // 3. Fuse MobileCLIP2-S0 (primary semantic vision) + ML Kit + OCR
  const hasClip = Array.from(clipProbs.values()).some((v) => v > 0);
  const finalScores = new Map<ActiveCategory, number>();

  for (const cat of ALL_ACTIVE_CATEGORIES) {
    const clip = clipProbs.get(cat) || 0;
    const mlk = mlKitMax.get(cat) || 0;
    const ocr = ocrMax.get(cat) || 0;

    // MobileCLIP leads visual understanding; ML Kit acts as backup if CLIP wasn't loaded
    const visualBase = hasClip ? Math.max(clip, mlk * 0.78) : mlk;
    const base = Math.max(visualBase, ocr);

    // Synergy boosts when multiple independent signals agree
    let bonus = 0;
    if (clip > 0.30 && ocr > 0.35) bonus += 0.05;
    if (clip > 0.30 && mlk > 0.35) bonus += 0.04;

    finalScores.set(cat, Math.min(0.99, base + bonus));
  }

  return finalScores;
}

export async function classifyImageOffline(imageUrl: string): Promise<ClassificationResult> {
  const dataUrl = await toCompactDataUrl(imageUrl, 512);

  let labels: SmartVisionLabel[] = [];
  let extractedText = '';
  let isScreenshot = false;
  let clipScores: ClipCategoryScore[] = [];
  let embedding: number[] | undefined;

  if (Capacitor.isNativePlatform()) {
    const res = await SmartVision.analyzeImage({ dataUrl });
    labels = res.labels || [];
    extractedText = (res.extractedText || '').replace(/\s+/g, ' ').trim();
    isScreenshot = Boolean(res.isScreenshot);
    clipScores = res.clipScores || [];
    embedding = res.embedding;
  }

  const scoreMap = scoreSignals(labels, extractedText, isScreenshot, clipScores);

  const ranked = Array.from(scoreMap.entries())
    .map(([category, score]) => ({ category, score }))
    .sort((a, b) => b.score - a.score);

  const best = ranked[0];
  const second = ranked[1];

  const isLowConfidence = !best || best.score < 0.40;
  const isTooClose = Boolean(
    best &&
      second &&
      best.score >= 0.40 &&
      best.score - second.score < 0.08 &&
      best.score < 0.80
  );

  return {
    category: isLowConfidence ? 'Uncategorized' : best.category,
    confidence: best ? Math.min(0.99, best.score) : 0,
    needsReview: isLowConfidence || isTooClose,
    topCandidates: ranked.filter((r) => r.score > 0.12).slice(0, 2),
    extractedText: extractedText.slice(0, 300),
    embedding,
  };
}