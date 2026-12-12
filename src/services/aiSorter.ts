import { registerPlugin, Capacitor } from '@capacitor/core';

export interface SmartVisionLabel {
  text: string;
  confidence: number;
  index: number;
}

export interface SmartVisionResult {
  labels: SmartVisionLabel[];
  extractedText: string;
  width: number;
  height: number;
}

interface SmartVisionPlugin {
  analyzeImage(options: { dataUrl?: string; uri?: string }): Promise<SmartVisionResult>;
}

const SmartVision = registerPlugin<SmartVisionPlugin>('SmartVision');

export type SortCategory =
  | 'Travel'
  | 'Products'
  | 'Health'
  | 'Vehicles'
  | 'Fashion'
  | 'Books'
  | 'Glasses'
  | 'Shoes'
  | 'AI'
  | 'Info'
  | 'Food'
  | 'Uncategorized';

export interface ClassificationResult {
  category: SortCategory;
  confidence: number;
  needsReview: boolean;
  topCandidates: { category: SortCategory; score: number }[];
  extractedText: string;
}

type ActiveCategory = Exclude<SortCategory, 'Uncategorized'>;

const ALL_ACTIVE_CATEGORIES: ActiveCategory[] = [
  'Travel',
  'Products',
  'Health',
  'Vehicles',
  'Fashion',
  'Books',
  'Glasses',
  'Shoes',
  'AI',
  'Info',
  'Food',
];

/**
 * Downscales any image URL/Blob URL to a lightweight 512px JPEG data URL
 * so native ML Kit decodes it in ~5ms with minimal bridge overhead.
 */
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
    onStatus?.('Native ML Kit Vision + OCR ready (hardware accelerated)...');
  } else {
    onStatus?.('Running in Web preview mode (build Android APK for full ML Kit)...');
  }
}

/**
 * Maps ML Kit's 400+ native object labels + extracted Latin/Devanagari OCR text
 * into weighted category scores.
 */
function scoreSignals(labels: SmartVisionLabel[], extractedText: string): Map<ActiveCategory, number> {
  const scores = new Map<ActiveCategory, number>();
  for (const cat of ALL_ACTIVE_CATEGORIES) {
    scores.set(cat, 0);
  }

  const add = (cat: ActiveCategory, points: number) => {
    scores.set(cat, Math.min(0.99, (scores.get(cat) || 0) + points));
  };

  // 1. Score native ML Kit visual object labels
  for (const lbl of labels) {
    const t = lbl.text.toLowerCase();
    const c = lbl.confidence;

    if (/(shoe|sneaker|footwear|boot|sandal|slipper|heel)/.test(t)) {
      add('Shoes', c * 0.95);
    }
    if (/(glasses|sunglasses|eyewear|goggles|spectacles)/.test(t)) {
      add('Glasses', c * 0.95);
    }
    if (/(vehicle|car|motorcycle|bicycle|scooter|tire|wheel|automobile|motor vehicle|transport)/.test(t)) {
      add('Vehicles', c * 0.9);
    }
    if (/(medicine|pill|capsule|bottle|cosmetics|skin care|lotion|perfume|tube|jar)/.test(t)) {
      add('Health', c * 0.72);
    }
    if (/(book|publication|comic|novel|magazine|paper|newspaper|notebook)/.test(t)) {
      add('Books', c * 0.82);
    }
    if (/(clothing|shirt|jacket|jeans|trousers|dress|hat|cap|watch|bag|backpack|handbag|fashion|textile|apparel)/.test(t)) {
      add('Fashion', c * 0.85);
    }
    if (/(food|meal|dish|snack|drink|coffee|tea|fruit|vegetable|dessert|cake|pizza|burger|cuisine)/.test(t)) {
      add('Food', c * 0.9);
    }
    if (/(mountain|beach|sea|ocean|sky|monument|temple|church|mosque|building|architecture|nature|landscape|forest|river|waterfall|airplane|train)/.test(t)) {
      add('Travel', c * 0.82);
    }
    if (/(computer|laptop|keyboard|monitor|electronics|gadget|phone|mobile|circuit|technology|screen|software|robot)/.test(t)) {
      add('AI', c * 0.78);
    }
    if (/(product|box|packaging|furniture|chair|desk|lamp|toy|tool)/.test(t)) {
      add('Products', c * 0.65);
    }
    if (/(document|receipt|screenshot|poster|menu|sign|text|handwriting)/.test(t)) {
      add('Info', c * 0.6);
    }
  }

  // 2. Score extracted OCR text (high-precision overrides for labels, receipts, UIs)
  const text = extractedText.toLowerCase().replace(/\s+/g, ' ').trim();
  if (text.length >= 4) {
    // Health, supplements & medical products
    if (/(capsule|capsules|tablet|tablets|syrup|mg\b|mcg\b|iu\b|astaxanthin|omega|vitamin|protein|supplement|dosage|prescription|rx|pharmacy|spf|serum|moisturizer|sunscreen|ointment)/.test(text)) {
      add('Health', 0.65);
    }

    // Vehicles & bikes
    if (/(ex-showroom|on-road|mileage|cc\b|bhp|torque|km\/l|kmpl|abs|alloy|tyre|chassis|bmw|yamaha|royal enfield|ktm|honda|mahindra|tata|suv|sedan)/.test(text)) {
      add('Vehicles', 0.6);
    }

    // AI, code & tech UIs
    if (/(chatgpt|claude|gemini|openai|anthropic|llm|prompt|github|python|typescript|javascript|react|api|ollama|nvidia|rtx|processor|ram|ssd|benchmark)/.test(text)) {
      add('AI', 0.6);
    }

    // Footwear
    if (/(sneaker|footwear|uk \d+|us \d+|eu \d+|nike|adidas|puma|jordan|reebok|new balance|converse)/.test(text)) {
      add('Shoes', 0.6);
    }

    // Eyewear
    if (/(lenskart|eyeglass|sunglass|spectacle|blue cut|zero power|anti-glare|frame width|lens)/.test(text)) {
      add('Glasses', 0.65);
    }

    // Fashion & clothing
    if (/(cotton|linen|oversized|hoodie|t-shirt|shirt|trouser|denim|kurta|size:\s*(s|m|l|xl|xxl)|myntra|ajio|zara|h&m)/.test(text)) {
      add('Fashion', 0.55);
    }

    // Travel & bookings
    if (/(pnr|flight|boarding|irctc|check-in|check-out|booking id|itinerary|hotel|resort|terminal|gate|ghat|tour)/.test(text)) {
      add('Travel', 0.65);
    }

    // Food & delivery
    if (/(swiggy|zomato|kcal|calories|ingredients|veg|non-veg|restaurant|cafe|menu|order food)/.test(text)) {
      add('Food', 0.6);
    }

    // Books & reading
    if (/(chapter \d+|isbn|author|published by|edition|novel|paperback|hardcover|table of contents|preface)/.test(text)) {
      add('Books', 0.65);
    }

    // Receipts, UPI payments, OTPs & notes
    if (/(upi|paid to|debited|credited|transaction id|utr|invoice|tax invoice|gst|receipt|total amount|otp|aadhaar|pan card|roll no|exam|syllabus)/.test(text)) {
      add('Info', 0.62);
    }

    // General e-commerce listings (if not already strongly matched to a specific item type)
    if (/(add to cart|buy now|mrp|₹|rs\.|amazon|flipkart|meesho|discount|% off|free delivery|in stock|ratings|reviews)/.test(text)) {
      add('Products', 0.45);
    }
  }

  return scores;
}

export async function classifyImageOffline(imageUrl: string): Promise<ClassificationResult> {
  const dataUrl = await toCompactDataUrl(imageUrl, 512);

  let labels: SmartVisionLabel[] = [];
  let extractedText = '';

  if (Capacitor.isNativePlatform()) {
    const res = await SmartVision.analyzeImage({ dataUrl });
    labels = res.labels || [];
    extractedText = (res.extractedText || '').replace(/\s+/g, ' ').trim();
  }

  const scoreMap = scoreSignals(labels, extractedText);

  const ranked = Array.from(scoreMap.entries())
    .map(([category, score]) => ({ category, score }))
    .sort((a, b) => b.score - a.score);

  const best = ranked[0];
  const second = ranked[1];

  const isLowConfidence = !best || best.score < 0.35;
  const isTooClose = Boolean(
    best &&
      second &&
      best.score >= 0.35 &&
      best.score - second.score < 0.12 &&
      best.score < 0.72
  );

  return {
    category: isLowConfidence ? 'Uncategorized' : best.category,
    confidence: best ? Math.min(0.99, best.score) : 0,
    needsReview: isLowConfidence || isTooClose,
    topCandidates: ranked.filter((r) => r.score > 0.1).slice(0, 2),
    extractedText: extractedText.slice(0, 300),
  };
}