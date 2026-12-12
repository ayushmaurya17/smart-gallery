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
  isScreenshot?: boolean;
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
    onStatus?.('Native ML Kit Vision + OCR ready...');
  } else {
    onStatus?.('Running in Web preview mode (build Android APK for ML Kit)...');
  }
}

function scoreSignals(
  labels: SmartVisionLabel[],
  extractedText: string,
  isScreenshot: boolean
): Map<ActiveCategory, number> {
  const visualMax = new Map<ActiveCategory, number>();
  const ocrMax = new Map<ActiveCategory, number>();

  for (const cat of ALL_ACTIVE_CATEGORIES) {
    visualMax.set(cat, 0);
    ocrMax.set(cat, 0);
  }

  // Non-additive: keep only the strongest single label per category so synonym tags don't stack
  const setVisual = (cat: ActiveCategory, score: number) => {
    if (score > (visualMax.get(cat) || 0)) {
      visualMax.set(cat, Math.min(0.95, score));
    }
  };

  const setOcr = (cat: ActiveCategory, score: number) => {
    if (score > (ocrMax.get(cat) || 0)) {
      ocrMax.set(cat, Math.min(0.96, score));
    }
  };

  // 1. Visual Object Labels (ML Kit)
  for (const lbl of labels) {
    const t = lbl.text.toLowerCase();
    const c = lbl.confidence;

    if (/\b(shoe|sneaker|footwear|boot|sandal|slipper)\b/.test(t)) {
      setVisual('Shoes', c * 0.88);
    }
    if (/\b(glasses|sunglasses|eyewear|goggles|spectacles)\b/.test(t)) {
      setVisual('Glasses', c * 0.94);
    }
    if (/\b(vehicle|car|motorcycle|bicycle|scooter|tire|wheel|automobile|motor vehicle)\b/.test(t)) {
      setVisual('Vehicles', c * 0.84);
    }
    if (/\b(medicine|pill|capsule|cosmetics|skin care|lotion|perfume|tube|jar|bottle)\b/.test(t)) {
      setVisual('Health', c * 0.82);
    }
    if (/\b(book|publication|comic|novel|magazine|notebook)\b/.test(t)) {
      setVisual('Books', c * 0.85);
    }
    if (/\b(clothing|shirt|jacket|jeans|trousers|dress|hat|cap|backpack|handbag|fashion|apparel)\b/.test(t)) {
      setVisual('Fashion', c * 0.85);
    }
    if (/\b(food|meal|dish|snack|drink|coffee|tea|fruit|vegetable|dessert|cake|pizza|burger|cuisine)\b/.test(t)) {
      setVisual('Food', c * 0.92);
    }
    if (/\b(mountain|beach|sea|ocean|monument|temple|church|mosque|architecture|nature|landscape|forest|river|waterfall|airplane|train)\b/.test(t)) {
      setVisual('Travel', c * 0.86);
    }
    if (/\b(computer|laptop|keyboard|mouse|monitor|headphones|watch|clock|electronics|gadget|circuit|hardware)\b/.test(t)) {
      // Ignore generic "Electronics" on phone screenshots since every screenshot has a phone frame
      const weight = isScreenshot && t === 'electronics' ? 0.35 : 0.86;
      setVisual('Gadgets', c * weight);
    }
    if (/\b(person|portrait|selfie|face|smile|man|woman|human)\b/.test(t)) {
      setVisual('People', c * 0.78);
    }
    if (/\b(product|packaging|furniture|chair|desk|lamp|toy|tool)\b/.test(t)) {
      setVisual('Products', c * 0.72);
    }
    if (/\b(document|receipt|poster|menu|handwriting)\b/.test(t)) {
      setVisual('Info', c * 0.74);
    }
  }

  // 2. High-Authority OCR Rules (exact product/brand/domain text beats background shapes)
  const text = extractedText.toLowerCase().replace(/\s+/g, ' ').trim();
  if (text.length >= 3) {
    // Health, supplements & skincare
    if (/(capsule|capsules|tablet|tablets|syrup|\bmg\b|\bmcg\b|\biu\b|astaxanthin|magnesium|omega|vitamin|protein|supplement|dosage|prescription|\brx\b|pharmacy|\bspf\b|serum|moisturizer|sunscreen|cleanser|face\s?wash|ointment|ace\.blend)/.test(text)) {
      setOcr('Health', 0.92);
    }

    // Eyewear
    if (/(lenskart|eyeglass|sunglass|spectacle|blue\s?cut|zero\s?power|anti-glare|powered\s+blu|lenses|frames)/.test(text)) {
      setOcr('Glasses', 0.94);
    }

    // Vehicles & bikes
    if (/(\bbike\b|\bbikes\b|motorcycle|scooter|helmet|ex-showroom|on-road|mileage|\bcc\b|\bbhp\b|torque|km\/l|kmpl|\babs\b|alloy|tyre|yamaha|royal\s?enfield|ktm|honda|mahindra|tata|suv|sedan)/.test(text)) {
      setOcr('Vehicles', 0.91);
    }

    // Gadgets, PC hardware & peripherals
    if (/(\bmouse\b|\bdpi\b|keyboard|smartwatch|smart\s?watch|earbuds|headphone|gpu|rtx|gtx|nvidia|ryzen|intel|motherboard|cabinet|ram|ssd|monitor|usb|wireless|steps)/.test(text)) {
      setOcr('Gadgets', 0.89);
    }

    // AI & Coding (strictly software/LLM/code terms—avoid matching "for prompt" in photo captions)
    if (/(chatgpt|claude|gemini|openai|anthropic|\bllm\b|system\s+prompt|github|python|typescript|javascript|react|\bapi\b|ollama|vscode|terminal|localhost)/.test(text)) {
      setOcr('AI', 0.9);
    }

    // Footwear
    if (/(sneaker|footwear|uk\s?\d+|us\s?\d+|eu\s?\d+|nike|adidas|puma|jordan|reebok|new\s?balance|converse)/.test(text)) {
      setOcr('Shoes', 0.91);
    }

    // Fashion & apparel
    if (/(cotton|linen|oversized|hoodie|t-shirt|shirt|trouser|denim|kurta|myntra|ajio|zara|h&m)/.test(text)) {
      setOcr('Fashion', 0.86);
    }

    // Travel & bookings
    if (/(pnr|flight|boarding|irctc|check-in|check-out|booking\s?id|itinerary|hotel|resort|terminal|gate|ghat|tour)/.test(text)) {
      setOcr('Travel', 0.9);
    }

    // Food & delivery
    if (/(swiggy|zomato|kcal|calories|ingredients|veg|non-veg|restaurant|cafe|menu|order\s?food)/.test(text)) {
      setOcr('Food', 0.9);
    }

    // Books & reading
    if (/(chapter\s?\d+|isbn|author|published\s?by|edition|novel|paperback|hardcover|table\s?of\s?contents)/.test(text)) {
      setOcr('Books', 0.9);
    }

    // Receipts, UPI payments, OTPs & notes
    if (/(upi|paid\s?to|debited|credited|transaction\s?id|\butr\b|invoice|tax\s?invoice|\bgst\b|receipt|total\s?amount|\botp\b|aadhaar|pan\s?card|roll\s?no|exam|syllabus)/.test(text)) {
      setOcr('Info', 0.91);
    }

    // General shopping promos / e-commerce listings
    if (/(add\s?to\s?cart|buy\s?now|shop\s?now|price\s?crash|\bmrp\b|₹|rs\.|amazon|flipkart|meesho|discount|%\s?off|free\s?delivery)/.test(text)) {
      setOcr('Products', 0.78);
    }
  }

  // Combine visual & OCR non-additively: OCR wins cleanly when present, with a small synergy bonus if both agree
  const finalScores = new Map<ActiveCategory, number>();
  for (const cat of ALL_ACTIVE_CATEGORIES) {
    const v = visualMax.get(cat) || 0;
    const o = ocrMax.get(cat) || 0;
    const base = Math.max(v, o);
    const synergy = v > 0.35 && o > 0.35 ? 0.04 : 0;
    finalScores.set(cat, Math.min(0.99, base + synergy));
  }

  return finalScores;
}

export async function classifyImageOffline(imageUrl: string): Promise<ClassificationResult> {
  const dataUrl = await toCompactDataUrl(imageUrl, 512);

  let labels: SmartVisionLabel[] = [];
  let extractedText = '';
  let isScreenshot = false;

  if (Capacitor.isNativePlatform()) {
    const res = await SmartVision.analyzeImage({ dataUrl });
    labels = res.labels || [];
    extractedText = (res.extractedText || '').replace(/\s+/g, ' ').trim();
    isScreenshot = Boolean(res.isScreenshot);
  }

  const scoreMap = scoreSignals(labels, extractedText, isScreenshot);

  const ranked = Array.from(scoreMap.entries())
    .map(([category, score]) => ({ category, score }))
    .sort((a, b) => b.score - a.score);

  const best = ranked[0];
  const second = ranked[1];

  const isLowConfidence = !best || best.score < 0.42;
  const isTooClose = Boolean(
    best &&
      second &&
      best.score >= 0.42 &&
      best.score - second.score < 0.10 &&
      best.score < 0.82
  );

  return {
    category: isLowConfidence ? 'Uncategorized' : best.category,
    confidence: best ? Math.min(0.99, best.score) : 0,
    needsReview: isLowConfidence || isTooClose,
    topCandidates: ranked.filter((r) => r.score > 0.15).slice(0, 2),
    extractedText: extractedText.slice(0, 300),
  };
}