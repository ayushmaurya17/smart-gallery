import { get, set, del } from 'idb-keyval';
import type { SortCategory } from './aiSorter.ts';  

export interface StoredPhotoRecord {
  id: string;
  name: string;
  blob: Blob;
  category: SortCategory;
  
  confidence: number;
  needsReview: boolean;
  topCandidates: { category: SortCategory; score: number }[];
  extractedText?: string;
  createdAt: number;
}

const DB_KEY = 'smart_gallery_records_v1';

export async function loadSavedPhotos(): Promise<StoredPhotoRecord[]> {
  try {
    const records = await get<StoredPhotoRecord[]>(DB_KEY);
    return Array.isArray(records) ? records : [];
  } catch (err) {
    console.error('Failed to read from IndexedDB:', err);
    return [];
  }
}

export async function saveAllPhotos(records: StoredPhotoRecord[]): Promise<void> {
  try {
    await set(DB_KEY, records);
  } catch (err) {
    console.error('Failed to save to IndexedDB:', err);
  }
}

export async function clearSavedPhotos(): Promise<void> {
  await del(DB_KEY);
}