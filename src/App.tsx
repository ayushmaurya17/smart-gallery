import React, { useState, useRef, useEffect } from 'react';
import {
  FolderOpen,
  Sparkles,
  Trash2,
  X,
  Plane,
  ShoppingBag,
  BookOpen,
  Glasses,
  Footprints,
  Cpu,
  Info,
  HelpCircle,
  CheckCircle2,
  Play,
  RotateCcw,
  AlertCircle,
  Database,
  HeartPulse,
  Car,
  Shirt,
  Utensils,
  Laptop,
  User,
  Download,
} from 'lucide-react';
import { Capacitor } from '@capacitor/core';
import {
  classifyImageOffline,
  initAIEngines,
  checkVlmReady,
  downloadLocalVlm,
  unloadLocalVlm,
  DEFAULT_VLM_MODEL_URL,
  type SortCategory,
} from './services/aiSorter';
import {
  loadSavedPhotos,
  saveAllPhotos,
  clearSavedPhotos,
  type StoredPhotoRecord,
} from './services/storage';

export type CategoryId = 'All' | SortCategory;

export interface PhotoItem {
  id: string;
  name: string;
  blob: Blob;
  url: string;
  category: SortCategory;
  confidence: number;
  needsReview: boolean;
  topCandidates: { category: SortCategory; score: number }[];
  extractedText?: string;
  createdAt: number;
}

const CATEGORIES: {
  id: SortCategory;
  label: string;
  icon: React.ReactNode;
  accent: string;
}[] = [
  { id: 'Health', label: 'Health & Meds', icon: <HeartPulse className="w-5 h-5" />, accent: 'text-teal-400 bg-teal-500/10 border-teal-500/20' },
  { id: 'Vehicles', label: 'Vehicles', icon: <Car className="w-5 h-5" />, accent: 'text-orange-400 bg-orange-500/10 border-orange-500/20' },
  { id: 'Fashion', label: 'Fashion', icon: <Shirt className="w-5 h-5" />, accent: 'text-pink-400 bg-pink-500/10 border-pink-500/20' },
  { id: 'Products', label: 'Products', icon: <ShoppingBag className="w-5 h-5" />, accent: 'text-amber-400 bg-amber-500/10 border-amber-500/20' },
  { id: 'Glasses', label: 'Glasses', icon: <Glasses className="w-5 h-5" />, accent: 'text-violet-400 bg-violet-500/10 border-violet-500/20' },
  { id: 'Shoes', label: 'Shoes', icon: <Footprints className="w-5 h-5" />, accent: 'text-rose-400 bg-rose-500/10 border-rose-500/20' },
  { id: 'Gadgets', label: 'Gadgets', icon: <Laptop className="w-5 h-5" />, accent: 'text-blue-400 bg-blue-500/10 border-blue-500/20' },
  { id: 'AI', label: 'AI & Code', icon: <Cpu className="w-5 h-5" />, accent: 'text-cyan-400 bg-cyan-500/10 border-cyan-500/20' },
  { id: 'Books', label: 'Books', icon: <BookOpen className="w-5 h-5" />, accent: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20' },
  { id: 'Travel', label: 'Travel', icon: <Plane className="w-5 h-5" />, accent: 'text-sky-400 bg-sky-500/10 border-sky-500/20' },
  { id: 'Food', label: 'Food', icon: <Utensils className="w-5 h-5" />, accent: 'text-lime-400 bg-lime-500/10 border-lime-500/20' },
  { id: 'People', label: 'People', icon: <User className="w-5 h-5" />, accent: 'text-purple-400 bg-purple-500/10 border-purple-500/20' },
  { id: 'Info', label: 'Info & Notes', icon: <Info className="w-5 h-5" />, accent: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20' },
  { id: 'Uncategorized', label: 'Other', icon: <HelpCircle className="w-5 h-5" />, accent: 'text-zinc-400 bg-zinc-500/10 border-zinc-500/20' },
];

function toStoredRecords(items: PhotoItem[]): StoredPhotoRecord[] {
  return items.map(({ id, name, blob, category, confidence, needsReview, topCandidates, extractedText, createdAt }) => ({
    id,
    name,
    blob,
    category,
    confidence,
    needsReview,
    topCandidates,
    extractedText,
    createdAt,
  }));
}

export function App() {
  const [photos, setPhotos] = useState<PhotoItem[]>([]);
  const [isRestoring, setIsRestoring] = useState(true);
  const [selectedCategory, setSelectedCategory] = useState<CategoryId>('All');
  const [activePhoto, setActivePhoto] = useState<PhotoItem | null>(null);
  const [reviewPhoto, setReviewPhoto] = useState<PhotoItem | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [engineStatus, setEngineStatus] = useState<string>('');
  const [scanProgress, setScanProgress] = useState({ current: 0, total: 0, currentFile: '', skipped: 0 });

  // Local On-Device VLM state
  const [vlmReady, setVlmReady] = useState<boolean | null>(null);
  const [isDownloadingVlm, setIsDownloadingVlm] = useState(false);
  const [vlmDownloadPercent, setVlmDownloadPercent] = useState(0);
  const [vlmError, setVlmError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Restore saved photos & check local VLM model status on startup
  useEffect(() => {
    let active = true;
    (async () => {
      const [saved, vlmStatus] = await Promise.all([
        loadSavedPhotos(),
        checkVlmReady().catch(() => ({ ready: false, path: '', sizeBytes: 0 })),
      ]);
      if (!active) return;

      const hydrated: PhotoItem[] = saved.map((rec) => ({
        ...rec,
        url: URL.createObjectURL(rec.blob),
      }));
      setPhotos(hydrated);
      setVlmReady(vlmStatus.ready);
      setIsRestoring(false);
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleDownloadVlm = async () => {
    if (isDownloadingVlm) return;
    setIsDownloadingVlm(true);
    setVlmError(null);
    setVlmDownloadPercent(0);

    try {
      const res = await downloadLocalVlm(DEFAULT_VLM_MODEL_URL, (prog) => {
        setVlmDownloadPercent(prog.percent);
      });
      setVlmReady(res.ready);
    } catch (err) {
      setVlmError(err instanceof Error ? err.message : 'Download failed. Check internet & retry.');
    } finally {
      setIsDownloadingVlm(false);
    }
  };

  const handleFilesSelected = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const fileList = e.target.files;
    if (!fileList || fileList.length === 0) return;

    const imageFiles = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
    if (imageFiles.length === 0) return;

    // Skip files already indexed (matching filename + file size)
    const existingKeys = new Set(photos.map((p) => `${p.name}::${p.blob.size}`));
    const newFiles = imageFiles.filter((f) => !existingKeys.has(`${f.name}::${f.size}`));
    const skippedCount = imageFiles.length - newFiles.length;

    if (newFiles.length === 0) {
      setScanProgress({ current: 0, total: 0, currentFile: '', skipped: skippedCount });
      e.target.value = '';
      return;
    }

    setIsScanning(true);
    setScanProgress({ current: 0, total: newFiles.length, currentFile: '', skipped: skippedCount });

    await initAIEngines((statusMsg) => setEngineStatus(statusMsg));
    setEngineStatus('');

    const sortedBatch: PhotoItem[] = [...photos];

    try {
      for (let i = 0; i < newFiles.length; i++) {
        const file = newFiles[i];
        const url = URL.createObjectURL(file);

        setScanProgress({
          current: i + 1,
          total: newFiles.length,
          currentFile: file.name,
          skipped: skippedCount,
        });

        const result = await classifyImageOffline(url);

        const item: PhotoItem = {
          id: `${file.name}-${file.lastModified}-${Date.now()}-${i}`,
          name: file.name,
          blob: file,
          url,
          category: result.category,
          confidence: result.confidence,
          needsReview: result.needsReview,
          topCandidates: result.topCandidates,
          extractedText: result.extractedText,
          createdAt: Date.now(),
        };

        sortedBatch.push(item);
        setPhotos([...sortedBatch]);
        await new Promise((r) => setTimeout(r, 15));
      }

      // Persist the updated library to local storage
      await saveAllPhotos(toStoredRecords(sortedBatch));
    } finally {
      // Free VLM RAM after batch completes
      await unloadLocalVlm().catch(() => {});
      setIsScanning(false);
      e.target.value = '';
    }
  };

  const handleAssignCategory = async (photoId: string, newCategory: SortCategory) => {
    const updated = photos.map((p) =>
      p.id === photoId
        ? { ...p, category: newCategory, needsReview: false, confidence: 1 }
        : p
    );
    setPhotos(updated);
    await saveAllPhotos(toStoredRecords(updated));

    if (reviewPhoto?.id === photoId) {
      const remaining = updated.filter((p) => p.needsReview);
      setReviewPhoto(remaining.length > 0 ? remaining[0] : null);
    }

    if (activePhoto?.id === photoId) {
      setActivePhoto((prev) => (prev ? { ...prev, category: newCategory, needsReview: false } : null));
    }
  };

  const handleDeletePhoto = async (id: string) => {
    const target = photos.find((p) => p.id === id);
    if (target) URL.revokeObjectURL(target.url);

    const updated = photos.filter((p) => p.id !== id);
    setPhotos(updated);
    await saveAllPhotos(toStoredRecords(updated));

    if (activePhoto?.id === id) setActivePhoto(null);
    if (reviewPhoto?.id === id) {
      const remaining = updated.filter((p) => p.needsReview);
      setReviewPhoto(remaining.length > 0 ? remaining[0] : null);
    }
  };

  const handleReset = async () => {
    photos.forEach((p) => URL.revokeObjectURL(p.url));
    setPhotos([]);
    setSelectedCategory('All');
    setReviewPhoto(null);
    setScanProgress({ current: 0, total: 0, currentFile: '', skipped: 0 });
    await clearSavedPhotos();
  };

  const ambiguousPhotos = photos.filter((p) => p.needsReview);

  const filteredPhotos =
    selectedCategory === 'All'
      ? photos
      : photos.filter((p) => p.category === selectedCategory);

  const getCategoryCount = (catId: SortCategory) =>
    photos.filter((p) => p.category === catId).length;

  const progressPercent =
    scanProgress.total > 0 ? Math.round((scanProgress.current / scanProgress.total) * 100) : 0;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 font-sans selection:bg-cyan-500/30 pb-[env(safe-area-inset-bottom)]">
      {/* Top Header */}
      <header className="sticky top-0 z-20 bg-zinc-950/85 backdrop-blur-md border-b border-zinc-800/80 px-4 py-3.5 pt-[calc(0.875rem+env(safe-area-inset-top))]">
        <div className="max-w-5xl mx-auto flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center text-cyan-400">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">Smart Gallery</h1>
              <p className="text-xs text-zinc-400 flex items-center gap-1.5">
                {isRestoring ? (
                  'Loading saved index...'
                ) : photos.length > 0 ? (
                  <>
                    <Database className="w-3 h-3 text-emerald-400" />
                    {photos.length} items saved locally
                  </>
                ) : vlmReady ? (
                  '100% Offline Local VLM Ready'
                ) : (
                  'Offline AI Vision & OCR Sorter'
                )}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {photos.length > 0 && !isScanning && (
              <button
                onClick={handleReset}
                className="px-3 py-2 rounded-xl text-xs font-medium bg-zinc-900 hover:bg-zinc-800 text-zinc-300 border border-zinc-800 flex items-center gap-1.5 transition cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Clear DB
              </button>
            )}

            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={isScanning}
              className="px-4 py-2 rounded-xl text-xs font-semibold bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-zinc-950 flex items-center gap-1.5 transition cursor-pointer"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              {photos.length > 0 ? 'Scan More' : 'Select Folder / Photos'}
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              multiple
              onChange={handleFilesSelected}
              className="hidden"
            />
          </div>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-4 py-6 space-y-6">
        {/* One-Time Local On-Device VLM Download Card (Native Android only) */}
        {Capacitor.isNativePlatform() && vlmReady === false && (
          <section className="rounded-2xl bg-cyan-500/10 border border-cyan-500/30 p-4 space-y-3">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="flex items-start gap-3">
                <Cpu className="w-5 h-5 text-cyan-400 shrink-0 mt-0.5" />
                <div>
                  <p className="text-sm font-medium text-cyan-100">
                    One-Time Setup: Download On-Device Vision-Language Model
                  </p>
                  <p className="text-xs text-cyan-200/75">
                    Downloads the local Gemma-3n multimodal bundle (~1.5 GB) once to your phone so image scanning works 100% offline with zero internet.
                  </p>
                </div>
              </div>

              <button
                onClick={handleDownloadVlm}
                disabled={isDownloadingVlm}
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-cyan-400 hover:bg-cyan-300 disabled:opacity-60 text-zinc-950 shrink-0 flex items-center gap-1.5 transition cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {isDownloadingVlm ? `Downloading ${vlmDownloadPercent}%...` : 'Download Local VLM'}
              </button>
            </div>

            {isDownloadingVlm && (
              <div className="w-full h-2 bg-zinc-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-linear-to-r from-cyan-400 to-emerald-400 transition-all duration-150"
                  style={{ width: `${vlmDownloadPercent}%` }}
                />
              </div>
            )}

            {vlmError && (
              <p className="text-xs text-rose-400">
                {vlmError}
              </p>
            )}
          </section>
        )}

        {/* Live Scanner Progress Card */}
        {(isScanning || scanProgress.total > 0 || scanProgress.skipped > 0) && (
          <section className="rounded-2xl bg-zinc-900/90 border border-zinc-800 p-4 space-y-3">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-cyan-400 flex items-center gap-1.5">
                {isScanning ? (
                  <>
                    <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
                    {engineStatus || (vlmReady ? 'Local On-Device VLM inspecting...' : 'AI Vision & OCR analyzing...')}
                  </>
                ) : (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    <span className="text-emerald-400">
                      {scanProgress.total > 0
                        ? 'AI Scan Complete & Saved to Local Memory'
                        : `All ${scanProgress.skipped} selected images were already sorted`}
                    </span>
                  </>
                )}
              </span>
              {scanProgress.total > 0 && (
                <span className="font-mono text-zinc-400">
                  {scanProgress.current} / {scanProgress.total} ({progressPercent}%)
                </span>
              )}
            </div>

            {scanProgress.total > 0 && (
              <div className="w-full h-2 bg-zinc-800 rounded-full overflow-hidden">
                <div
                  className="h-full bg-linear-to-r from-cyan-500 to-emerald-400 transition-all duration-150"
                  style={{ width: `${progressPercent}%` }}
                />
              </div>
            )}

            {isScanning && scanProgress.currentFile && (
              <p className="text-[11px] font-mono text-zinc-500 truncate">
                Inspecting: {scanProgress.currentFile}
              </p>
            )}
          </section>
        )}

        {/* "Needs Your Input" Banner */}
        {!isScanning && ambiguousPhotos.length > 0 && (
          <section className="rounded-2xl bg-amber-500/10 border border-amber-500/30 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-start gap-3">
              <AlertCircle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
              <div>
                <p className="text-sm font-medium text-amber-200">
                  {ambiguousPhotos.length} {ambiguousPhotos.length === 1 ? 'image needs' : 'images need'} your quick decision
                </p>
                <p className="text-xs text-amber-300/75">
                  The AI found multiple possible categories or low visual confidence. Tell it where to keep them.
                </p>
              </div>
            </div>
            <button
              onClick={() => setReviewPhoto(ambiguousPhotos[0])}
              className="px-4 py-2 rounded-xl text-xs font-semibold bg-amber-400 hover:bg-amber-300 text-zinc-950 shrink-0 transition cursor-pointer"
            >
              Ask Me Where to Put Them ({ambiguousPhotos.length})
            </button>
          </section>
        )}

        {/* Category Folder Grid */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Categories
            </h2>
            {selectedCategory !== 'All' && (
              <button
                onClick={() => setSelectedCategory('All')}
                className="text-xs text-cyan-400 hover:underline cursor-pointer"
              >
                Show All ({photos.length})
              </button>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {CATEGORIES.map((cat) => {
              const count = getCategoryCount(cat.id);
              const isSelected = selectedCategory === cat.id;

              return (
                <button
                  key={cat.id}
                  onClick={() => setSelectedCategory(isSelected ? 'All' : cat.id)}
                  className={`p-3.5 rounded-2xl border text-left transition flex flex-col justify-between gap-3 cursor-pointer ${
                    isSelected
                      ? 'bg-zinc-800/90 border-cyan-500/60 ring-1 ring-cyan-500/40'
                      : 'bg-zinc-900/60 border-zinc-800/80 hover:bg-zinc-900 hover:border-zinc-700'
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <div className={`p-2 rounded-xl border ${cat.accent}`}>{cat.icon}</div>
                    <span className="text-lg font-bold font-mono text-white">{count}</span>
                  </div>
                  <div>
                    <p className="text-sm font-medium text-zinc-100">{cat.label}</p>
                    <p className="text-[11px] text-zinc-500">
                      {count === 1 ? '1 item' : `${count} items`}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>
        </section>

        {/* Photo Grid or Empty State */}
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              {selectedCategory === 'All' ? 'All Sorted Media' : `${selectedCategory} Folder`} (
              {filteredPhotos.length})
            </h2>
          </div>

          {photos.length === 0 && !isRestoring ? (
            <div
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-zinc-800 hover:border-cyan-500/50 rounded-3xl p-12 text-center space-y-3 cursor-pointer transition bg-zinc-900/30"
            >
              <div className="w-12 h-12 rounded-2xl bg-zinc-900 border border-zinc-800 mx-auto flex items-center justify-center text-cyan-400">
                <FolderOpen className="w-6 h-6" />
              </div>
              <div className="space-y-1">
                <p className="text-sm font-medium text-zinc-200">
                  Tap here to select screenshots or photos to sort with AI
                </p>
                <p className="text-xs text-zinc-500 max-w-md mx-auto">
                  Everything is saved locally on your device—closing or refreshing will remember your sorted folders.
                </p>
              </div>
            </div>
          ) : filteredPhotos.length === 0 ? (
            <div className="rounded-2xl bg-zinc-900/40 border border-zinc-800/70 p-8 text-center text-xs text-zinc-500">
              No images in <span className="text-zinc-300 font-medium">{selectedCategory}</span> yet.
            </div>
          ) : (
            <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-2.5">
              {filteredPhotos.map((photo) => (
                <div
                  key={photo.id}
                  onClick={() => setActivePhoto(photo)}
                  className="group relative aspect-square rounded-xl overflow-hidden bg-zinc-900 border border-zinc-800 cursor-pointer"
                >
                  <img
                    src={photo.url}
                    alt={photo.name}
                    loading="lazy"
                    className="w-full h-full object-cover group-hover:scale-105 transition duration-200"
                  />
                  {photo.needsReview && (
                    <span
                      title="Needs your confirmation"
                      className="absolute top-2 right-2 w-2.5 h-2.5 rounded-full bg-amber-400 ring-2 ring-black"
                    />
                  )}
                  <div className="absolute inset-x-0 bottom-0 bg-linear-to-t from-black/85 via-black/40 to-transparent p-2">
                    <span className="inline-block px-1.5 py-0.5 rounded text-[10px] font-medium bg-zinc-900/90 text-cyan-300 border border-zinc-700/80">
                      {photo.category}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </main>

      {/* "Ask Me Where to Put It" Decision Modal */}
      {reviewPhoto && (
        <div
          onClick={() => setReviewPhoto(null)}
          className="fixed inset-0 z-50 bg-black/90 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-w-md w-full bg-zinc-900 border border-amber-500/40 rounded-3xl overflow-hidden shadow-2xl"
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-800 bg-amber-500/10">
              <div className="flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-amber-400" />
                <p className="text-xs font-semibold text-amber-200">
                  Where should I keep this image? ({ambiguousPhotos.length} left)
                </p>
              </div>
              <button
                onClick={() => setReviewPhoto(null)}
                className="p-1.5 rounded-lg bg-zinc-800 text-zinc-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="bg-black flex items-center justify-center max-h-[45vh] overflow-hidden">
              <img
                src={reviewPhoto.url}
                alt={reviewPhoto.name}
                className="max-h-[45vh] w-auto object-contain"
              />
            </div>

            <div className="p-4 space-y-3">
              <p className="text-xs text-zinc-400">
                Top AI guesses:{' '}
                {reviewPhoto.topCandidates.map((c, idx) => (
                  <span key={c.category} className="text-zinc-200 font-medium">
                    {c.category} ({Math.round(c.score * 100)}%)
                    {idx === 0 && reviewPhoto.topCandidates.length > 1 ? ' vs ' : ''}
                  </span>
                ))}
              </p>

              <div className="grid grid-cols-2 gap-2">
                {CATEGORIES.map((cat) => (
                  <button
                    key={cat.id}
                    onClick={() => handleAssignCategory(reviewPhoto.id, cat.id)}
                    className="px-3 py-2 rounded-xl text-xs font-medium bg-zinc-800 hover:bg-cyan-500 hover:text-zinc-950 text-zinc-200 border border-zinc-700 flex items-center gap-2 transition cursor-pointer"
                  >
                    {cat.icon}
                    {cat.label}
                  </button>
                ))}
              </div>

              <button
                onClick={() => handleDeletePhoto(reviewPhoto.id)}
                className="w-full py-2 rounded-xl text-xs font-semibold bg-rose-500/15 hover:bg-rose-500 text-rose-400 hover:text-white border border-rose-500/30 flex items-center justify-center gap-1.5 transition cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Delete Image Instead
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Full-Screen Preview & Quick Delete Modal */}
      {activePhoto && (
        <div
          onClick={() => setActivePhoto(null)}
          className="fixed inset-0 z-50 bg-black/90 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="max-w-lg w-full bg-zinc-900 border border-zinc-800 rounded-3xl overflow-hidden shadow-2xl"
          >
            <div className="flex items-center justify-between px-4 py-3 border-b border-zinc-800">
              <div className="truncate pr-3">
                <p className="text-xs font-medium text-white truncate">{activePhoto.name}</p>
                <p className="text-[11px] text-cyan-400">
                  Category: {activePhoto.category} ({Math.round(activePhoto.confidence * 100)}% match)
                </p>
              </div>
              <button
                onClick={() => setActivePhoto(null)}
                className="p-1.5 rounded-lg bg-zinc-800 text-zinc-400 hover:text-white"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="bg-black flex items-center justify-center max-h-[60vh] overflow-hidden">
              <img
                src={activePhoto.url}
                alt={activePhoto.name}
                className="max-h-[60vh] w-auto object-contain"
              />
            </div>

            {activePhoto.extractedText && (
              <div className="px-4 py-2 bg-zinc-950/70 border-t border-zinc-800 text-[11px] font-mono text-zinc-400 truncate">
                OCR: {activePhoto.extractedText}
              </div>
            )}

            <div className="p-4 flex items-center justify-between gap-3 bg-zinc-900">
              <span className="text-[11px] text-zinc-500">
                Shopping link extractor coming in Phase 2
              </span>
              <button
                onClick={() => handleDeletePhoto(activePhoto.id)}
                className="px-4 py-2 rounded-xl text-xs font-semibold bg-rose-500/15 hover:bg-rose-500 text-rose-400 hover:text-white border border-rose-500/30 flex items-center gap-1.5 transition cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                Delete Image
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;