import * as faceapi from "@vladmandic/face-api";
import type { FaceTracker } from "./tracker";

export type EngineId = "ssd" | "tiny";

interface EngineInfo {
  id: EngineId;
  name: string;
  tag: string;
  description: string;
}

export const ENGINES: EngineInfo[] = [
  {
    id: "ssd",
    name: "SSD MobileNet v1",
    tag: "Paling akurat",
    description:
      "Detektor CNN satu tahap dengan 5 lapisan prediksi pada skala berbeda. Paling stabil untuk foto kelompok, wajah miring, dan kamera.",
  },
  {
    id: "tiny",
    name: "Tiny Face Detector",
    tag: "Tercepat",
    description:
      "CNN MobileNet ringan (~190 KB). Hampir seakurat SSD untuk wajah besar, jauh lebih hemat daya untuk kamera real-time.",
  },
];

interface FaceBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Point {
  x: number;
  y: number;
}

export interface FaceResult {
  box: FaceBox;
  score: number;
  landmarks?: Point[];
  /** Descriptor 128-D untuk pengenalan wajah (hanya bila `recognize` aktif). */
  descriptor?: number[];
}

export interface DetectionSettings {
  engine: EngineId;
  scoreThreshold: number;
  inputSize: number;
  maxFaces: number;
  multiScale: boolean;
  landmarks: boolean;
  recognize: boolean;
}

interface DetectionReport {
  faces: FaceResult[];
  elapsedMs: number;
  passes: number;
}

export const DEFAULT_SETTINGS: DetectionSettings = {
  engine: "ssd",
  scoreThreshold: 0.45,
  inputSize: 512,
  maxFaces: 32,
  multiScale: true,
  landmarks: true,
  recognize: true,
};

type NetInput = HTMLCanvasElement | HTMLImageElement | HTMLVideoElement;
/** Sumber yang bisa dipotong untuk descriptor: foto atau frame kamera. */
type FrameSource = HTMLImageElement | HTMLVideoElement;

const MODEL_URL = `${import.meta.env.BASE_URL}models`;

/** Bagian API TensorFlow.js yang dipakai, karena deklarasi tipe paket tidak lengkap. */
interface TfRuntime {
  setBackend(name: string): Promise<boolean>;
  getBackend(): string;
  ready(): Promise<void>;
}

const tfRuntime = faceapi.tf as unknown as TfRuntime;

let initPromise: Promise<string> | null = null;

/** Backend TensorFlow.js disiapkan sekali; bobot net dimuat terpisah di bawah. */
export function initEngine(): Promise<string> {
  if (!initPromise) {
    initPromise = (async () => {
      try {
        await tfRuntime.setBackend("webgl");
      } catch {
        /* fallback ke backend default (wasm/cpu) */
      }
      await tfRuntime.ready();
      return tfRuntime.getBackend() ?? "cpu";
    })();
    initPromise.catch(() => {
      initPromise = null;
    });
  }
  return initPromise;
}

type NetKey = "ssd" | "tiny" | "landmark" | "recognition";
export type ModelId = NetKey;

/** Label dan ukuran berkas tiap bobot (dipakai status unduhan di UI). */
export const MODEL_INFO: Record<ModelId, { label: string; bytes: number }> = {
  ssd: { label: "detektor SSD", bytes: 5_616_957 },
  tiny: { label: "detektor Tiny", bytes: 193_321 },
  landmark: { label: "landmark", bytes: 356_840 },
  recognition: { label: "pengenalan wajah", bytes: 6_444_032 },
};

type ModelLoadListener = (id: ModelId, state: "loading" | "ready") => void;
const loadListeners = new Set<ModelLoadListener>();

/** Ikuti pemuatan bobot supaya UI bisa menampilkan status unduhan. */
export function subscribeModelLoad(listener: ModelLoadListener): () => void {
  loadListeners.add(listener);
  return () => {
    loadListeners.delete(listener);
  };
}

function notifyModelLoad(id: ModelId, state: "loading" | "ready") {
  for (const listener of loadListeners) listener(id, state);
}

/** Bobot yang sudah diminta; janji dipakai ulang agar tidak diunduh dua kali. */
const netLoads: Partial<Record<NetKey, Promise<void>>> = {};

function loadNet(key: NetKey): Promise<void> {
  const existing = netLoads[key];
  if (existing) return existing;
  let promise: Promise<void>;
  switch (key) {
    case "ssd":
      promise = faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
      break;
    case "tiny":
      promise = faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
      break;
    case "landmark":
      promise = faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
      break;
    case "recognition":
      promise = faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);
      break;
  }
  netLoads[key] = promise;
  notifyModelLoad(key, "loading");
  const settle = () => notifyModelLoad(key, "ready");
  promise.then(settle, settle);
  promise.catch(() => {
    delete netLoads[key];
  });
  return promise;
}

/** Detektor untuk mesin yang dipilih saja — bukan keduanya. */
export function ensureDetector(engine: EngineId): Promise<void> {
  return initEngine().then(() => loadNet(engine === "tiny" ? "tiny" : "ssd"));
}

/** Landmark 68 titik; dibutuhkan juga oleh descriptor. */
function ensureLandmarks(): Promise<void> {
  return initEngine().then(() => loadNet("landmark"));
}

/** Net pengenalan (±6,4 MB) plus landmark yang menjadi masukannya. */
function ensureRecognition(): Promise<void> {
  return initEngine().then(async () => {
    await loadNet("landmark");
    await loadNet("recognition");
  });
}

/** Muat hanya bobot yang benar-benar dipakai pengaturan ini. */
async function ensureModels(settings: DetectionSettings): Promise<void> {
  await ensureDetector(settings.engine);
  if (settings.recognize) await ensureRecognition();
  else if (settings.landmarks) await ensureLandmarks();
}

function buildOptions(settings: DetectionSettings) {
  if (settings.engine === "tiny") {
    return new faceapi.TinyFaceDetectorOptions({
      inputSize: settings.inputSize,
      scoreThreshold: settings.scoreThreshold,
    });
  }
  // SSD MobileNet v1 memakai input tetap 416x416; akurasi wajah kecil
  // ditingkatkan lewat pemindaian ubin, bukan lewat inputSize.
  return new faceapi.SsdMobilenetv1Options({
    minConfidence: settings.scoreThreshold,
    maxResults: Math.max(settings.maxFaces * 2, 50),
  });
}

/** Deteksi pada satu sumber; koordinat mengikuti sumber tersebut. */
async function detectIn(
  source: NetInput,
  settings: DetectionSettings,
): Promise<FaceResult[]> {
  await ensureModels(settings);
  const options = buildOptions(settings);

  if (settings.recognize) {
    // Descriptor butuh landmark, jadi permintaan pengenalan sekaligus menghitung landmark.
    const results = await faceapi
      .detectAllFaces(source, options)
      .withFaceLandmarks()
      .withFaceDescriptors();
    return results.map((r) => ({
      box: {
        x: r.detection.box.x,
        y: r.detection.box.y,
        width: r.detection.box.width,
        height: r.detection.box.height,
      },
      score: r.detection.score,
      landmarks: r.landmarks.positions.map((p) => ({ x: p.x, y: p.y })),
      descriptor: Array.from(r.descriptor),
    }));
  }

  if (settings.landmarks) {
    const results = await faceapi
      .detectAllFaces(source, options)
      .withFaceLandmarks();
    return results.map((r) => ({
      box: {
        x: r.detection.box.x,
        y: r.detection.box.y,
        width: r.detection.box.width,
        height: r.detection.box.height,
      },
      score: r.detection.score,
      landmarks: r.landmarks.positions.map((p) => ({ x: p.x, y: p.y })),
    }));
  }

  const detections = await faceapi.detectAllFaces(source, options);
  return detections.map((d) => ({
    box: { x: d.box.x, y: d.box.y, width: d.box.width, height: d.box.height },
    score: d.score,
  }));
}

interface View {
  x: number;
  y: number;
  w: number;
  h: number;
  scale: number;
}

/**
 * Ukuran input jaringan SSD MobileNet. Setiap lintasan akhirnya di-resize ke
 * ukuran ini, jadi yang menentukan jangkauan wajah kecil adalah luas daerah
 * asal per lintasan, bukan ukuran kanvas.
 */
const SSD_INPUT = 416;
/** Lintasan utuh cukup digambar 2x input; lebih besar dari ini hanya memboroskan resampling. */
const BASE_MAX_SIZE = 2 * SSD_INPUT;
/**
 * Ubin 1128 px pada skala 1:1 menyisakan downscale 1128/416 = 2,7x, sama dengan
 * konfigurasi lama (900 px diperbesar 1,25x), tetapi menutupi 1,57x luas lebih
 * banyak sehingga jumlah lintasan turun tanpa mengurangi jangkauan wajah kecil.
 */
const TILE_SIZE = 1128;
const MAX_VIEWS = 24;

/** Sebar titik awal ubin secara merata agar tidak ada ubin sisa yang cuma menggeser sedikit. */
function spreadStarts(total: number, tile: number): number[] {
  if (total <= tile) return [0];
  const count = Math.ceil(total / tile);
  const span = total - tile;
  return Array.from({ length: count }, (_, index) =>
    Math.round((span * index) / (count - 1)),
  );
}

/**
 * Susun daftar "pandangan": satu pemindaian utuh pada resolusi input jaringan,
 * lalu ubin persegi untuk foto yang lebih besar dari satu ubin. Foto yang sudah
 * muat dalam satu ubin tidak perlu ubin tambahan karena jangkauan wajahnya sama.
 */
function planViews(w: number, h: number, settings: DetectionSettings): View[] {
  const maxDim = Math.max(w, h);
  const baseScale = Math.min(1, BASE_MAX_SIZE / maxDim);
  const views: View[] = [{ x: 0, y: 0, w, h, scale: baseScale }];

  if (!settings.multiScale) return views;

  // Ubin harus persegi: jaringan menerima input 416x416 dan akan memampatkan
  // daerah non-persegi, sehingga wajah pada ubin lonjong jadi terdistorsi.
  const tile = Math.min(TILE_SIZE, w, h);
  if (tile < BASE_MAX_SIZE) return views;

  for (const y of spreadStarts(h, tile)) {
    for (const x of spreadStarts(w, tile)) {
      if (views.length >= MAX_VIEWS) return views;
      views.push({
        x,
        y,
        w: Math.min(tile, w - x),
        h: Math.min(tile, h - y),
        scale: 1,
      });
    }
  }
  return views;
}

/** Satu kanvas dipakai ulang untuk semua lintasan agar tidak alokasi 24 kanvas besar. */
let workCanvas: HTMLCanvasElement | null = null;

/** Kembalikan kotak & landmark satu wajah dari koordinat pandangan ke koordinat foto asli. */
function projectFace(face: FaceResult, view: View): FaceResult {
  return {
    score: face.score,
    box: {
      x: view.x + face.box.x / view.scale,
      y: view.y + face.box.y / view.scale,
      width: face.box.width / view.scale,
      height: face.box.height / view.scale,
    },
    landmarks: face.landmarks?.map((point) => ({
      x: view.x + point.x / view.scale,
      y: view.y + point.y / view.scale,
    })),
    descriptor: face.descriptor,
  };
}

export function iou(a: FaceBox, b: FaceBox): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter <= 0) return 0;
  const union = a.width * a.height + b.width * b.height - inter;
  return union > 0 ? inter / union : 0;
}

/** Gabungkan deteksi dari semua pandangan dan buang kotak yang bertumpuk. */
function mergeDetections(
  faces: FaceResult[],
  threshold = 0.35,
): FaceResult[] {
  const sorted = [...faces].sort((a, b) => b.score - a.score);
  const kept: FaceResult[] = [];
  for (const face of sorted) {
    if (face.box.width <= 0 || face.box.height <= 0) continue;
    const duplicate = kept.some((k) => iou(k.box, face.box) > threshold);
    if (!duplicate) kept.push(face);
  }
  return kept;
}

/**
 * Margin di sekitar kotak wajah saat mengambil potongan resolusi asli. Sedikit
 * longgar agar rahang tidak terpotong, tetapi tetap ketat: landmark net dilatih
 * pada wajah yang memenuhi bingkai, jadi margin besar justru menggeser landmark.
 */
const REFINE_MARGIN = 0.06;
/** Potongan di bawah ukuran ini tidak menambah detail, jadi descriptor lama dipakai. */
const REFINE_MIN_SIDE = 96;
/** Batas sisi potongan; jaringan pengenalan tetap menerima 150x150. */
const REFINE_MAX_SIDE = 512;
const ALIGNED_SIZE = 150;

function sourceSize(source: FrameSource) {
  return source instanceof HTMLVideoElement
    ? { width: source.videoWidth, height: source.videoHeight }
    : { width: source.naturalWidth, height: source.naturalHeight };
}

/** Kanvas kecil jadi input jaringan lewat elemen gambar, sama seperti input foto. */
function canvasToImage(canvas: HTMLCanvasElement): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Potongan wajah tidak dapat dibaca."));
    img.src = canvas.toDataURL("image/png");
  });
}

/**
 * Descriptor dari potongan 1:1 gambar asli untuk beberapa wajah sekaligus. Pada
 * pandangan yang diperkecil wajah hanya tersisa beberapa puluh piksel saat
 * landmark & descriptor dihitung; potongan asli mengembalikan detail yang hilang
 * tanpa perlu deteksi ulang. Landmark dan descriptor dikirim sebagai batch karena
 * jaringan jauh lebih murah begitu satu panggilan memuat beberapa wajah. Entri
 * yang gagal (potongan terlalu kecil / tanpa landmark) bernilai null.
 */
async function descriptorsFromCrops(
  image: FrameSource,
  boxes: FaceBox[],
): Promise<(number[] | null)[]> {
  const results: (number[] | null)[] = boxes.map(() => null);
  const { width, height } = sourceSize(image);
  if (!width || !height) return results;
  // Net pengenalan mungkin belum dimuat bila deteksi kotak tidak memintanya.
  await ensureRecognition();

  /** Potongan yang siap dihitung, beserta indeks kotak asalnya. */
  const crops: HTMLImageElement[] = [];
  const cropBoxes: number[] = [];
  for (let index = 0; index < boxes.length; index++) {
    const box = boxes[index];
    const wanted = Math.max(box.width, box.height) * (1 + REFINE_MARGIN * 2);
    const side = Math.min(REFINE_MAX_SIDE, wanted, width, height);
    if (side < REFINE_MIN_SIDE) continue;
    const left = Math.max(0, Math.min(width - side, box.x + box.width / 2 - side / 2));
    const top = Math.max(0, Math.min(height - side, box.y + box.height / 2 - side / 2));
    // Kanvas baru per potongan: kanvas bersama bisa tertimpa oleh panggilan lain.
    const crop = document.createElement("canvas");
    crop.width = Math.round(side);
    crop.height = Math.round(side);
    const ctx = crop.getContext("2d");
    if (!ctx) continue;
    ctx.drawImage(image, left, top, side, side, 0, 0, crop.width, crop.height);
    crops.push(await canvasToImage(crop));
    cropBoxes.push(index);
  }
  if (!crops.length) return results;

  const detected = await faceapi.nets.faceLandmark68Net.detectLandmarks(crops);
  const landmarkList = Array.isArray(detected) ? detected : [detected];

  const alignedCanvases: HTMLCanvasElement[] = [];
  const alignedBoxes: number[] = [];
  landmarkList.forEach((landmarks, index) => {
    const crop = crops[index];
    if (!landmarks || !crop) return;
    const aligned = landmarks.align(null, { useDlibAlignment: true });
    const out = document.createElement("canvas");
    out.width = ALIGNED_SIZE;
    out.height = ALIGNED_SIZE;
    const ctx = out.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(
      crop,
      aligned.x,
      aligned.y,
      aligned.width,
      aligned.height,
      0,
      0,
      ALIGNED_SIZE,
      ALIGNED_SIZE,
    );
    alignedCanvases.push(out);
    alignedBoxes.push(cropBoxes[index]);
  });
  if (!alignedCanvases.length) return results;

  const alignedImages = await Promise.all(alignedCanvases.map(canvasToImage));
  const computed = await faceapi.computeFaceDescriptor(alignedImages);
  const descriptorList = Array.isArray(computed) ? computed : [computed];
  descriptorList.forEach((descriptor, index) => {
    const target = alignedBoxes[index];
    if (descriptor === undefined || target === undefined) return;
    results[target] = Array.from(descriptor as Float32Array);
  });
  return results;
}

/**
 * Hitung ulang descriptor wajah yang ditemukan pada pandangan diperkecil; wajah
 * dari ubin 1:1 sudah memakai piksel asli sehingga dilewati. Bila gagal, wajah
 * tetap memakai descriptor semula.
 */
async function refineDescriptors(
  image: HTMLImageElement,
  faces: FaceResult[],
  downscaled: WeakSet<FaceResult>,
): Promise<FaceResult[]> {
  const targets = faces.filter((face) => downscaled.has(face) && face.descriptor);
  if (!targets.length) return faces;

  let descriptors: (number[] | null)[];
  try {
    descriptors = await descriptorsFromCrops(
      image,
      targets.map((face) => face.box),
    );
  } catch {
    return faces;
  }
  const improved = new Map<FaceResult, number[]>();
  targets.forEach((face, index) => {
    const descriptor = descriptors[index];
    if (descriptor) improved.set(face, descriptor);
  });
  if (!improved.size) return faces;
  return faces.map((face) => {
    const descriptor = improved.get(face);
    return descriptor ? { ...face, descriptor } : face;
  });
}

/** Deteksi wajah pada gambar diam, termasuk pemindaian multi-tile. */
export async function detectOnImage(
  image: HTMLImageElement,
  settings: DetectionSettings,
  onProgress?: (done: number, total: number) => void,
): Promise<DetectionReport> {
  const startedAt = performance.now();
  const w = image.naturalWidth;
  const h = image.naturalHeight;
  const views = planViews(w, h, settings);
  const collected: FaceResult[] = [];
  /** Wajah dari pandangan yang diperkecil: descriptornya perlu dihitung ulang. */
  const downscaled = new WeakSet<FaceResult>();

  workCanvas ??= document.createElement("canvas");
  const canvas = workCanvas;

  for (let i = 0; i < views.length; i++) {
    const view = views[i];
    onProgress?.(i + 1, views.length);

    canvas.width = Math.max(1, Math.round(view.w * view.scale));
    canvas.height = Math.max(1, Math.round(view.h * view.scale));
    const ctx = canvas.getContext("2d");
    if (!ctx) continue;
    ctx.drawImage(
      image,
      view.x,
      view.y,
      view.w,
      view.h,
      0,
      0,
      canvas.width,
      canvas.height,
    );

    const found = await detectIn(canvas, settings);
    for (const face of found) {
      const projected = projectFace(face, view);
      collected.push(projected);
      if (view.scale < 1) downscaled.add(projected);
    }
  }

  let faces = mergeDetections(collected).slice(0, settings.maxFaces);
  if (settings.recognize) faces = await refineDescriptors(image, faces, downscaled);
  return { faces, elapsedMs: performance.now() - startedAt, passes: views.length };
}

/**
 * Deteksi satu frame kamera (tanpa multi-tile agar tetap real-time). Kotak
 * dicocokkan dengan frame sebelumnya lewat `tracker`, jadi landmark/descriptor
 * hanya dihitung untuk wajah baru atau tiap ±1,5 detik — bukan tiap frame — dan
 * identitas yang tampil tidak berubah-ubah antar-frame.
 */
export async function detectOnVideo(
  video: HTMLVideoElement,
  settings: DetectionSettings,
  tracker: FaceTracker,
  now = performance.now(),
): Promise<DetectionReport> {
  const startedAt = performance.now();
  const boxes = await detectIn(video, { ...settings, recognize: false });
  const tracked = tracker.update(boxes, now);

  if (settings.recognize && tracked.pending.length) {
    try {
      const descriptors = await descriptorsFromCrops(
        video,
        tracked.pending.map((face) => face.box),
      );
      tracked.pending.forEach((face, index) => {
        tracker.applyDescriptor(face, descriptors[index], now);
      });
    } catch {
      /* kotak tetap tampil; descriptor dicoba lagi pada frame berikutnya */
    }
  }

  const faces = settings.recognize
    ? tracked.faces
    : tracked.faces.map((face) => ({ box: face.box, score: face.score, landmarks: face.landmarks }));

  return {
    faces: faces.slice(0, settings.maxFaces),
    elapsedMs: performance.now() - startedAt,
    passes: 1,
  };
}
