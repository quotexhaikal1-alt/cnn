import * as faceapi from "@vladmandic/face-api";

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

const MODEL_URL = `${import.meta.env.BASE_URL}models`;

/** Bagian API TensorFlow.js yang dipakai, karena deklarasi tipe paket tidak lengkap. */
interface TfRuntime {
  setBackend(name: string): Promise<boolean>;
  getBackend(): string;
  ready(): Promise<void>;
}

const tfRuntime = faceapi.tf as unknown as TfRuntime;

let initPromise: Promise<string> | null = null;

/** Muat bobot model sekali saja, lalu kembalikan nama backend TensorFlow.js. */
export function initEngine(): Promise<string> {
  if (!initPromise) {
    initPromise = (async () => {
      try {
        await tfRuntime.setBackend("webgl");
      } catch {
        /* fallback ke backend default (wasm/cpu) */
      }
      await tfRuntime.ready();

      await faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URL);
      await faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL);
      await faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL);
      await faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL);

      return tfRuntime.getBackend() ?? "cpu";
    })();
    initPromise.catch(() => {
      initPromise = null;
    });
  }
  return initPromise;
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

function iou(a: FaceBox, b: FaceBox): number {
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
    for (const face of found) collected.push(projectFace(face, view));
  }

  const faces = mergeDetections(collected).slice(0, settings.maxFaces);
  return { faces, elapsedMs: performance.now() - startedAt, passes: views.length };
}

/** Deteksi satu frame kamera (tanpa multi-tile agar tetap real-time). */
export async function detectOnVideo(
  video: HTMLVideoElement,
  settings: DetectionSettings,
): Promise<DetectionReport> {
  const startedAt = performance.now();
  const found = await detectIn(video, settings);
  return {
    faces: found.slice(0, settings.maxFaces),
    elapsedMs: performance.now() - startedAt,
    passes: 1,
  };
}
