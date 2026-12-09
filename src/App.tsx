import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  DEFAULT_SETTINGS,
  MODEL_INFO,
  detectOnImage,
  detectOnVideo,
  ensureDetector,
  initEngine,
  subscribeModelLoad,
  type DetectionSettings,
  type FaceResult,
  type ModelId,
} from "./lib/faceEngine";
import { drawDetections } from "./lib/draw";
import { FaceTracker } from "./lib/tracker";
import { Controls } from "./components/Controls";
import { FaceGallery } from "./components/FaceGallery";
import { People } from "./components/People";
import { ToggleRow } from "./components/Switch";
import {
  exportPeople,
  identify,
  loadPeople,
  mergePeople,
  nearestPerson,
  parsePeopleFile,
  savePeople,
  type Match,
  type Person,
} from "./lib/people";

type Mode = "image" | "camera" | "batch";

interface EngineState {
  status: "loading" | "ready" | "error";
  backend?: string;
  message?: string;
}

const STATUS_LABEL: Record<EngineState["status"], string> = {
  loading: "memuat model…",
  ready: "siap",
  error: "gagal",
};

interface BatchItem {
  id: string;
  name: string;
  url: string;
  status: "queued" | "running" | "done" | "error";
  faces: FaceResult[];
  elapsedMs: number;
  passes: number;
  error?: string;
}

let batchSequence = 0;

function nextBatchId() {
  return `batch-${Date.now()}-${batchSequence++}`;
}

function loadImageElement(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Gambar tidak dapat dibaca."));
    img.src = url;
  });
}

function saveCanvasAsPng(canvas: HTMLCanvasElement, filename: string) {
  canvas.toBlob((blob) => {
    if (!blob) return;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  }, "image/png");
}

/** Jeda antar unduhan agar peramban tidak memblokir berkas beruntun. */
const pause = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

function batchRowStatus(item: BatchItem): string {
  if (item.status === "queued") return "Menunggu";
  if (item.status === "running") return "Memproses…";
  if (item.status === "error") return item.error ?? "Gagal diproses";
  return `${Math.round(item.elapsedMs)} ms · ${item.passes} lintasan`;
}

export default function App() {
  const [settings, setSettings] = useState<DetectionSettings>(DEFAULT_SETTINGS);
  const [mode, setMode] = useState<Mode>("image");
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");
  const [natural, setNatural] = useState({ w: 0, h: 0 });
  const [faces, setFaces] = useState<FaceResult[]>([]);
  const [report, setReport] = useState<{ elapsedMs: number; passes: number } | null>(null);
  const [thumbs, setThumbs] = useState<string[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [engine, setEngine] = useState<EngineState>({ status: "loading" });
  const [display, setDisplay] = useState({ boxes: true, labels: true, points: true });
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [batch, setBatch] = useState<BatchItem[]>([]);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchSaving, setBatchSaving] = useState(false);
  const [batchProgress, setBatchProgress] = useState<{
    index: number;
    total: number;
    label: string;
    pass: number;
    passes: number;
  } | null>(null);
  const [people, setPeople] = useState<Person[]>(() => loadPeople());
  const [personName, setPersonName] = useState("");
  const [similarity, setSimilarity] = useState(0.6);
  const [peopleNotice, setPeopleNotice] = useState<string | null>(null);
  // Bobot yang sedang diunduh; UI menampilkan status ini agar tidak terasa beku.
  const [loadingModels, setLoadingModels] = useState<
    { id: ModelId; since: number }[]
  >([]);
  const [nowMs, setNowMs] = useState(() => Date.now());

  const fileInputRef = useRef<HTMLInputElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const mediaWrapRef = useRef<HTMLDivElement>(null);
  const urlRef = useRef<string | null>(null);
  const runIdRef = useRef(0);
  const engineReadyRef = useRef(false);
  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const batchRef = useRef(batch);
  batchRef.current = batch;
  const batchBusyRef = useRef(false);

  const patchSettings = useCallback((patch: Partial<DetectionSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const clearResults = useCallback(() => {
    setFaces([]);
    setThumbs([]);
    setReport(null);
    setSelected(null);
    setProgress(null);
    setError(null);
  }, []);

  const toggleDisplay = useCallback((key: keyof typeof display) => {
    setDisplay((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  useEffect(() => {
    savePeople(people);
  }, [people]);

  const labelsFor = useCallback(
    (detections: FaceResult[], known?: (Match | null)[]) => {
      const recognize = settings.recognize && people.length > 0;
      return detections.map((face, index) => {
        const label: { title: string; caption?: string } = {
          title: `#${index + 1}  ${Math.round(face.score * 100)}%`,
        };
        if (!recognize) return label;
        const match = known
          ? (known[index] ?? null)
          : identify(face.descriptor, people, 1 - similarity);
        if (match) {
          label.caption = `${match.person.name} · ${Math.round(match.similarity * 100)}%`;
        }
        return label;
      });
    },
    [people, settings.recognize, similarity],
  );

  // Kandidat terdekat tidak bergantung pada ambang, jadi pemindaian 200 orang
  // hanya diulang saat wajah atau daftar orang berubah — bukan tiap geseran.
  const matches = useMemo(
    () =>
      settings.recognize && people.length
        ? faces.map((face) => nearestPerson(face.descriptor, people))
        : null,
    [faces, people, settings.recognize],
  );
  const identity = useMemo(
    () =>
      matches
        ? matches.map((match) =>
            match && match.distance <= 1 - similarity ? match : null,
          )
        : undefined,
    [matches, similarity],
  );

  /* ---------- muat model ---------- */
  useEffect(() => subscribeModelLoad((id, state) => {
    setLoadingModels((prev) => {
      if (state === "loading") {
        if (prev.some((model) => model.id === id)) return prev;
        return [...prev, { id, since: Date.now() }];
      }
      const next = prev.filter((model) => model.id !== id);
      return next.length === prev.length ? prev : next;
    });
  }), []);

  // Detak tiap 500 ms selama unduhan berjalan, supaya lama tunggu terlihat.
  useEffect(() => {
    if (!loadingModels.length) return;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(timer);
  }, [loadingModels.length]);

  useEffect(() => {
    let alive = true;
    // Hanya backend + detektor terpilih yang dimuat; landmark/pengenalan menyusul
    // saat deteksi benar-benar membutuhkannya.
    initEngine()
      .then(async (backend) => {
        await ensureDetector(settingsRef.current.engine);
        if (alive) setEngine({ status: "ready", backend });
      })
      .catch((err: unknown) => {
        if (!alive) return;
        setEngine({
          status: "error",
          message: err instanceof Error ? err.message : String(err),
        });
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    engineReadyRef.current = engine.status === "ready";
  }, [engine.status]);

  // Berganti mesin memuat detektornya saja (tiny ±0,19 MB / SSD ±5,4 MB).
  useEffect(() => {
    if (engine.status !== "ready") return;
    ensureDetector(settings.engine).catch(() => {
      /* kegagalan pemuatan dilaporkan saat deteksi dijalankan */
    });
  }, [engine.status, settings.engine]);

  useEffect(() => {
    return () => {
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
      for (const item of batchRef.current) URL.revokeObjectURL(item.url);
    };
  }, []);

  /* ---------- unggah berkas ---------- */
  const loadFile = useCallback((file: File) => {
    if (!file.type.startsWith("image/")) {
      setError("Berkas harus berupa gambar (JPG, PNG, WebP, atau GIF).");
      return;
    }
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    const url = URL.createObjectURL(file);
    urlRef.current = url;
    setImageUrl(url);
    setFileName(file.name);
    setNatural({ w: 0, h: 0 });
    clearResults();
    setMode("image");
  }, [clearResults]);

  const openPicker = useCallback(() => fileInputRef.current?.click(), []);

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) {
            event.preventDefault();
            loadFile(file);
          }
          break;
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [loadFile]);

  /* ---------- deteksi foto ---------- */
  const runDetection = useCallback(async () => {
    const img = imageRef.current;
    if (!img || !img.complete || !img.naturalWidth || !engineReadyRef.current) return;
    const runId = ++runIdRef.current;
    setBusy(true);
    setError(null);
    setProgress(null);
    try {
      const result = await detectOnImage(img, settings, (done, total) => {
        if (runId === runIdRef.current) setProgress({ done, total });
      });
      if (runId !== runIdRef.current) return;
      setFaces(result.faces);
      setReport({ elapsedMs: result.elapsedMs, passes: result.passes });
      setSelected(null);
    } catch (err) {
      if (runId === runIdRef.current) {
        setError(
          err instanceof Error ? err.message : "Deteksi gagal dijalankan.",
        );
      }
    } finally {
      if (runId === runIdRef.current) {
        setBusy(false);
        setProgress(null);
      }
    }
  }, [settings]);

  useEffect(() => {
    if (mode !== "image" || !imageUrl || engine.status !== "ready") return;
    const timer = window.setTimeout(() => {
      void runDetection();
    }, 280);
    return () => window.clearTimeout(timer);
  }, [imageUrl, mode, engine.status, runDetection, natural.w]);

  /* ---------- kamera ---------- */
  useEffect(() => {
    if (mode !== "camera") return;
    let cancelled = false;
    let raf = 0;
    let stream: MediaStream | null = null;
    let inFlight = false;
    let lastRun = 0;
    // Satu tracker per sesi kamera: descriptor dipakai ulang antar-frame.
    const tracker = new FaceTracker();

    const loop = () => {
      if (cancelled) return;
      raf = window.requestAnimationFrame(loop);
      const video = videoRef.current;
      if (!video || video.readyState < 2 || inFlight || !engineReadyRef.current) {
        return;
      }
      const now = performance.now();
      if (now - lastRun < 180) return;
      lastRun = now;
      inFlight = true;
      detectOnVideo(video, settingsRef.current, tracker, now)
        .then((result) => {
          if (cancelled) return;
          setFaces(result.faces);
          setReport({ elapsedMs: result.elapsedMs, passes: 1 });
        })
        .catch(() => {
          /* frame terlewat, lanjut ke frame berikutnya */
        })
        .finally(() => {
          inFlight = false;
        });
    };

    setCameraError(null);
    setFaces([]);
    const md = navigator.mediaDevices;
    if (!md?.getUserMedia) {
      setCameraError(
        "Peramban ini tidak menyediakan akses kamera. Gunakan mode foto.",
      );
      return () => {
        cancelled = true;
      };
    }

    md.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    })
      .then((media) => {
        if (cancelled) {
          media.getTracks().forEach((track) => track.stop());
          return;
        }
        stream = media;
        const video = videoRef.current;
        if (!video) {
          media.getTracks().forEach((track) => track.stop());
          return;
        }
        video.srcObject = media;
        void video
          .play()
          .then(() => {
            if (cancelled) return;
            setCameraReady(true);
            loop();
          })
          .catch(() => {
            if (!cancelled) setCameraError("Kamera terbuka tetapi gagal diputar.");
          });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        const name = err instanceof Error ? err.name : "";
        setCameraError(
          name === "NotAllowedError"
            ? "Izin kamera ditolak. Aktifkan izin kamera pada peramban, lalu buka lagi mode kamera."
            : "Kamera tidak dapat dibuka. Pastikan perangkat punya kamera dan halaman diakses lewat HTTPS atau localhost.",
        );
      });

    return () => {
      cancelled = true;
      window.cancelAnimationFrame(raf);
      stream?.getTracks().forEach((track) => track.stop());
      setCameraReady(false);
      setFaces([]);
      setReport(null);
    };
  }, [mode]);

  /* ---------- overlay kanvas ---------- */
  const drawOverlay = useCallback(() => {
    const canvas = canvasRef.current;
    const wrap = mediaWrapRef.current;
    if (!canvas || !wrap) return;
    const rect = wrap.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);

    const sourceWidth =
      mode === "image"
        ? (imageRef.current?.naturalWidth ?? 0)
        : (videoRef.current?.videoWidth ?? 0);
    if (!sourceWidth) return;

    drawDetections(canvas, faces, canvas.width / sourceWidth, {
      showBoxes: display.boxes,
      showLabels: display.labels,
      showLandmarks: display.points,
      selectedIndex: selected,
      mirror: mode === "camera",
      pixelRatio: ratio,
      labels: labelsFor(faces, identity),
    });
  }, [display, faces, identity, labelsFor, mode, selected]);

  useEffect(() => {
    drawOverlay();
    const wrap = mediaWrapRef.current;
    if (!wrap) return;
    const observer = new ResizeObserver(() => drawOverlay());
    observer.observe(wrap);
    window.addEventListener("resize", drawOverlay);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", drawOverlay);
    };
  }, [drawOverlay, imageUrl, mode, cameraReady]);

  /* ---------- potongan wajah ---------- */
  useEffect(() => {
    const img = imageRef.current;
    if (mode !== "image" || !faces.length || !natural.w || !img) {
      setThumbs([]);
      return;
    }
    const list = faces.map((face) => {
      const size = Math.max(face.box.width, face.box.height);
      const pad = 0.16;
      const cx = face.box.x + face.box.width / 2;
      const cy = face.box.y + face.box.height / 2;
      const side = size * (1 + pad * 2);
      const sx = Math.max(0, cx - side / 2);
      const sy = Math.max(0, cy - side / 2);
      const sw = Math.min(natural.w - sx, side);
      const sh = Math.min(natural.h - sy, side);
      const canvas = document.createElement("canvas");
      canvas.width = 128;
      canvas.height = 128;
      const ctx = canvas.getContext("2d");
      if (!ctx || sw <= 0 || sh <= 0) return "";
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 128, 128);
      return canvas.toDataURL("image/jpeg", 0.82);
    });
    setThumbs(list);
  }, [faces, natural.w, natural.h, mode]);

  /* ---------- ekspor ---------- */
  const annotate = useCallback(
    (img: HTMLImageElement, detections: FaceResult[]) => {
      const out = document.createElement("canvas");
      out.width = img.naturalWidth;
      out.height = img.naturalHeight;
      const ctx = out.getContext("2d");
      if (!ctx) return null;
      ctx.drawImage(img, 0, 0);

      const overlay = document.createElement("canvas");
      overlay.width = out.width;
      overlay.height = out.height;
      drawDetections(overlay, detections, 1, {
        showBoxes: display.boxes,
        showLabels: display.labels,
        showLandmarks: display.points,
        selectedIndex: null,
        pixelRatio: 1,
        labels: labelsFor(detections),
      });
      ctx.drawImage(overlay, 0, 0);
      return out;
    },
    [display, labelsFor],
  );

  const downloadAnnotated = useCallback(() => {
    const img = imageRef.current;
    if (!img || !faces.length) return;
    const canvas = annotate(img, faces);
    if (!canvas) return;
    const base = fileName.replace(/\.[^.]+$/, "") || "foto";
    saveCanvasAsPng(canvas, `deteksi-${base}.png`);
  }, [annotate, faces, fileName]);

  const resetImage = useCallback(() => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = null;
    setImageUrl(null);
    setFileName("");
    setNatural({ w: 0, h: 0 });
    clearResults();
  }, [clearResults]);

  /* ---------- antrean banyak foto ---------- */
  const addToBatch = useCallback((files: File[]) => {
    const items: BatchItem[] = files
      .filter((file) => file.type.startsWith("image/"))
      .map((file) => ({
        id: nextBatchId(),
        name: file.name,
        url: URL.createObjectURL(file),
        status: "queued",
        faces: [],
        elapsedMs: 0,
        passes: 0,
      }));
    if (!items.length) return;
    setError(null);
    setMode("batch");
    setBatch((prev) => [...prev, ...items]);
  }, []);

  const clearBatch = useCallback(() => {
    for (const item of batchRef.current) URL.revokeObjectURL(item.url);
    setBatch([]);
    setBatchProgress(null);
  }, []);

  const queueBatchRerun = useCallback(() => {
    setBatch((prev) =>
      prev.map((item) => ({
        ...item,
        status: "queued" as const,
        faces: [],
        elapsedMs: 0,
        passes: 0,
        error: undefined,
      })),
    );
  }, []);

  const runBatch = useCallback(async () => {
    if (batchBusyRef.current) return;
    const queued = batchRef.current.filter((item) => item.status === "queued");
    if (!queued.length) return;

    batchBusyRef.current = true;
    setBatchRunning(true);
    try {
      for (let index = 0; index < queued.length; index++) {
        const item = queued[index];
        setBatchProgress({
          index,
          total: queued.length,
          label: item.name,
          pass: 0,
          passes: 0,
        });
        setBatch((prev) =>
          prev.map((entry) =>
            entry.id === item.id ? { ...entry, status: "running" } : entry,
          ),
        );

        try {
          const img = await loadImageElement(item.url);
          const result = await detectOnImage(img, settingsRef.current, (pass, passes) => {
            setBatchProgress({
              index,
              total: queued.length,
              label: item.name,
              pass,
              passes,
            });
          });
          setBatch((prev) =>
            prev.map((entry) =>
              entry.id === item.id
                ? {
                    ...entry,
                    status: "done",
                    faces: result.faces,
                    elapsedMs: result.elapsedMs,
                    passes: result.passes,
                  }
                : entry,
            ),
          );
        } catch (err) {
          const message = err instanceof Error ? err.message : "Gagal diproses.";
          setBatch((prev) =>
            prev.map((entry) =>
              entry.id === item.id ? { ...entry, status: "error", error: message } : entry,
            ),
          );
        }
      }
    } finally {
      batchBusyRef.current = false;
      setBatchRunning(false);
      setBatchProgress(null);
    }
  }, []);

  useEffect(() => {
    if (mode !== "batch" || engine.status !== "ready" || batchRunning) return;
    if (!batch.some((item) => item.status === "queued")) return;
    void runBatch();
  }, [batch, batchRunning, engine.status, mode, runBatch]);

  const downloadAllAnnotated = useCallback(async () => {
    const items = batchRef.current.filter((item) => item.status === "done");
    if (!items.length) return;
    setBatchSaving(true);
    try {
      for (const item of items) {
        const img = await loadImageElement(item.url);
        const canvas = annotate(img, item.faces);
        if (!canvas) continue;
        const base = item.name.replace(/\.[^.]+$/, "") || "foto";
        saveCanvasAsPng(canvas, `deteksi-${base}.png`);
        await pause(350);
      }
    } finally {
      setBatchSaving(false);
    }
  }, [annotate]);

  const handleFiles = useCallback(
    (files: File[]) => {
      const images = files.filter((file) => file.type.startsWith("image/"));
      if (!images.length) {
        setError("Berkas harus berupa gambar (JPG, PNG, WebP, atau GIF).");
        return;
      }
      if (mode === "batch" || images.length > 1) addToBatch(images);
      else loadFile(images[0]);
    },
    [addToBatch, loadFile, mode],
  );

  const selectedFace = selected !== null ? (faces[selected] ?? null) : null;
  const canRegister = Boolean(selectedFace?.descriptor);
  const registerHint = !settings.recognize
    ? 'Aktifkan "Pengenalan wajah" di panel Mesin CNN, lalu deteksi ulang.'
    : canRegister
      ? `Wajah #${(selected ?? 0) + 1} siap didaftarkan.`
      : "Pilih satu wajah di galeri untuk mendaftarkannya sebagai orang.";

  const registerPerson = useCallback(() => {
    const descriptor = selectedFace?.descriptor;
    const name = personName.trim();
    if (!descriptor || !name) return;
    setPeople((prev) => {
      const existing = prev.find((person) => person.name.toLowerCase() === name.toLowerCase());
      if (existing) {
        return prev.map((person) =>
          person.id === existing.id
            ? { ...person, descriptors: [...person.descriptors, descriptor] }
            : person,
        );
      }
      return [
        ...prev,
        { id: `person-${Date.now()}`, name, descriptors: [descriptor] },
      ];
    });
    setPeopleNotice(null);
    setPersonName("");
  }, [personName, selectedFace]);

  const removePerson = useCallback((id: string) => {
    setPeople((prev) => prev.filter((person) => person.id !== id));
    setPeopleNotice(null);
  }, []);

  const exportPeopleFile = useCallback(() => {
    if (!people.length) return;
    const blob = new Blob([exportPeople(people)], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `wajah-terdaftar-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 5000);
    setPeopleNotice(`Daftar ${people.length} orang diekspor ke berkas JSON.`);
  }, [people]);

  const importPeopleFile = useCallback(
    async (file: File) => {
      try {
        const incoming = parsePeopleFile(await file.text());
        const result = mergePeople(people, incoming);
        setPeople(result.people);
        const parts = [
          result.added ? `${result.added} orang baru` : "",
          result.updated ? `${result.updated} orang ditambah sampelnya` : "",
        ].filter(Boolean);
        setPeopleNotice(
          parts.length
            ? `Impor berhasil: ${parts.join(", ")} dari ${file.name}.`
            : `Semua orang dan sampel di ${file.name} sudah ada di daftar.`,
        );
      } catch (err) {
        setPeopleNotice(
          `Impor gagal: ${err instanceof Error ? err.message : "berkas tidak dapat dibaca."}`,
        );
      }
    },
    [people],
  );

  const batchMeta = useCallback(
    (item: BatchItem) => {
      const base = batchRowStatus(item);
      if (!settings.recognize || !people.length) return base;
      const names = Array.from(
        new Set(
          item.faces
            .map((face) => identify(face.descriptor, people, 1 - similarity)?.person.name)
            .filter((name): name is string => Boolean(name)),
        ),
      );
      return names.length ? `${base} · ${names.join(", ")}` : base;
    },
    [people, settings.recognize, similarity],
  );

  const engineReady = engine.status === "ready";
  const scanning = busy || (mode === "camera" && cameraReady);
  const progressText = progress
    ? `Memindai ubin ${progress.done} dari ${progress.total}…`
    : "Menjalankan jaringan CNN…";

  // Status unduhan bobot: label, ukuran, dan lamanya.
  const downloading = loadingModels[0] ?? null;
  const downloadSec = downloading
    ? Math.max(1, Math.round((nowMs - downloading.since) / 1000))
    : 0;
  const downloadText = downloading
    ? `bobot ${MODEL_INFO[downloading.id].label} (±${(
        MODEL_INFO[downloading.id].bytes / 1_000_000
      )
        .toFixed(1)
        .replace(".", ",")} MB)`
    : "";
  const downloadNote = downloading
    ? `Mengunduh ${downloadText} · ${downloadSec} s…`
    : "";

  const doneCount = batch.filter((item) => item.status === "done").length;
  const totalFaces = batch.reduce((sum, item) => sum + item.faces.length, 0);
  const batchPercent = batchProgress
    ? Math.round(
        ((batchProgress.index +
          (batchProgress.passes ? batchProgress.pass / batchProgress.passes : 0)) /
          batchProgress.total) *
          100,
      )
    : batch.length
      ? Math.round((doneCount / batch.length) * 100)
      : 0;
  const batchStatusText = batchProgress
    ? `Memproses ${batchProgress.index + 1}/${batchProgress.total} · ${batchProgress.label}${
        batchProgress.passes
          ? ` · ubin ${batchProgress.pass}/${batchProgress.passes}`
          : ""
      }`
    : batch.length
      ? `Selesai ${doneCount}/${batch.length} foto · ${totalFaces} wajah`
      : "";

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round">
              <path d="M3 8V5.5A2.5 2.5 0 0 1 5.5 3H8" />
              <path d="M16 3h2.5A2.5 2.5 0 0 1 21 5.5V8" />
              <path d="M21 16v2.5a2.5 2.5 0 0 1-2.5 2.5H16" />
              <path d="M8 21H5.5A2.5 2.5 0 0 1 3 18.5V16" />
              <path d="M9 10v1.5" />
              <path d="M15 10v1.5" />
              <path d="M9.5 15.2c.8.7 1.6 1 2.5 1s1.7-.3 2.5-1" />
            </svg>
          </div>
          <div>
            <h1>
              Face<span>Detect</span> CNN
            </h1>
            <p>Deteksi wajah berbasis CNN — seluruh proses berjalan di perangkat Anda</p>
          </div>
        </div>
        <div className="status-group">
          <span className="pill">
            <span className={`dot ${downloading ? "loading" : engine.status}`} />
            Model:{" "}
            <strong>
              {downloading
                ? `Mengunduh ${MODEL_INFO[downloading.id].label} · ${downloadSec} s…`
                : STATUS_LABEL[engine.status]}
            </strong>
          </span>
          {engine.backend && (
            <span className="pill">
              Backend: <strong>{engine.backend.toUpperCase()}</strong>
            </span>
          )}
          {report && (
            <span className="pill">
              Waktu: <strong>{Math.round(report.elapsedMs)} ms</strong>
            </span>
          )}
        </div>
      </header>

      <div className="layout">
        <section className="card stage-card">
          <div className="stage-head">
            <div className="tabs" role="tablist" aria-label="Sumber gambar">
              <button
                type="button"
                role="tab"
                aria-selected={mode === "image"}
                className={mode === "image" ? "active" : ""}
                onClick={() => setMode("image")}
              >
                Foto
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "camera"}
                className={mode === "camera" ? "active" : ""}
                onClick={() => setMode("camera")}
              >
                Kamera
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={mode === "batch"}
                className={mode === "batch" ? "active" : ""}
                onClick={() => {
                  clearResults();
                  setMode("batch");
                }}
              >
                Banyak foto
              </button>
            </div>

            {mode === "image" && (
              <div className="stage-tools">
                {imageUrl && (
                  <button type="button" className="btn ghost" onClick={resetImage}>
                    Ganti foto
                  </button>
                )}
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => void runDetection()}
                  disabled={!imageUrl || busy || !engineReady}
                >
                  Deteksi ulang
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={downloadAnnotated}
                  disabled={!faces.length}
                >
                  Unduh PNG
                </button>
              </div>
            )}
          </div>

          <div
            className="stage"
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              handleFiles(Array.from(event.dataTransfer.files ?? []));
            }}
          >
            {mode === "batch" && (
              <div className="batch">
                <div
                  className={`dropzone batch-drop ${dragging ? "dragging" : ""}`}
                  onClick={openPicker}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") openPicker();
                  }}
                >
                  <svg className="icon" width="38" height="38" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
                    <rect x="3" y="5" width="13" height="14" rx="2" />
                    <path d="M7 10h5M7 14h5" />
                    <path d="M18 7h2a1 1 0 0 1 1 1v11a1 1 0 0 1-1 1h-9" opacity="0.45" />
                  </svg>
                  <h3>
                    {batch.length ? "Tambah foto lagi" : "Jatuhkan beberapa foto di sini"}
                  </h3>
                  <p>
                    Klik untuk memilih beberapa berkas sekaligus. Semua foto
                    diproses berurutan tanpa keluar dari peramban.
                  </p>
                </div>

                {batch.length > 0 && (
                  <>
                    <div className="batch-bar">
                      <div className="batch-status">
                        <strong>{batchStatusText}</strong>
                        <span className="batch-track">
                          <span style={{ width: `${batchPercent}%` }} />
                        </span>
                      </div>
                      <div className="batch-actions">
                        <button
                          type="button"
                          className="btn ghost"
                          onClick={clearBatch}
                          disabled={batchRunning || batchSaving}
                        >
                          Kosongkan
                        </button>
                        <button
                          type="button"
                          className="btn"
                          onClick={queueBatchRerun}
                          disabled={batchRunning || batchSaving || !engineReady}
                        >
                          Proses ulang
                        </button>
                        <button
                          type="button"
                          className="btn primary"
                          onClick={() => void downloadAllAnnotated()}
                          disabled={batchSaving || batchRunning || doneCount === 0}
                        >
                          {batchSaving ? "Menyiapkan…" : `Unduh semua (${doneCount})`}
                        </button>
                      </div>
                    </div>

                    <div className="batch-list">
                      {batch.map((item) => (
                        <div className="batch-row" key={item.id}>
                          <img src={item.url} alt="" />
                          <div className="batch-meta">
                            <strong title={item.name}>{item.name}</strong>
                            <small>{batchMeta(item)}</small>
                          </div>
                          <span className={`batch-count ${item.status}`}>
                            {item.status === "done" ? item.faces.length : "—"}
                          </span>
                        </div>
                      ))}
                    </div>

                    <p className="hint batch-hint">
                      Jumlah wajah per foto tampil di kanan. Pengaturan mesin berlaku
                      saat "Proses ulang" ditekan.
                    </p>
                  </>
                )}
              </div>
            )}
            {mode === "image" && !imageUrl && (
              <div
                className={`dropzone ${dragging ? "dragging" : ""}`}
                onClick={openPicker}
                role="button"
                tabIndex={0}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") openPicker();
                }}
              >
                <svg className="icon" width="46" height="46" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M21 15v3.5A2.5 2.5 0 0 1 18.5 21h-13A2.5 2.5 0 0 1 3 18.5V15" />
                  <path d="M7 9l5-5 5 5" />
                  <path d="M12 4v11" />
                </svg>
                <h3>Jatuhkan foto di sini</h3>
                <p>
                  Klik untuk memilih berkas, atau tempel gambar dengan{" "}
                  <kbd>Ctrl</kbd> + <kbd>V</kbd>. Mendukung JPG, PNG, WebP, GIF —
                  foto tunggal maupun kelompok.
                </p>
              </div>
            )}

            {mode === "image" && imageUrl && (
              <div className="media" ref={mediaWrapRef}>
                <img
                  ref={imageRef}
                  src={imageUrl}
                  alt="Foto yang sedang dianalisis"
                  onLoad={(event) => {
                    const img = event.currentTarget;
                    setNatural({ w: img.naturalWidth, h: img.naturalHeight });
                  }}
                />
                <canvas ref={canvasRef} />
                {scanning && <div className="scanline" />}
              </div>
            )}

            {mode === "camera" && (
              <div className="media" ref={mediaWrapRef}>
                <video ref={videoRef} className="mirrored" muted playsInline />
                <canvas ref={canvasRef} />
                {scanning && <div className="scanline" />}
                {!cameraReady && !cameraError && (
                  <p className="empty stage-message">Meminta izin kamera…</p>
                )}
              </div>
            )}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            multiple={mode === "batch"}
            hidden
            onChange={(event) => {
              const files = Array.from(event.target.files ?? []);
              if (files.length) handleFiles(files);
              event.target.value = "";
            }}
          />

          {downloading && (
            <div className="notice model-notice" role="status">
              <span className="dot loading" />
              <span>
                <b>Mengunduh {downloadText}</b> · {downloadSec} s. Deteksi
                berjalan setelah bobot selesai dimuat.
              </span>
            </div>
          )}
          {error && <div className="error-box">{error}</div>}
          {engine.status === "error" && (
            <div className="error-box">
              Model CNN gagal dimuat{engine.message ? `: ${engine.message}` : "."} Pastikan
              berkas di <code>public/models</code> tersedia, lalu muat ulang halaman.
            </div>
          )}
          {cameraError && mode === "camera" && (
            <div className="notice">{cameraError}</div>
          )}

          <div className="footer">
            <span>
              <b>Privasi:</b> gambar tidak pernah diunggah — semua inferensi berjalan
              di peramban.
            </span>
            <span>
              {mode === "batch"
                ? batch.length
                  ? `${doneCount}/${batch.length} foto · ${totalFaces} wajah`
                  : "Belum ada foto di antrean"
                : mode === "image" && natural.w > 0
                  ? `Resolusi ${natural.w} × ${natural.h} px`
                  : mode === "camera" && cameraReady
                    ? "Mode kamera aktif"
                    : "Siap menerima gambar"}
            </span>
          </div>
        </section>

        <aside className="side">
          <Controls
            settings={settings}
            onChange={patchSettings}
            disabled={!engineReady}
          />

          {mode !== "batch" && (
            <People
              people={people}
              name={personName}
              onNameChange={setPersonName}
              onRegister={registerPerson}
              onRemove={removePerson}
              canRegister={canRegister}
              hint={registerHint}
              similarity={similarity}
              onSimilarityChange={setSimilarity}
              onExport={exportPeopleFile}
              onImport={(file) => void importPeopleFile(file)}
              notice={peopleNotice}
            />
          )}

          {mode !== "batch" && (
            <section className="card panel">
              <h2>
                Hasil deteksi
                <span className="face-count">{faces.length} wajah</span>
              </h2>

              <div className="stats">
                <div className="stat">
                  <b className="accent">{faces.length}</b>
                  <span>Wajah</span>
                </div>
                <div className="stat">
                  <b>{report ? Math.round(report.elapsedMs) : "—"}</b>
                  <span>Milidetik</span>
                </div>
                <div className="stat">
                  <b>{report ? report.passes : "—"}</b>
                  <span>Lintasan</span>
                </div>
              </div>

              {busy && (
                <p className="hint progress-note">
                  {downloading ? downloadNote : progressText}
                </p>
              )}

              <div className="gallery">
                <FaceGallery
                  faces={faces}
                  thumbs={thumbs}
                  selected={selected}
                  onSelect={setSelected}
                  identity={identity}
                />
              </div>

              <p className="hint">
                Klik salah satu potongan untuk menyorotnya di gambar. Skor adalah
                keyakinan detektor bahwa kotak tersebut berisi wajah.
              </p>
            </section>
          )}

          <section className="card panel">
            <h2>Tampilan</h2>
            <ToggleRow
              label="Kotak wajah"
              on={display.boxes}
              onToggle={() => toggleDisplay("boxes")}
            />
            <ToggleRow
              label="Label skor"
              on={display.labels}
              onToggle={() => toggleDisplay("labels")}
            />
            <ToggleRow
              label="Titik landmark"
              on={display.points}
              onToggle={() => toggleDisplay("points")}
            />
          </section>
        </aside>
      </div>
    </div>
  );
}
