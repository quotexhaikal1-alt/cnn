import type { FaceResult } from "./faceEngine";

export interface DrawOptions {
  showBoxes: boolean;
  showLandmarks: boolean;
  showLabels: boolean;
  selectedIndex: number | null;
  /** Video kamera ditampilkan bercermin, jadi kotak ikut dicerminkan. */
  mirror?: boolean;
  /** Rasio piksel perangkat, agar label & titik tetap tajam di layar retina. */
  pixelRatio?: number;
  /** Label per wajah; bila kosong dipakai "#n  skor%". */
  labels?: FaceLabel[];
}

export interface FaceLabel {
  title: string;
  caption?: string;
}

const ACCENT = "#34e5c0";
const ACCENT_SOFT = "rgba(52, 229, 192, 0.16)";
const SELECTED = "#ffd166";
const LABEL_BG = "rgba(6, 12, 20, 0.84)";

interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

function cornerBox(
  ctx: CanvasRenderingContext2D,
  rect: Rect,
  label: FaceLabel,
  selected: boolean,
  showLabel: boolean,
  pr: number,
) {
  const { x, y, w, h } = rect;
  const color = selected ? SELECTED : ACCENT;
  const line = Math.max(1.4 * pr, Math.min(3.4 * pr, Math.min(w, h) * 0.045));

  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = line;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";
  ctx.shadowColor = color;
  ctx.shadowBlur = selected ? 16 * pr : 6 * pr;

  const armX = Math.min(w * 0.3, Math.max(10 * pr, w * 0.2));
  const armY = Math.min(h * 0.3, Math.max(10 * pr, h * 0.2));

  ctx.beginPath();
  ctx.moveTo(x, y + armY);
  ctx.lineTo(x, y);
  ctx.lineTo(x + armX, y);
  ctx.moveTo(x + w - armX, y);
  ctx.lineTo(x + w, y);
  ctx.lineTo(x + w, y + armY);
  ctx.moveTo(x + w, y + h - armY);
  ctx.lineTo(x + w, y + h);
  ctx.lineTo(x + w - armX, y + h);
  ctx.moveTo(x + armX, y + h);
  ctx.lineTo(x, y + h);
  ctx.lineTo(x, y + h - armY);
  ctx.stroke();

  ctx.globalAlpha = 0.45;
  ctx.lineWidth = Math.max(1, line * 0.45);
  ctx.shadowBlur = 0;
  ctx.strokeRect(x, y, w, h);
  ctx.globalAlpha = 1;
  ctx.fillStyle = selected ? "rgba(255, 209, 102, 0.12)" : ACCENT_SOFT;
  ctx.fillRect(x, y, w, h);
  ctx.restore();

  if (!showLabel) return;

  const mono = "ui-monospace, SFMono-Regular, Menlo, monospace";
  const padding = 6 * pr;
  const titleSize = Math.max(11 * pr, Math.min(14 * pr, (w + h) * 0.032));
  const captionSize = titleSize * 0.85;

  ctx.save();
  ctx.font = `600 ${titleSize}px ${mono}`;
  const titleWidth = ctx.measureText(label.title).width;
  let captionWidth = 0;
  if (label.caption) {
    ctx.font = `500 ${captionSize}px ${mono}`;
    captionWidth = ctx.measureText(label.caption).width;
  }

  const boxW = Math.min(ctx.canvas.width, Math.max(titleWidth, captionWidth) + padding * 2);
  const titleLine = titleSize + 4 * pr;
  const boxH = titleLine + (label.caption ? captionSize + 6 * pr : 0) + 4 * pr;
  const bx = Math.min(Math.max(0, x), Math.max(0, ctx.canvas.width - boxW));
  const by = y - boxH - 5 * pr >= 0 ? y - boxH - 5 * pr : y + 5 * pr;

  ctx.fillStyle = LABEL_BG;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(1, pr);
  ctx.beginPath();
  ctx.roundRect(bx, by, boxW, boxH, 5 * pr);
  ctx.fill();
  ctx.stroke();

  ctx.textBaseline = "top";
  ctx.fillStyle = selected ? SELECTED : "#d9fff7";
  ctx.font = `600 ${titleSize}px ${mono}`;
  ctx.fillText(label.title, bx + padding, by + 3 * pr);

  if (label.caption) {
    ctx.fillStyle = color;
    ctx.font = `500 ${captionSize}px ${mono}`;
    ctx.fillText(label.caption, bx + padding, by + titleLine + 2 * pr);
  }
  ctx.restore();
}

/** Gambar seluruh deteksi ke sebuah kanvas (dipakai overlay & ekspor). */
export function drawDetections(
  canvas: HTMLCanvasElement,
  faces: FaceResult[],
  scale: number,
  options: DrawOptions,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!faces.length) return;

  const pr = options.pixelRatio ?? 1;
  const width = canvas.width;
  const mapX = (x: number) => (options.mirror ? width - x * scale : x * scale);
  const radius = Math.max(1.1 * pr, Math.min(2.8 * pr, faces[0].box.width * scale * 0.007));

  faces.forEach((face, index) => {
    const selected = options.selectedIndex === index;
    const left = options.mirror
      ? width - (face.box.x + face.box.width) * scale
      : face.box.x * scale;
    const rect: Rect = {
      x: left,
      y: face.box.y * scale,
      w: face.box.width * scale,
      h: face.box.height * scale,
    };

    if (options.showBoxes) {
      const label = options.labels?.[index] ?? {
        title: `#${index + 1}  ${Math.round(face.score * 100)}%`,
      };
      cornerBox(ctx, rect, label, selected, options.showLabels, pr);
    }

    if (options.showLandmarks && face.landmarks?.length) {
      ctx.save();
      ctx.fillStyle = selected ? SELECTED : "#7ff5dd";
      ctx.globalAlpha = 0.92;
      for (const point of face.landmarks) {
        ctx.beginPath();
        ctx.arc(mapX(point.x), point.y * scale, radius, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  });
}
