import { iou, type FaceResult } from "./faceEngine";

type Box = FaceResult["box"];
type Landmarks = FaceResult["landmarks"];

/** Kotak frame ini dianggap wajah yang sama dengan track lama bila IoU di atas ini. */
const MATCH_IOU = 0.3;
/** Track yang tidak terdeteksi masih ditampilkan selama ini supaya label tidak berkedip. */
const COAST_MS = 350;
/** Descriptor paling sering dihitung ulang setiap ini (ms). */
const DESCRIBE_INTERVAL_MS = 1500;

interface Track {
  box: Box;
  score: number;
  landmarks?: Landmarks;
  descriptor: number[] | null;
  /** Waktu (ms) deteksi terakhir yang cocok. */
  seenAt: number;
  /** Waktu (ms) descriptor terakhir dihitung; 0 berarti belum pernah. */
  describedAt: number;
  matched: boolean;
}

export interface TrackedFrame {
  /** Wajah untuk frame ini: yang terdeteksi ditambah track yang sedang dijembatani. */
  faces: FaceResult[];
  /** Wajah yang descriptor-nya perlu dihitung pada frame ini. */
  pending: FaceResult[];
}

/**
 * Mengikuti wajah antar-frame kamera: kotak dicocokkan dengan track sebelumnya,
 * descriptor dipakai ulang dari track (dihitung ulang tiap ~1,5 detik) sehingga
 * label dan angka kemiripan tidak berubah-ubah tiap frame, dan track yang gagal
 * terdeteksi sesaat tetap ditampilkan agar kotaknya tidak berkedip.
 */
export class FaceTracker {
  private tracks: Track[] = [];
  private pendingTracks = new WeakMap<FaceResult, Track>();

  reset() {
    this.tracks = [];
    this.pendingTracks = new WeakMap();
  }

  /** Cocokkan deteksi frame ini dengan track sebelumnya dan susun daftar tampil. */
  update(detections: FaceResult[], now: number): TrackedFrame {
    for (const track of this.tracks) track.matched = false;

    const faces: FaceResult[] = [];
    const pending: FaceResult[] = [];

    for (const detection of detections) {
      let track = this.match(detection.box);
      let shown: FaceResult;
      let needsDescriptor: boolean;

      if (track) {
        track.box = detection.box;
        track.score = detection.score;
        track.landmarks = detection.landmarks;
        track.seenAt = now;
        track.matched = true;
        needsDescriptor =
          track.descriptor === null || now - track.describedAt >= DESCRIBE_INTERVAL_MS;
        shown = {
          ...detection,
          descriptor: needsDescriptor ? undefined : (track.descriptor ?? undefined),
        };
      } else {
        track = {
          box: detection.box,
          score: detection.score,
          landmarks: detection.landmarks,
          descriptor: null,
          seenAt: now,
          describedAt: 0,
          matched: true,
        };
        this.tracks.push(track);
        needsDescriptor = true;
        shown = { ...detection };
      }

      faces.push(shown);
      if (needsDescriptor) {
        pending.push(shown);
        this.pendingTracks.set(shown, track);
      }
    }

    for (const track of this.tracks) {
      if (track.matched || now - track.seenAt > COAST_MS) continue;
      faces.push({
        box: track.box,
        score: track.score,
        landmarks: track.landmarks,
        descriptor: track.descriptor ?? undefined,
      });
    }

    this.tracks = this.tracks.filter(
      (track) => track.matched || now - track.seenAt <= COAST_MS,
    );

    return { faces, pending };
  }

  /** Simpan descriptor hasil perhitungan untuk track pemilik `face`. */
  applyDescriptor(face: FaceResult, descriptor: number[] | null, now: number) {
    const track = this.pendingTracks.get(face);
    if (!track) return;
    // Gagal dihitung pun tetap dicatat waktunya, supaya tidak dicoba tiap frame.
    track.describedAt = now;
    if (!descriptor) return;
    track.descriptor = descriptor;
    face.descriptor = descriptor;
  }

  /** Track pertama yang belum dipakai frame ini dan kotaknya paling bertumpuk. */
  private match(box: Box): Track | null {
    let best: Track | null = null;
    let bestIou = MATCH_IOU;
    for (const track of this.tracks) {
      if (track.matched) continue;
      const score = iou(track.box, box);
      if (score >= bestIou) {
        best = track;
        bestIou = score;
      }
    }
    return best;
  }
}
