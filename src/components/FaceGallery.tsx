import type { FaceResult } from "../lib/faceEngine";
import type { Match } from "../lib/people";

interface FaceGalleryProps {
  faces: FaceResult[];
  thumbs: string[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  /** Hasil pencocokan per wajah; `undefined` berarti pengenalan tidak aktif. */
  identity?: (Match | null)[];
}

export function FaceGallery({
  faces,
  thumbs,
  selected,
  onSelect,
  identity,
}: FaceGalleryProps) {
  if (!faces.length) {
    return (
      <p className="empty">
        Belum ada wajah terdeteksi. Unggah foto atau nyalakan kamera, hasilnya
        muncul di sini.
      </p>
    );
  }

  return (
    <div className="face-list">
      {faces.map((face, index) => (
        <button
          key={`${index}-${face.box.x.toFixed(0)}-${face.box.y.toFixed(0)}`}
          type="button"
          className={`face-item ${selected === index ? "selected" : ""}`}
          onClick={() => onSelect(selected === index ? null : index)}
          title={`Wajah #${index + 1} — keyakinan ${(face.score * 100).toFixed(1)}%`}
        >
          {thumbs[index] ? (
            <img src={thumbs[index]} alt={`Potongan wajah ${index + 1}`} />
          ) : (
            <div className="no-thumb">—</div>
          )}
          <div className="face-meta">
            <span>#{index + 1}</span>
            <b>{(face.score * 100).toFixed(0)}%</b>
          </div>
          {identity &&
            (identity[index] ? (
              <small className="face-identity known">
                {identity[index]!.person.name} ·{" "}
                {Math.round(identity[index]!.similarity * 100)}%
              </small>
            ) : (
              <small className="face-identity">Tidak dikenal</small>
            ))}
        </button>
      ))}
    </div>
  );
}
