import { memo, useMemo, useRef } from "react";
import { closestPair, type Person } from "../lib/people";
import { RangeField } from "./RangeField";

interface PeopleProps {
  people: Person[];
  name: string;
  onNameChange: (value: string) => void;
  onRegister: () => void;
  onRemove: (id: string) => void;
  canRegister: boolean;
  hint: string;
  similarity: number;
  onSimilarityChange: (value: number) => void;
  onExport: () => void;
  onImport: (file: File) => void;
  notice: string | null;
}

export function People({
  people,
  name,
  onNameChange,
  onRegister,
  onRemove,
  canRegister,
  hint,
  similarity,
  onSimilarityChange,
  onExport,
  onImport,
  notice,
}: PeopleProps) {
  const importRef = useRef<HTMLInputElement>(null);
  const pair = useMemo(
    () => (people.length > 1 ? closestPair(people) : null),
    [people],
  );
  const threshold = Math.round(similarity * 100);
  const pairPercent = pair ? Math.round(pair.similarity * 100) : 0;
  const risky = Boolean(pair && pair.similarity >= similarity);
  const calibrationText = pair
    ? risky
      ? pairPercent >= 90
        ? `Ambang ${threshold}% tidak bisa memisahkan ${pair.a} dan ${pair.b} (mirip ${pairPercent}%). Hapus salah satu, atau daftarkan ulang dengan foto yang berbeda.`
        : `Ambang ${threshold}% terlalu rendah: ${pair.a} dan ${pair.b} mirip ${pairPercent}%, jadi keduanya bisa tertukar. Naikkan ambang di atas ${pairPercent}%.`
      : `Kemiripan tertinggi antar orang berbeda: ${pairPercent}% (${pair.a} – ${pair.b}). Ambang ${threshold}% aman di atasnya.`
    : null;

  return (
    <section className="card panel">
      <h2>
        Orang terdaftar
        <span className="face-count">{people.length} orang</span>
      </h2>

      <form
        className="person-form"
        onSubmit={(event) => {
          event.preventDefault();
          onRegister();
        }}
      >
        <input
          className="text-input"
          type="text"
          value={name}
          placeholder="Nama orang"
          aria-label="Nama orang"
          disabled={!canRegister}
          onChange={(event) => onNameChange(event.target.value)}
        />
        <button
          className="btn primary"
          type="submit"
          disabled={!canRegister || !name.trim()}
        >
          Daftarkan
        </button>
      </form>

      <p className="field-hint">{hint}</p>

      <PersonList people={people} onRemove={onRemove} />

      <div className="person-actions">
        <button
          type="button"
          className="btn small"
          onClick={onExport}
          disabled={!people.length}
        >
          Ekspor JSON
        </button>
        <button
          type="button"
          className="btn ghost small"
          onClick={() => importRef.current?.click()}
        >
          Impor JSON
        </button>
        <input
          ref={importRef}
          type="file"
          accept="application/json,.json"
          hidden
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) onImport(file);
            event.target.value = "";
          }}
        />
      </div>

      {notice && <p className="field-hint person-notice">{notice}</p>}

      <RangeField
        label="Ambang kemiripan"
        display={`${threshold}%`}
        value={similarity}
        min={0.4}
        max={0.9}
        step={0.01}
        disabled={false}
        onChange={onSimilarityChange}
        hint="Wajah dianggap cocok bila kemiripan ≥ ambang ini. Turunkan bila orang yang sama tidak dikenali, naikkan bila terjadi salah kenal. Daftar disimpan di peramban."
      />

      {calibrationText && (
        <p className={`calibration ${risky ? "warn" : ""}`}>{calibrationText}</p>
      )}
    </section>
  );
}

interface PersonListProps {
  people: Person[];
  onRemove: (id: string) => void;
}

/**
 * Daftar orang tidak ikut berubah saat ambang kemiripan digeser, jadi subtree
 * ini dilewati selama `people` dan `onRemove` masih sama — `onRemove` di App
 * memakai useCallback agar referensinya tetap stabil.
 */
const PersonList = memo(function PersonList({ people, onRemove }: PersonListProps) {
  if (!people.length) return <p className="empty">Belum ada orang terdaftar.</p>;

  return (
    <ul className="person-list">
      {people.map((person) => (
        <li key={person.id} className="person-row">
          <span className="person-name" title={person.name}>
            {person.name}
          </span>
          <span className="person-samples">{person.descriptors.length} sampel</span>
          <button
            type="button"
            className="btn ghost small"
            onClick={() => onRemove(person.id)}
            aria-label={`Hapus ${person.name}`}
          >
            Hapus
          </button>
        </li>
      ))}
    </ul>
  );
});
