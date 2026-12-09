import { memo, useMemo, useRef } from "react";
import { calibrate, type Person } from "../lib/people";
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
  const calibration = useMemo(() => calibrate(people), [people]);
  const threshold = Math.round(similarity * 100);
  const percent = (value: number) => `${Math.round(value * 100)}%`;
  const { impostorMax, impostorPair, genuineMin, genuineMax, overlap, recommended } =
    calibration;
  const risky = impostorMax !== null && impostorMax >= similarity;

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

      <div className="calibration">
        <b>Kalibrasi ambang</b>
        <p>
          Genuine (antar sampel orang yang sama):{" "}
          {genuineMin !== null && genuineMax !== null
            ? `${percent(genuineMin)}–${percent(genuineMax)} · terendah dari ${calibration.genuinePerson}, ${calibration.peopleWithSamples} orang`
            : "belum ada — butuh satu orang dengan ≥2 sampel"}
        </p>
        <p>
          Impostor (antar orang berbeda):{" "}
          {impostorMax !== null && impostorPair
            ? `${percent(impostorMax)} tertinggi (${impostorPair.a} – ${impostorPair.b})`
            : "belum ada — butuh ≥2 orang"}
        </p>
        {overlap ? (
          <p className="warn">
            Rentang genuine dan impostor tumpang tindih (genuine terendah {percent(genuineMin!)} ≤
            impostor tertinggi {percent(impostorMax!)}), jadi tidak ada ambang yang bisa memisahkan.
            Tambahkan sampel dengan pose dan cahaya berbeda untuk {calibration.genuinePerson}, atau
            hapus sampel yang paling mirip dengan orang lain.
          </p>
        ) : recommended !== null ? (
          <p>
            Saran ambang <b>{percent(recommended)}</b>: di atas impostor tertinggi{" "}
            {percent(impostorMax!)} dan di bawah genuine terendah {percent(genuineMin!)}.
          </p>
        ) : (
          <p>
            Ambang belum bisa disarankan: butuh minimal dua orang, salah satunya dengan ≥2 sampel.
          </p>
        )}
        {!overlap && risky && (
          <p className="warn">
            Ambang sekarang {threshold}% tidak di atas impostor tertinggi {percent(impostorMax!)}: orang
            berbeda bisa saling tertukar. Naikkan ambang di atas {percent(impostorMax!)}.
          </p>
        )}
      </div>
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
