import type { Person } from "../lib/people";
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
}: PeopleProps) {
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

      {people.length === 0 ? (
        <p className="empty">Belum ada orang terdaftar.</p>
      ) : (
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
      )}

      <RangeField
        label="Ambang kemiripan"
        display={`${Math.round(similarity * 100)}%`}
        value={similarity}
        min={0.4}
        max={0.9}
        step={0.01}
        disabled={false}
        onChange={onSimilarityChange}
        hint="Wajah dianggap cocok bila kemiripan ≥ ambang ini. Turunkan bila orang yang sama tidak dikenali, naikkan bila terjadi salah kenal. Daftar disimpan di peramban."
      />
    </section>
  );
}
