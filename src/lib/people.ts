export interface Person {
  id: string;
  name: string;
  /** Satu atau lebih descriptor 128-D; makin banyak sampel, makin tahan variasi pose. */
  descriptors: number[][];
}

export interface Match {
  person: Person;
  distance: number;
  similarity: number;
}

const STORAGE_KEY = "facedetect.people.v1";
const DESCRIPTOR_LENGTH = 128;

function isDescriptor(value: unknown): value is number[] {
  return Array.isArray(value) && value.length === DESCRIPTOR_LENGTH;
}

/** Baca daftar orang dari localStorage, abaikan entri yang rusak. */
export function loadPeople(): Person[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    const people: Person[] = [];
    for (const entry of parsed) {
      if (typeof entry !== "object" || entry === null) continue;
      const candidate = entry as Partial<Person>;
      if (typeof candidate.id !== "string" || typeof candidate.name !== "string") continue;
      const descriptors = Array.isArray(candidate.descriptors)
        ? candidate.descriptors.filter(isDescriptor)
        : [];
      if (descriptors.length) {
        people.push({ id: candidate.id, name: candidate.name, descriptors });
      }
    }
    return people;
  } catch {
    return [];
  }
}

export function savePeople(people: Person[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(people));
  } catch {
    /* penyimpanan penuh/diblokir: data tetap hidup selama sesi */
  }
}

export function descriptorDistance(a: number[], b: number[]): number {
  let sum = 0;
  const length = Math.min(a.length, b.length);
  for (let i = 0; i < length; i++) {
    const diff = a[i] - b[i];
    sum += diff * diff;
  }
  return Math.sqrt(sum);
}

/**
 * Cari orang dengan jarak descriptor terkecil. Wajah hanya dinyatakan cocok
 * bila jaraknya masih di bawah `maxDistance` (jarak 0 = identik).
 */
export function identify(
  descriptor: number[] | undefined,
  people: Person[],
  maxDistance: number,
): Match | null {
  if (!descriptor?.length || !people.length) return null;

  let best: Match | null = null;
  for (const person of people) {
    for (const sample of person.descriptors) {
      const distance = descriptorDistance(descriptor, sample);
      if (!best || distance < best.distance) {
        best = { person, distance, similarity: Math.max(0, 1 - distance) };
      }
    }
  }
  return best && best.distance <= maxDistance ? best : null;
}
