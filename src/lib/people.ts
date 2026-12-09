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

/** Pasangan orang berbeda dengan kemiripan tertinggi (untuk menakar ambang aman). */
export interface CrossMatch {
  a: string;
  b: string;
  similarity: number;
}

export interface MergeResult {
  people: Person[];
  added: number;
  updated: number;
}

const STORAGE_KEY = "facedetect.people.v1";
const FILE_FORMAT = "facedetect.people";
const FILE_VERSION = 1;
const DESCRIPTOR_LENGTH = 128;
/** Dua descriptor dianggap sampel yang sama bila jaraknya di bawah ini. */
const DUPLICATE_DISTANCE = 0.05;

function isDescriptor(value: unknown): value is number[] {
  return Array.isArray(value) && value.length === DESCRIPTOR_LENGTH;
}

/** Rapikan satu entri orang; entri rusak menjadi null. Dipakai loader & impor. */
function normalizePerson(entry: unknown, index: number): Person | null {
  if (typeof entry !== "object" || entry === null) return null;
  const candidate = entry as Partial<Person>;
  if (typeof candidate.name !== "string" || !candidate.name.trim()) return null;
  const descriptors = Array.isArray(candidate.descriptors)
    ? candidate.descriptors.filter(isDescriptor)
    : [];
  if (!descriptors.length) return null;
  const id =
    typeof candidate.id === "string" && candidate.id
      ? candidate.id
      : `person-${Date.now()}-${index}`;
  return { id, name: candidate.name.trim(), descriptors };
}

/** Baca daftar orang dari localStorage, abaikan entri yang rusak. */
export function loadPeople(): Person[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];

    const people: Person[] = [];
    parsed.forEach((entry, index) => {
      const person = normalizePerson(entry, index);
      if (person) people.push(person);
    });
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
 * Kandidat terdekat tanpa memandang ambang; null bila descriptor atau daftar
 * orang kosong. Hasilnya bisa disimpan selama orang & descriptor tetap sama.
 */
export function nearestPerson(
  descriptor: number[] | undefined,
  people: Person[],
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
  return best;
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
  const best = nearestPerson(descriptor, people);
  return best && best.distance <= maxDistance ? best : null;
}

/** Serialisasi daftar orang ke JSON untuk cadangan / pindah perangkat. */
export function exportPeople(people: Person[]): string {
  return JSON.stringify(
    {
      format: FILE_FORMAT,
      version: FILE_VERSION,
      exportedAt: new Date().toISOString(),
      people: people.map((person) => ({
        name: person.name,
        descriptors: person.descriptors,
      })),
    },
    null,
    2,
  );
}

/**
 * Baca berkas ekspor (atau larik orang polos) menjadi daftar orang.
 * Melempar pesan berbahasa Indonesia bila berkas tidak dapat dipakai.
 */
export function parsePeopleFile(text: string): Person[] {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new Error("Berkas bukan JSON yang valid.");
  }

  const list = Array.isArray(parsed)
    ? parsed
    : typeof parsed === "object" && parsed !== null
      ? (parsed as { people?: unknown }).people
      : null;
  if (!Array.isArray(list)) {
    throw new Error('Berkas tidak memuat daftar orang pada kunci "people".');
  }

  const people: Person[] = [];
  list.forEach((entry, index) => {
    const person = normalizePerson(entry, index);
    if (person) people.push(person);
  });
  if (!people.length) {
    throw new Error("Tidak ada orang dengan descriptor 128-D yang bisa diimpor.");
  }
  return people;
}

/**
 * Gabungkan orang yang diimpor ke daftar sekarang: nama sama (tanpa beda huruf
 * besar/kecil) menambah sampel, sampel yang identik dilewati.
 */
export function mergePeople(current: Person[], incoming: Person[]): MergeResult {
  const people = current.map((person) => ({
    ...person,
    descriptors: [...person.descriptors],
  }));
  let added = 0;
  let updated = 0;

  for (const person of incoming) {
    const existing = people.find(
      (candidate) => candidate.name.toLowerCase() === person.name.toLowerCase(),
    );
    if (!existing) {
      people.push({
        id: `person-${Date.now()}-${people.length}`,
        name: person.name,
        descriptors: [...person.descriptors],
      });
      added++;
      continue;
    }
    let newSamples = 0;
    for (const sample of person.descriptors) {
      const duplicate = existing.descriptors.some(
        (stored) => descriptorDistance(stored, sample) < DUPLICATE_DISTANCE,
      );
      if (!duplicate) {
        existing.descriptors.push(sample);
        newSamples++;
      }
    }
    if (newSamples) updated++;
  }

  return { people, added, updated };
}

/** Kemiripan tertinggi di antara dua orang berbeda; null bila orang < 2. */
export function closestPair(people: Person[]): CrossMatch | null {
  let best: CrossMatch | null = null;
  for (let i = 0; i < people.length; i++) {
    for (let j = i + 1; j < people.length; j++) {
      for (const a of people[i].descriptors) {
        for (const b of people[j].descriptors) {
          const similarity = Math.max(0, 1 - descriptorDistance(a, b));
          if (!best || similarity > best.similarity) {
            best = { a: people[i].name, b: people[j].name, similarity };
          }
        }
      }
    }
  }
  return best;
}

/**
 * Hasil kalibrasi ambang dari data yang tersimpan sendiri: seberapa mirip sampel
 * orang yang sama (genuine) dibanding orang berbeda (impostor).
 */
export interface Calibration {
  /** Kemiripan tertinggi antar orang berbeda; null bila orang < 2. */
  impostorMax: number | null;
  impostorPair: { a: string; b: string } | null;
  /** Kemiripan terendah antar sampel orang yang sama; null bila tak ada yang punya ≥2 sampel. */
  genuineMin: number | null;
  genuineMax: number | null;
  /** Nama orang pemilik sampel yang paling tidak mirip satu sama lain. */
  genuinePerson: string | null;
  /** Orang dengan ≥2 sampel — hanya mereka yang menyumbang angka genuine. */
  peopleWithSamples: number;
  /** Ambang saran (kelipatan 1%); null bila rentang tumpang tindih atau data belum cukup. */
  recommended: number | null;
  /** Genuine terendah ≤ impostor tertinggi: tidak ada ambang yang bisa memisahkan. */
  overlap: boolean;
}

/**
 * Bandingkan kedua sebaran kemiripan untuk menyarankan ambang. Ambang yang baik
 * berada di atas semua pasangan orang berbeda dan tidak melebihi pasangan orang
 * yang sama; bila kedua rentang tumpang tindih, masalahnya sampel, bukan ambang.
 */
export function calibrate(people: Person[]): Calibration {
  const pair = closestPair(people);

  let genuineMin: number | null = null;
  let genuineMax: number | null = null;
  let genuinePerson: string | null = null;
  let peopleWithSamples = 0;

  for (const person of people) {
    const samples = person.descriptors;
    if (samples.length < 2) continue;
    peopleWithSamples++;
    for (let i = 0; i < samples.length; i++) {
      for (let j = i + 1; j < samples.length; j++) {
        const similarity = Math.max(0, 1 - descriptorDistance(samples[i], samples[j]));
        if (genuineMin === null || similarity < genuineMin) {
          genuineMin = similarity;
          genuinePerson = person.name;
        }
        if (genuineMax === null || similarity > genuineMax) genuineMax = similarity;
      }
    }
  }

  const impostorMax = pair ? pair.similarity : null;
  const overlap =
    genuineMin !== null && impostorMax !== null && genuineMin <= impostorMax;
  const recommended =
    genuineMin !== null && impostorMax !== null && !overlap
      ? Math.min(0.9, Math.max(0.4, Math.round(((genuineMin + impostorMax) / 2) * 100) / 100))
      : null;

  return {
    impostorMax,
    impostorPair: pair ? { a: pair.a, b: pair.b } : null,
    genuineMin,
    genuineMax,
    genuinePerson,
    peopleWithSamples,
    recommended,
    overlap,
  };
}
