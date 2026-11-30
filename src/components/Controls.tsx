import { ENGINES, type DetectionSettings } from "../lib/faceEngine";
import { RangeField } from "./RangeField";
import { ToggleRow } from "./Switch";

interface Preset {
  label: string;
  patch: Partial<DetectionSettings>;
}

const PRESETS: Preset[] = [
  {
    label: "Akurasi maks",
    patch: {
      engine: "ssd",
      scoreThreshold: 0.35,
      inputSize: 608,
      maxFaces: 64,
      multiScale: true,
      landmarks: true,
      recognize: true,
    },
  },
  {
    label: "Seimbang",
    patch: {
      engine: "ssd",
      scoreThreshold: 0.45,
      inputSize: 512,
      maxFaces: 32,
      multiScale: true,
      landmarks: true,
      recognize: true,
    },
  },
  {
    label: "Cepat",
    patch: {
      engine: "tiny",
      scoreThreshold: 0.5,
      inputSize: 320,
      maxFaces: 16,
      multiScale: false,
      landmarks: false,
      recognize: false,
    },
  },
];

function isActive(settings: DetectionSettings, preset: Preset) {
  return (Object.keys(preset.patch) as (keyof DetectionSettings)[]).every(
    (key) => settings[key] === preset.patch[key],
  );
}

interface ControlsProps {
  settings: DetectionSettings;
  onChange: (patch: Partial<DetectionSettings>) => void;
  disabled: boolean;
}

export function Controls({ settings, onChange, disabled }: ControlsProps) {
  return (
    <section className="card panel">
      <h2>Mesin CNN</h2>

      <div className="engine-list">
        {ENGINES.map((engine) => (
          <button
            key={engine.id}
            type="button"
            className={`engine ${settings.engine === engine.id ? "active" : ""}`}
            onClick={() => onChange({ engine: engine.id })}
          >
            <span className="engine-top">
              <span className="engine-name">{engine.name}</span>
              <span className="engine-tag">{engine.tag}</span>
            </span>
            <small>{engine.description}</small>
          </button>
        ))}
      </div>

      <h2 className="spaced">Parameter</h2>

      <div className="tabs presets">
        {PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            className={isActive(settings, preset) ? "active" : ""}
            onClick={() => onChange(preset.patch)}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <RangeField
        label="Ambang keyakinan"
        display={settings.scoreThreshold.toFixed(2)}
        value={settings.scoreThreshold}
        min={0.1}
        max={0.9}
        step={0.01}
        disabled={disabled}
        onChange={(scoreThreshold) => onChange({ scoreThreshold })}
      />

      <RangeField
        label="Resolusi input (Tiny)"
        display={`${settings.inputSize}px`}
        value={settings.inputSize}
        min={128}
        max={640}
        step={32}
        disabled={disabled || settings.engine !== "tiny"}
        onChange={(inputSize) => onChange({ inputSize })}
        hint={
          settings.engine === "ssd"
            ? "SSD MobileNet memakai input tetap 416×416; ketajaman wajah kecil diatur oleh pemindaian detail."
            : undefined
        }
      />

      <RangeField
        label="Maksimal wajah"
        display={String(settings.maxFaces)}
        value={settings.maxFaces}
        min={1}
        max={64}
        step={1}
        disabled={disabled}
        onChange={(maxFaces) => onChange({ maxFaces })}
      />

      <ToggleRow
        label="Pemindaian detail"
        hint="Foto dipecah jadi ubin agar wajah kecil ikut terdeteksi, lalu digabung dengan NMS."
        on={settings.multiScale}
        onToggle={() => onChange({ multiScale: !settings.multiScale })}
        disabled={disabled}
      />

      <ToggleRow
        label="Landmark 68 titik"
        hint="Deteksi posisi mata, hidung, dan mulut tiap wajah. Sedikit lebih lambat."
        on={settings.landmarks}
        onToggle={() => onChange({ landmarks: !settings.landmarks })}
        disabled={disabled}
      />

      <ToggleRow
        label="Pengenalan wajah"
        hint="Hitung descriptor 128-D agar wajah bisa dicocokkan dengan orang terdaftar."
        on={settings.recognize}
        onToggle={() => onChange({ recognize: !settings.recognize })}
        disabled={disabled}
      />
    </section>
  );
}
