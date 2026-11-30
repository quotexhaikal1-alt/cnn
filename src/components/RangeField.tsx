interface RangeFieldProps {
  label: string;
  display: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disabled: boolean;
  onChange: (value: number) => void;
  hint?: string;
}

export function RangeField({
  label,
  display,
  value,
  min,
  max,
  step,
  disabled,
  onChange,
  hint,
}: RangeFieldProps) {
  return (
    <div className="field">
      <div className="field-top">
        <span>{label}</span>
        <b>{display}</b>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(event) => onChange(Number(event.target.value))}
      />
      {hint && <small className="field-hint">{hint}</small>}
    </div>
  );
}
