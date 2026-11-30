interface SwitchProps {
  on: boolean;
  onToggle: () => void;
  disabled?: boolean;
  label: string;
}

export function Switch({ on, onToggle, disabled, label }: SwitchProps) {
  return (
    <button
      type="button"
      className={`switch ${on ? "on" : ""}`}
      onClick={onToggle}
      disabled={disabled}
      aria-pressed={on}
      aria-label={label}
    />
  );
}

interface ToggleRowProps extends SwitchProps {
  hint?: string;
}

export function ToggleRow({ label, hint, ...switchProps }: ToggleRowProps) {
  return (
    <div className="toggle-row">
      <span className="label">
        {label}
        {hint && <small>{hint}</small>}
      </span>
      <Switch label={label} {...switchProps} />
    </div>
  );
}
