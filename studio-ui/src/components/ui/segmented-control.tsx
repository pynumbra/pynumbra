import { useRef, type KeyboardEvent, type ReactNode } from "react";
import { cn } from "@/lib/utils";

export type SegmentedControlSize = "xs" | "sm" | "default";
export type SegmentedControlMode = "group" | "tablist";

export interface SegmentedControlOption<T extends string> {
  value: T;
  label: ReactNode;
  icon?: ReactNode;
  disabled?: boolean;
  title?: string;
  testId?: string;
  id?: string;
  ariaControls?: string;
  ariaLabel?: string;
  autoFocus?: boolean;
}

export interface SegmentedControlProps<T extends string> {
  options: ReadonlyArray<SegmentedControlOption<T>>;
  value: T;
  onValueChange: (value: T) => void;
  ariaLabel: string;
  mode?: SegmentedControlMode;
  size?: SegmentedControlSize;
  fullWidth?: boolean;
  className?: string;
  testId?: string;
}

const CONTAINER_SIZE_CLASSES: Record<SegmentedControlSize, string> = {
  xs: "min-h-6 p-0.5 rounded",
  sm: "min-h-7 p-0.5 rounded-md",
  default: "min-h-8 p-0.5 rounded-md",
};

const ITEM_SIZE_CLASSES: Record<SegmentedControlSize, string> = {
  xs: "h-[18px] px-1.5 text-[10px] rounded-[3px] gap-1",
  sm: "h-[22px] px-2 text-[11px] rounded-[4px] gap-1",
  default: "h-[26px] px-2.5 text-xs rounded-[4px] gap-1.5",
};

export function SegmentedControl<T extends string>({
  options,
  value,
  onValueChange,
  ariaLabel,
  mode = "group",
  size = "default",
  fullWidth = false,
  className,
  testId,
}: SegmentedControlProps<T>) {
  const buttonRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const isTablist = mode === "tablist";

  const findNextEnabledIndex = (startIndex: number, step: 1 | -1): number => {
    const len = options.length;
    if (len === 0) return -1;
    for (let offset = 1; offset <= len; offset++) {
      const idx = (startIndex + step * offset + len) % len;
      if (!options[idx]?.disabled) return idx;
    }
    return -1;
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    if (!isTablist) return;
    let nextIndex = -1;
    if (event.key === "ArrowRight") {
      nextIndex = findNextEnabledIndex(index, 1);
    } else if (event.key === "ArrowLeft") {
      nextIndex = findNextEnabledIndex(index, -1);
    } else if (event.key === "Home") {
      nextIndex = options.findIndex((opt) => !opt.disabled);
    } else if (event.key === "End") {
      for (let i = options.length - 1; i >= 0; i--) {
        if (!options[i]?.disabled) {
          nextIndex = i;
          break;
        }
      }
    }
    if (nextIndex !== -1) {
      event.preventDefault();
      const target = options[nextIndex];
      if (target) {
        onValueChange(target.value);
        buttonRefs.current[nextIndex]?.focus();
      }
    }
  };

  return (
    <div
      role={isTablist ? "tablist" : "group"}
      aria-label={ariaLabel}
      data-testid={testId}
      className={cn(
        "inline-flex shrink-0 items-center gap-0.5 border border-[var(--border-subtle)] bg-[var(--bg-elevated)]",
        CONTAINER_SIZE_CLASSES[size],
        fullWidth && "flex w-full",
        className,
      )}
    >
      {options.map((opt, index) => {
        const active = opt.value === value;
        const disabled = Boolean(opt.disabled);
        return (
          <button
            key={opt.value}
            ref={(el) => {
              buttonRefs.current[index] = el;
            }}
            id={opt.id}
            type="button"
            role={isTablist ? "tab" : undefined}
            aria-selected={isTablist ? active : undefined}
            aria-pressed={!isTablist ? active : undefined}
            aria-controls={isTablist ? opt.ariaControls : undefined}
            aria-label={opt.ariaLabel}
            tabIndex={isTablist ? (active ? 0 : -1) : undefined}
            data-testid={opt.testId}
            data-autofocus={opt.autoFocus ? "" : undefined}
            disabled={disabled}
            title={opt.title}
            onClick={() => {
              if (!disabled) onValueChange(opt.value);
            }}
            onKeyDown={(e) => handleKeyDown(e, index)}
            className={cn(
              "inline-flex items-center justify-center whitespace-nowrap font-medium transition-colors",
              "focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] focus-visible:z-10",
              ITEM_SIZE_CLASSES[size],
              fullWidth && "flex-1",
              disabled
                ? "cursor-not-allowed text-[var(--text-muted)] opacity-50"
                : active
                  ? "cursor-pointer bg-[var(--accent-muted)] text-[var(--accent-text)] ring-1 ring-inset ring-[var(--accent)]/40"
                  : "cursor-pointer text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]",
            )}
          >
            {opt.icon}
            <span>{opt.label}</span>
          </button>
        );
      })}
    </div>
  );
}
