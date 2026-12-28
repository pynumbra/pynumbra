import { ChevronDown } from "lucide-react";
import type { Ref, SelectHTMLAttributes } from "react";
import { cn } from "@/lib/utils";

export type SelectSize = "sm" | "default";

export interface SelectProps extends Omit<SelectHTMLAttributes<HTMLSelectElement>, "size"> {
  size?: SelectSize;
  selectClassName?: string;
  ref?: Ref<HTMLSelectElement>;
}

const SELECT_SIZE_CLASSES: Record<SelectSize, string> = {
  sm: "h-7 pl-2 pr-6 text-[11px]",
  default: "h-8 pl-2.5 pr-7 text-xs",
};

const CHEVRON_SIZE_CLASSES: Record<SelectSize, string> = {
  sm: "right-1.5 h-3 w-3",
  default: "right-2 h-3.5 w-3.5",
};

export function Select({
  className,
  selectClassName,
  size = "default",
  disabled,
  ref,
  ...props
}: SelectProps) {
  return (
    <div className={cn("relative inline-flex w-full items-center [color-scheme:inherit]", className)}>
      <select
        ref={ref}
        disabled={disabled}
        className={cn(
          "w-full appearance-none rounded-md border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] transition-colors [color-scheme:inherit]",
          "hover:border-[var(--border-strong)] hover:bg-[var(--bg-hover)]",
          "focus-visible:border-[var(--accent)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]",
          "cursor-pointer disabled:cursor-not-allowed disabled:opacity-50 disabled:hover:border-[var(--border-subtle)] disabled:hover:bg-[var(--bg-elevated)]",
          SELECT_SIZE_CLASSES[size],
          selectClassName,
        )}
        {...props}
      />
      <ChevronDown
        aria-hidden="true"
        className={cn(
          "pointer-events-none absolute shrink-0 text-[var(--text-muted)] transition-opacity",
          CHEVRON_SIZE_CLASSES[size],
          disabled && "opacity-40",
        )}
      />
    </div>
  );
}
