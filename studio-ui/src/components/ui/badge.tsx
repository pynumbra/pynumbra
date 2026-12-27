import { cva, type VariantProps } from "class-variance-authority";
import type { HTMLAttributes } from "react";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium tracking-wide whitespace-nowrap",
  {
    variants: {
      variant: {
        neutral:
          "bg-[var(--badge-neutral-bg)] text-[var(--badge-neutral-text)] border-[var(--badge-neutral-border)]",
        info:
          "bg-[var(--sem-info-bg)] text-[var(--sem-info-text)] border-[var(--sem-info-border)]",
        warning:
          "bg-[var(--sem-warning-bg)] text-[var(--sem-warning-text)] border-[var(--sem-warning-border)]",
        error:
          "bg-[var(--sem-error-bg)] text-[var(--sem-error-text)] border-[var(--sem-error-border)]",
        pass:
          "bg-[var(--sem-pass-bg)] text-[var(--sem-pass-text)] border-[var(--sem-pass-border)]",
      },
    },
    defaultVariants: {
      variant: "neutral",
    },
  },
);

export interface BadgeProps
  extends HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

export function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}
