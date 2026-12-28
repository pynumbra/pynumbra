import { cva, type VariantProps } from "class-variance-authority";
import type { ButtonHTMLAttributes } from "react";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center whitespace-nowrap font-medium transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] focus-visible:ring-offset-1 focus-visible:ring-offset-[var(--bg-surface)] disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer",
  {
    variants: {
      variant: {
        default:
          "bg-[var(--accent)] text-[var(--accent-fg)] border border-transparent hover:brightness-105 active:brightness-95 disabled:hover:brightness-100",
        secondary:
          "bg-[var(--bg-elevated)] text-[var(--text-primary)] border border-[var(--border-subtle)] hover:bg-[var(--bg-hover)] hover:border-[var(--border-strong)] disabled:hover:bg-[var(--bg-elevated)] disabled:hover:border-[var(--border-subtle)]",
        ghost:
          "text-[var(--text-secondary)] border border-transparent hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)] disabled:hover:bg-transparent disabled:hover:text-[var(--text-secondary)]",
        outline:
          "bg-transparent text-[var(--text-primary)] border border-[var(--border-strong)] hover:bg-[var(--bg-elevated)] disabled:hover:bg-transparent",
      },
      size: {
        xs: "h-6 px-2 gap-1 rounded text-[10px]",
        sm: "h-7 px-2.5 gap-1.5 rounded-md text-[11px]",
        default: "h-8 px-3 gap-1.5 rounded-md text-xs",
        md: "h-8 px-3 gap-1.5 rounded-md text-xs",
        icon: "h-8 w-8 p-0 rounded-md",
        "icon-sm": "h-7 w-7 p-0 rounded-md",
      },
    },
    defaultVariants: {
      variant: "secondary",
      size: "default",
    },
  },
);

export interface ButtonProps
  extends ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export function Button({
  className,
  variant,
  size,
  type = "button",
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  );
}
