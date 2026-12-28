import { createContext, useContext, type HTMLAttributes, type TdHTMLAttributes, type ThHTMLAttributes } from "react";
import { cn } from "@/lib/utils";

const StickyTableContext = createContext(false);

export interface TableProps extends HTMLAttributes<HTMLTableElement> {
  stickyHeader?: boolean;
  maxHeight?: string;
  containerClassName?: string;
}

export function Table({
  className,
  stickyHeader = false,
  maxHeight,
  containerClassName,
  ...props
}: TableProps) {
  return (
    <StickyTableContext.Provider value={stickyHeader}>
      <div
        className={cn(
          "w-full overflow-x-auto",
          (stickyHeader || maxHeight) && "overflow-y-auto",
          containerClassName,
        )}
        style={maxHeight ? { maxHeight } : undefined}
      >
        <table className={cn("w-full border-collapse text-left text-xs", className)} {...props} />
      </div>
    </StickyTableContext.Provider>
  );
}

export function TableHeader({ className, ...props }: HTMLAttributes<HTMLTableSectionElement>) {
  const sticky = useContext(StickyTableContext);
  return (
    <thead
      className={cn(
        "border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]",
        sticky && "sticky top-0 z-10 shadow-[inset_0_-1px_0_var(--border-subtle)]",
        className,
      )}
      {...props}
    />
  );
}

export function TableBody({ className, ...props }: HTMLAttributes<HTMLTableSectionElement>) {
  return <tbody className={cn("divide-y divide-[var(--border-subtle)]", className)} {...props} />;
}

export function TableRow({ className, ...props }: HTMLAttributes<HTMLTableRowElement>) {
  return (
    <tr
      className={cn("transition-colors hover:bg-[var(--bg-elevated)]/50", className)}
      {...props}
    />
  );
}

export function TableHead({ className, ...props }: ThHTMLAttributes<HTMLTableCellElement>) {
  return <th className={cn("px-3 py-2 font-semibold whitespace-nowrap", className)} {...props} />;
}

export function TableCell({ className, ...props }: TdHTMLAttributes<HTMLTableCellElement>) {
  return <td className={cn("px-3 py-2 align-middle text-[var(--text-primary)]", className)} {...props} />;
}
