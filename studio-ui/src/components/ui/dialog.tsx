import { X } from "lucide-react";
import { useEffect, useRef, type ReactNode } from "react";
import { cn } from "@/lib/utils";
import { Button } from "./button";

export interface DialogProps {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: string;
  children: ReactNode;
  footer?: ReactNode;
  className?: string;
  variant?: "modal" | "drawer";
}

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  'input:not([disabled]):not([type="hidden"])',
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
].join(",");

// Track stacked open dialogs so Escape and Tab scoping affect only the topmost active dialog.
const activeDialogStack: symbol[] = [];

function isElementReachable(el: HTMLElement, container: HTMLElement): boolean {
  if (el.hasAttribute("disabled") || el.matches(":disabled")) {
    return false;
  }
  let node: HTMLElement | null = el;
  while (node && node !== container) {
    if (
      node.hidden ||
      node.hasAttribute("hidden") ||
      node.hasAttribute("inert") ||
      node.getAttribute("aria-hidden") === "true"
    ) {
      return false;
    }
    node = node.parentElement;
  }
  return true;
}

function getFocusableElements(container: HTMLElement): HTMLElement[] {
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter((el) =>
    isElementReachable(el, container),
  );
}

export function Dialog({
  open,
  onClose,
  title,
  description,
  children,
  footer,
  className,
  variant = "modal",
}: DialogProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!open) return;

    const dialogId = Symbol("dialog");
    activeDialogStack.push(dialogId);

    const previouslyFocused = document.activeElement;
    previousFocusRef.current =
      previouslyFocused instanceof HTMLElement ? previouslyFocused : null;

    const container = dialogRef.current;
    if (container) {
      const preferred = container.querySelector<HTMLElement>("[data-autofocus]");
      const focusable = getFocusableElements(container);
      const initialTarget = preferred ?? focusable[0] ?? container;
      initialTarget.focus();
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (activeDialogStack[activeDialogStack.length - 1] !== dialogId) {
        return;
      }

      if (event.key === "Escape") {
        event.preventDefault();
        event.stopPropagation();
        onCloseRef.current();
        return;
      }

      if (event.key === "Tab") {
        const activeContainer = dialogRef.current;
        if (!activeContainer) return;

        const focusable = getFocusableElements(activeContainer);
        if (focusable.length === 0) {
          event.preventDefault();
          activeContainer.focus();
          return;
        }

        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (!first || !last) return;

        const current = document.activeElement;
        const currentIndex =
          current instanceof HTMLElement ? focusable.indexOf(current) : -1;
        event.preventDefault();
        if (currentIndex === -1) {
          (event.shiftKey ? last : first).focus();
          return;
        }
        const nextIndex = event.shiftKey
          ? (currentIndex - 1 + focusable.length) % focusable.length
          : (currentIndex + 1) % focusable.length;
        focusable[nextIndex]?.focus();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      const idx = activeDialogStack.lastIndexOf(dialogId);
      if (idx !== -1) {
        activeDialogStack.splice(idx, 1);
      }
      const restoreTarget = previousFocusRef.current;
      previousFocusRef.current = null;
      if (restoreTarget && restoreTarget.isConnected) {
        restoreTarget.focus();
      }
    };
  }, [open]);

  if (!open) return null;

  return (
    <div
      className={cn(
        "fixed inset-0 z-50 flex",
        variant === "drawer"
          ? "justify-end bg-black/50 backdrop-blur-[1px]"
          : "items-center justify-center bg-black/60 p-4 backdrop-blur-[1px]",
      )}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) {
          onClose();
        }
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        className={cn(
          "flex flex-col border border-[var(--border-strong)] bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-2xl focus:outline-none",
          variant === "drawer"
            ? "h-full w-full max-w-md border-y-0 border-r-0"
            : "max-h-[88vh] w-full max-w-3xl rounded-lg overflow-hidden",
          className,
        )}
      >
        <div className="flex items-start justify-between gap-3 border-b border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-3">
          <div className="min-w-0">
            <h2 className="break-words text-sm font-semibold text-[var(--text-primary)]">
              {title}
            </h2>
            {description ? (
              <p className="mt-0.5 text-[11px] text-[var(--text-secondary)]">
                {description}
              </p>
            ) : null}
          </div>
          <Button
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label={`Close ${title}`}
            className="shrink-0"
          >
            <X className="h-4 w-4" />
          </Button>
        </div>
        <div className="flex-1 overflow-y-auto p-4">{children}</div>
        {footer ? (
          <div className="shrink-0 border-t border-[var(--border-subtle)] bg-[var(--bg-elevated)] px-4 py-2.5">
            {footer}
          </div>
        ) : null}
      </div>
    </div>
  );
}
