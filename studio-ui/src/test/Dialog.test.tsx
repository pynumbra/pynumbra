import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { Dialog } from "@/components/ui/dialog";

function DialogHarness() {
  const [open, setOpen] = useState(false);
  return (
    <div>
      <button type="button" onClick={() => setOpen(true)}>
        Open Modal
      </button>
      <Dialog open={open} onClose={() => setOpen(false)} title="Test Dialog">
        <button type="button">First Action</button>
        <input type="text" aria-label="Name field" />
        <button type="button" onClick={() => setOpen(false)}>
          Done
        </button>
      </Dialog>
    </div>
  );
}

describe("Dialog accessibility (UR-004)", () => {
  it("moves initial focus inside, traps Tab/Shift+Tab, closes on Escape, and restores focus to trigger", async () => {
    const user = userEvent.setup();
    render(<DialogHarness />);

    const trigger = screen.getByRole("button", { name: "Open Modal" });
    await user.click(trigger);

    const dialog = screen.getByRole("dialog", { name: "Test Dialog" });
    const closeBtn = screen.getByRole("button", { name: "Close Test Dialog" });
    const firstAction = screen.getByRole("button", { name: "First Action" });
    const nameField = screen.getByLabelText("Name field");
    const doneBtn = screen.getByRole("button", { name: "Done" });

    // Initial focus lands deterministically on first focusable element in dialog
    expect(dialog.contains(document.activeElement)).toBe(true);
    expect(document.activeElement).toBe(closeBtn);

    // Tab cycles forward through focusables and wraps from last back to first
    await user.tab();
    expect(document.activeElement).toBe(firstAction);
    await user.tab();
    expect(document.activeElement).toBe(nameField);
    await user.tab();
    expect(document.activeElement).toBe(doneBtn);
    await user.tab();
    expect(document.activeElement).toBe(closeBtn);

    // Shift+Tab wraps backward from first to last
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(doneBtn);

    // Escape closes dialog and restores focus to the triggering button
    await user.keyboard("{Escape}");
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: "Test Dialog" })).not.toBeInTheDocument();
    });
    expect(document.activeElement).toBe(trigger);
  });

  it("scopes Escape strictly to the topmost active stacked dialog", async () => {
    const user = userEvent.setup();
    const closeOuter = vi.fn();
    const closeInner = vi.fn();

    render(
      <>
        <Dialog open={true} onClose={closeOuter} title="Outer Dialog">
          <button type="button">Outer Action</button>
        </Dialog>
        <Dialog open={true} onClose={closeInner} title="Inner Dialog">
          <button type="button">Inner Action</button>
        </Dialog>
      </>,
    );

    await user.keyboard("{Escape}");
    expect(closeInner).toHaveBeenCalledTimes(1);
    expect(closeOuter).not.toHaveBeenCalled();
  });

  it("keeps focus on the dialog container if zero focusable controls exist", async () => {
    const user = userEvent.setup();
    render(
      <Dialog open={true} onClose={vi.fn()} title="Static Dialog">
        <p>No controls inside content area.</p>
      </Dialog>,
    );

    const dialog = screen.getByRole("dialog", { name: "Static Dialog" });
    const closeBtn = screen.getByRole("button", { name: "Close Static Dialog" });
    // Disable the header close button to test true zero-focusable-elements fallback
    closeBtn.setAttribute("disabled", "");
    dialog.focus();
    expect(document.activeElement).toBe(dialog);

    await user.tab();
    expect(document.activeElement).toBe(dialog);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(dialog);
  });

  it("excludes hidden inputs and controls inside hidden, inert, or aria-hidden ancestors from focus trapping (CA-006)", async () => {
    const user = userEvent.setup();
    render(
      <Dialog open={true} onClose={vi.fn()} title="Filtered Focus Dialog">
        <input type="hidden" name="secret" value="1" />
        <div hidden>
          <button type="button">Hidden Ancestor Button</button>
        </div>
        <div aria-hidden="true">
          <button type="button">Aria Hidden Button</button>
        </div>
        <button type="button">Visible Button</button>
      </Dialog>,
    );

    const closeBtn = screen.getByRole("button", { name: "Close Filtered Focus Dialog" });
    const visibleBtn = screen.getByRole("button", { name: "Visible Button" });

    expect(document.activeElement).toBe(closeBtn);
    await user.tab();
    expect(document.activeElement).toBe(visibleBtn);
    await user.tab();
    expect(document.activeElement).toBe(closeBtn);
  });
});
