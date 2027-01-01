import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import type { ToastItem } from "../types/unimate";

interface ToastStackProps {
  toasts: ToastItem[];
  onDismiss: (id: string) => void;
}

export function ToastStack({ toasts, onDismiss }: ToastStackProps) {
  if (toasts.length === 0) return null;

  return (
    <div className="toast-stack" aria-live="polite">
      {toasts.map((t) => (
        <div key={t.id} className={`toast-card ${t.kind}`}>
          <div style={{ flexShrink: 0, marginTop: 1 }}>
            {t.kind === "success" ? (
              <CheckCircle2 size={15} color="var(--status-ok)" />
            ) : t.kind === "error" || t.kind === "warning" ? (
              <AlertCircle
                size={15}
                color={t.kind === "error" ? "var(--status-err)" : "var(--status-warn)"}
              />
            ) : (
              <Info size={15} color="var(--accent-cyan)" />
            )}
          </div>
          <div className="toast-body">
            <div className="toast-title">{t.title}</div>
            <div className="toast-msg">{t.message}</div>
            {t.hints && t.hints.length > 0 && (
              <ul className="toast-hints">
                {t.hints.map((h, i) => (
                  <li key={i}>{h}</li>
                ))}
              </ul>
            )}
          </div>
          <button
            type="button"
            className="toast-close"
            onClick={() => onDismiss(t.id)}
            aria-label="Dismiss notification"
          >
            <X size={13} />
          </button>
        </div>
      ))}
    </div>
  );
}
