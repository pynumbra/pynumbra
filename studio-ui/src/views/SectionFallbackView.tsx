import { ChevronDown, ChevronRight, Layers } from "lucide-react";
import { useEffect, useState } from "react";
import { fetchSectionPayload } from "@/lib/api";
import type { NavSectionId } from "@/lib/types";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";

interface EndpointDescriptor {
  label: string;
  url: string;
}

const SECTION_META: Record<
  Exclude<NavSectionId, "overview">,
  {
    title: string;
    milestone: string;
    description: string;
    imagingOnly?: boolean;
    endpoints: EndpointDescriptor[];
  }
> = {
  mpr: {
    title: "3-View MPR",
    milestone: "Milestone 3",
    description:
      "Orthogonal axial/coronal/sagittal HTML5 canvas viewer with LPS physical readouts, overlays, and mask switching.",
    imagingOnly: true,
    endpoints: [{ label: "Overview", url: "/api/overview" }],
  },
  neural: {
    title: "Neural Explorer",
    milestone: "Milestone 3",
    description:
      "Interactive executed graph tracing, channel diagnostics/ablation, and occlusion sensitivity probes.",
    imagingOnly: true,
    endpoints: [
      { label: "Executed Graph", url: "/api/graph" },
      { label: "Channels", url: "/api/channels" },
      { label: "Interventions", url: "/api/interventions" },
    ],
  },
  cohort: {
    title: "Cohort & Integrity",
    milestone: "Milestone 2",
    description:
      "Cohort evaluation summary, leakage/integrity checks, subgroup distributions, and sample preview table.",
    endpoints: [
      { label: "Cohort Evaluation", url: "/api/cohort" },
      { label: "Tabular Cohort", url: "/api/tabular" },
    ],
  },
  analytics: {
    title: "Survival & Analytics",
    milestone: "Milestone 2",
    description:
      "Kaplan–Meier curves, calibration, decision curves, DVH metrics, and external validation payloads.",
    endpoints: [{ label: "Analytics", url: "/api/analytics" }],
  },
  discovery: {
    title: "Discovery & NLP",
    milestone: "Milestone 3",
    description:
      "Failure mode discovery clusters, representation PCA points, modality coverage, and clinical NLP audit.",
    endpoints: [
      { label: "Discovery", url: "/api/discovery" },
      { label: "NLP Audit", url: "/api/nlp" },
    ],
  },
  models: {
    title: "Models & Provenance",
    milestone: "Milestone 3",
    description:
      "Registered adapters, checkpoint comparison payloads, and deterministic run manifests.",
    endpoints: [
      { label: "Workspace Status", url: "/api/workspace/status" },
      { label: "Checkpoint Comparison", url: "/api/comparison" },
      { label: "Run Manifests", url: "/api/manifests" },
    ],
  },
};

export interface SectionFallbackViewProps {
  section: Exclude<NavSectionId, "overview">;
  hasImaging: boolean;
  refreshToken: number;
  onOpenLoadData: () => void;
}

interface LoadedEndpoint {
  label: string;
  url: string;
  data: unknown;
  error: string | null;
}

function summarizePayloadKeys(data: unknown): string[] {
  if (Array.isArray(data)) return [`${data.length} items`];
  if (data && typeof data === "object") {
    return Object.entries(data as Record<string, unknown>)
      .filter(([, val]) => val !== null && val !== undefined)
      .map(([key]) => key);
  }
  return [];
}

export function SectionFallbackView({
  section,
  hasImaging,
  refreshToken,
  onOpenLoadData,
}: SectionFallbackViewProps) {
  const meta = SECTION_META[section];
  const [results, setResults] = useState<LoadedEndpoint[]>([]);
  const [loading, setLoading] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});

  useEffect(() => {
    if (meta.imagingOnly && !hasImaging) {
      setResults([]);
      setLoading(false);
      return;
    }
    let cancelled = false;
    setLoading(true);
    Promise.all(
      meta.endpoints.map(async (ep): Promise<LoadedEndpoint> => {
        try {
          const data = await fetchSectionPayload(ep.url);
          return { label: ep.label, url: ep.url, data, error: null };
        } catch (err) {
          return {
            label: ep.label,
            url: ep.url,
            data: null,
            error: err instanceof Error ? err.message : "Failed to load endpoint.",
          };
        }
      }),
    )
      .then((loaded) => {
        if (!cancelled) {
          setResults(loaded);
          setLoading(false);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [section, hasImaging, refreshToken, meta]);

  if (meta.imagingOnly && !hasImaging) {
    return (
      <div className="space-y-4">
        <div className="flex items-center gap-2">
          <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
            {meta.title}
          </h1>
          <Badge variant="neutral">Imaging unavailable</Badge>
        </div>
        <Card>
          <CardContent className="flex flex-col items-start gap-3 p-6">
            <div className="flex items-center gap-2 text-xs font-medium text-[var(--text-primary)]">
              <Layers className="h-4 w-4 text-[var(--text-muted)]" />
              <span>No spatial imaging volumes in active session</span>
            </div>
            <p className="max-w-xl text-xs text-[var(--text-secondary)]">
              This workspace is currently in tabular-only mode. Load a local DICOM study or
              switch to a synthetic imaging preset to inspect {meta.title}.
            </p>
            <Button variant="default" size="sm" onClick={onOpenLoadData}>
              Load Imaging Data
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-lg font-semibold tracking-tight text-[var(--text-primary)]">
              {meta.title}
            </h1>
            <Badge variant="neutral">{meta.milestone} Preview</Badge>
          </div>
          <p className="mt-1 text-xs text-[var(--text-secondary)]">{meta.description}</p>
        </div>
      </div>

      {loading ? (
        <Card>
          <CardContent className="p-6 text-xs text-[var(--text-secondary)]">
            Loading backend payloads…
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-3">
          {results.map((item) => {
            const keys = summarizePayloadKeys(item.data);
            const isEmpty = item.data === null || (Array.isArray(item.data) && item.data.length === 0);
            const isOpen = Boolean(expanded[item.url]);
            return (
              <Card key={item.url}>
                <CardHeader>
                  <div className="flex items-center gap-2 min-w-0">
                    <CardTitle>{item.label}</CardTitle>
                    <code className="text-[10px] text-[var(--text-muted)]">{item.url}</code>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge variant={item.error ? "error" : "neutral"}>
                      {item.error ? "Unavailable" : isEmpty ? "Empty" : "Loaded"}
                    </Badge>
                    {!isEmpty && !item.error ? (
                      <Button
                        variant="ghost"
                        size="sm"
                        onClick={() =>
                          setExpanded((prev) => ({ ...prev, [item.url]: !isOpen }))
                        }
                      >
                        {isOpen ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                        {isOpen ? "Hide JSON" : "Inspect JSON"}
                      </Button>
                    ) : null}
                  </div>
                </CardHeader>
                <CardContent className="space-y-2">
                  {item.error ? (
                    <p className="text-xs text-[var(--sem-error-text)]">{item.error}</p>
                  ) : isEmpty ? (
                    <p className="text-xs text-[var(--text-secondary)]">
                      No data present in active session for this section.
                    </p>
                  ) : (
                    <>
                      <div className="flex flex-wrap gap-1.5">
                        {keys.slice(0, 12).map((k) => (
                          <Badge key={k} variant="neutral" className="font-mono text-[10px]">
                            {k}
                          </Badge>
                        ))}
                        {keys.length > 12 ? (
                          <Badge variant="neutral" className="tabular-nums text-[10px]">
                            +{keys.length - 12} more
                          </Badge>
                        ) : null}
                      </div>
                      {isOpen ? (
                        <pre className="mt-2 max-h-96 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-canvas)] p-3 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                          {JSON.stringify(item.data, null, 2)}
                        </pre>
                      ) : null}
                    </>
                  )}
                </CardContent>
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
