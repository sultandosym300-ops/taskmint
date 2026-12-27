"use client";

import { useEffect, useState } from "react";
import { ArrowRight, Check, ChevronRight } from "lucide-react";
import { fmt } from "./api";
import { StartLink } from "./auth-ui";

type Evidence = {
  groups: { group: string; baseline: number }[];
  trials: { method: string; validation_loss: number; best_epoch: number }[];
  baseline: number;
  candidate: number;
  interval: number[];
  testRows: number;
  metric: string;
  trace: { epoch: number; loss: number }[];
};
export default function Showcase() {
  const [data, setData] = useState<Evidence>();
  useEffect(() => {
    const controller = new AbortController();
    void fetch("/showcase.json", { signal: controller.signal })
      .then((response) => response.json())
      .then(setData)
      .catch(() => {});
    return () => controller.abort();
  }, []);
  return (
    <div className="process-stack">
      <article className="process-card diagnose-card">
        <div className="process-copy">
          <h3>
            Understand
            <br />
            the error.
          </h3>
          <p>
            Look closer than a single average. Diagnose the groups where your
            model needs the most help.
          </p>
        </div>
        <div className="process-visual slice-preview">
          <div className="visual-title">
            Validation groups <span>Baseline loss</span>
          </div>
          {data?.groups.map((group) => (
            <div className="slice-row" key={group.group}>
              <span>{group.group}</span>
              <div className="slice-bar">
                <i
                  style={{
                    width:
                      (group.baseline /
                        Math.max(...data.groups.map((g) => g.baseline))) *
                        100 +
                      "%",
                  }}
                />
              </div>
              <strong>{fmt(group.baseline)}</strong>
            </div>
          ))}
          <p>Compare error patterns before choosing an intervention.</p>
        </div>
      </article>
      <article className="process-card experiment-card">
        <div className="process-copy">
          <h3>
            Give every
            <br />
            trial a reason.
          </h3>
          <p>
            Explore different interventions, train real candidates, and select
            on validation data.
          </p>
        </div>
        <div className="process-visual experiment-preview">
          <div className="visual-title">
            Experiment Lab <span>Validation loss</span>
          </div>
          {data?.trials.map((trial, index) => (
            <div className="trial-line" key={trial.method}>
              <span>
                <i className={"trial-dot dot-" + index} />
                {trial.method}
              </span>
              <strong>{fmt(trial.validation_loss)}</strong>
              <Check size={15} />
            </div>
          ))}
          <div
            className="epoch-trace"
            role="img"
            aria-label="Recorded validation loss across training epochs"
          >
            {data?.trace.map((point, index) => (
              <i
                key={index}
                style={{
                  height:
                    15 +
                    (point.loss / Math.max(...data.trace.map((p) => p.loss))) *
                      75 +
                    "%",
                }}
              />
            ))}
          </div>
        </div>
      </article>
      <article className="process-card proof-card">
        <div className="process-copy">
          <h3>
            Let the
            <br />
            evidence decide.
          </h3>
          <p>
            Open the held-out test after selecting a candidate. Check the
            improvement and every supported group.
          </p>
          <StartLink className="text-link" intent="studio">
            See it in Studio <ChevronRight size={16} />
          </StartLink>
        </div>
        <div className="process-visual proof-preview">
          <div className="visual-title">
            Proof Engine <span>{data?.testRows ?? "—"} held-out rows</span>
          </div>
          <div className="proof-pair">
            <div>
              <span>Baseline MAE</span>
              <strong>{data ? fmt(data.baseline) : "—"}</strong>
            </div>
            <ArrowRight size={22} />
            <div>
              <span>Candidate MAE</span>
              <strong>{data ? fmt(data.candidate) : "—"}</strong>
            </div>
          </div>
          <div className="proof-confirm">
            <Check size={15} />
            <span>Improvement verified</span>
          </div>
          <p>
            Paired 95% gain interval{" "}
            {data ? data.interval.map(fmt).join(" – ") : "—"}.
          </p>
        </div>
      </article>
      <p className="evidence-caption">
        Measured on TaskMint’s reproducible synthetic regression example.
        Results depend on the model and data.
      </p>
    </div>
  );
}
