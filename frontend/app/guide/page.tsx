import { ArrowRight } from "lucide-react";
import { Brand } from "../brand";

const example = {
  version: "taskmint.mlp/1",
  task: "regression",
  features: ["length"],
  mean: [0],
  scale: [1],
  layers: [{ weights: [[1]], bias: [0] }],
};
export default function Guide() {
  return (
    <div className="guide">
      <header className="site-nav">
        <Brand />
        <a className="button primary" href="/studio/">
          Launch Studio <ArrowRight size={15} />
        </a>
      </header>
      <main id="main" className="guide-inner stack">
        <h1>Integration guide</h1>
        <h2>Connect a numeric model</h2>
        <p>
          Export a feed-forward network with up to two ReLU hidden layers and
          one output. Weights are input-by-output. Each layer’s bias length
          equals its output width. Input normalization uses (x − mean) / scale.
          Regression applies the optional target_scale and target_mean after the
          linear output. Binary classification applies sigmoid.
        </p>
        <pre>{JSON.stringify(example, null, 2)}</pre>
        <p>
          Provide a UTF-8 CSV with matching numeric feature names, a target
          column, and an optional group column. Use independent labels and at
          least 80 rows. Classification targets are 0 and 1. Input feature
          duplicates stay in the same partition.
        </p>
        <div className="actions">
          <a
            className="button secondary"
            href="/api/v1/samples/regression/model"
          >
            Example JSON
          </a>
          <a
            className="button secondary"
            href="/api/v1/samples/regression/dataset"
          >
            Example CSV
          </a>
        </div>
        <h2>Run and reproduce an experiment</h2>
        <p>
          Register the model and dataset in Studio. Choose a primary loss, epoch
          and trial budget, seed, and group loss tolerance. Track the worker in
          Live Training. The selected checkpoint is evaluated once on held-out
          rows. Proof Reports includes the chosen intervention, resource usage,
          hashes, seed and paired interval.
        </p>
        <h2>Core assembly film</h2>
        <p>
          This silent CGI study shows the five stages of the Core as it opens
          and reassembles. Use the live Studio to see actual training data.
        </p>
        <video
          className="core-film"
          controls
          preload="none"
          poster="/core.webp"
          aria-label="Silent CGI animation of the Core assembly"
        >
          <source src="/core-motion.webm" type="video/webm" />
        </video>
        <h2 id="media">Media credits</h2>
        <p>
          The neural network film is by Nicola Narracci on Pexels, used as
          concept imagery under the Pexels license. The Core geometry, assembly
          animation and domain illustration were made for TaskMint. Studio
          previews show a recorded synthetic experiment.
        </p>
        <p>
          <a
            href="https://www.pexels.com/video/abstract-neural-network-animation-40055307/"
            target="_blank"
            rel="noreferrer"
          >
            Original neural film
          </a>
          {" � "}
          <a
            href="https://www.pexels.com/license/"
            target="_blank"
            rel="noreferrer"
          >
            Pexels license
          </a>
        </p>
        <h2>Accounts and sessions</h2>
        <p>
          Create an account to use Studio. Accounts, sessions and experiments
          are stored in the local SQLite database. Signing out revokes the
          browser session. Updating a password revokes the account�s other
          sessions. A local administrator explicitly assigns the workspace
          created before authentication was added.
        </p>
        <p>
          Email verification and password recovery need a configured delivery
          service in a future production setup.
        </p>
        <h2>Extend an adapter</h2>
        <p>
          Implement a strict artifact schema, an inference method and a dataset
          parser in the adapters package. Keep train-only preprocessing and use
          validation for selection. Register task metrics and extend the worker
          dispatch, verification and API metadata together. Add tests for
          malformed artifacts, duplicate-aware separation, reconstructable
          checkpoints and negative proof outcomes.
        </p>
        <p>
          See the SQLite and subprocess boundaries in docs/ARCHITECTURE.md and
          the evaluation method in docs/RESEARCH_METHOD.md in the local source.
        </p>
        <div className="actions">
          <a className="button primary" href="/api/v1/schema">
            OpenAPI JSON <ArrowRight size={15} />
          </a>
          <a href="/studio/" className="button secondary">
            Open Studio
          </a>
        </div>
      </main>
    </div>
  );
}
