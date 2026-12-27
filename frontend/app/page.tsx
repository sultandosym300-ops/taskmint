import { ArrowRight, ChevronRight } from "lucide-react";
import { Brand } from "./brand";
import { StartLink } from "./auth-ui";
import {
  CoreChapter,
  DomainGallery,
  FinalCore,
  MotionPage,
  NeuralFilm,
  Sculpture,
} from "./motion-scene";
import Showcase from "./showcase";

const statement =
  "Great models still have blind spots. TaskMint helps you understand the errors, test the possibilities, and prove what gets better.";
export default function Home() {
  return (
    <MotionPage>
      <header className="site-nav">
        <Brand />
        <nav aria-label="Main navigation">
          <a href="#technology">Technology</a>
          <a href="#studio">Studio</a>
          <a href="/guide/">Documentation</a>
        </nav>
        <StartLink className="nav-sign-in" intent="login">
          Sign in <ChevronRight size={14} />
        </StartLink>
      </header>
      <main id="main">
        <section className="apple-hero" aria-labelledby="hero-title">
          <h1 id="hero-title">TASKMINT</h1>
          <div className="hero-art">
            <Sculpture assembled />
          </div>
          <div className="hero-words">
            <h2>Make intelligence better.</h2>
            <p>Discover weaknesses. Design experiments. Prove improvement.</p>
            <div className="actions">
              <StartLink className="button primary">
                Get Started <ArrowRight size={15} />
              </StartLink>
              <a className="link-button" href="#technology">
                Explore Technology <ChevronRight size={16} />
              </a>
            </div>
          </div>
        </section>
        <section id="problem" className="understanding section-space">
          <h2>
            Better begins
            <br />
            with understanding.
          </h2>
          <p className="reveal-statement">
            {statement.split(" ").map((word, index) => (
              <span key={index}>{word} </span>
            ))}
          </p>
        </section>
        <NeuralFilm />
        <CoreChapter />
        <section className="process-section section-space" id="process">
          <div className="section-heading">
            <h2>
              A question.
              <br />
              An experiment.
              <br />A step forward.
            </h2>
            <p>
              Follow the evidence from a model’s first mistake to its next
              verified improvement.
            </p>
          </div>
          <div className="process-summary">
            <span>Understand the error</span>
            <span>Explore the repair</span>
            <span>Prove the result</span>
          </div>
          <Showcase />
        </section>
        <div className="moving-sequence" aria-hidden="true">
          <div className="sequence-track">
            {[
              "Diagnose. Experiment. Train. Verify.",
              "Diagnose. Experiment. Train. Verify.",
            ].map((text, index) => (
              <span key={index}>{text}</span>
            ))}
          </div>
        </div>
        <section className="possibilities section-space">
          <div className="section-heading">
            <h2>
              A world of possibilities.
              <br />A rigorous way in.
            </h2>
            <p>
              Start with tabular models and rule-based agents. Explore where
              specialized adapters can take the platform next.
            </p>
          </div>
          <DomainGallery />
        </section>
        <section className="studio-feature section-space" id="studio">
          <div className="section-heading">
            <h2>
              Meet your
              <br />
              research workspace.
            </h2>
            <p>Bring your model. Follow each trial. Keep the evidence.</p>
          </div>
          <div className="studio-window">
            <img
              src="/studio-preview.webp"
              width={1440}
              height={900}
              loading="lazy"
              decoding="async"
              alt="A real TaskMint Studio proof report comparing baseline and repaired model losses on held-out synthetic data."
            />
          </div>
          <div className="studio-feature-bottom">
            <p>
              Models, experiments and proof.
              <br />
              One focused workspace.
            </p>
            <StartLink className="button primary" intent="studio">
              Launch Studio <ArrowRight size={15} />
            </StartLink>
          </div>
        </section>
        <FinalCore />
      </main>
      <footer className="site-footer">
        <div className="footer-main">
          <Brand />
          <p>Make intelligence better.</p>
          <div>
            <a href="/guide/">Documentation</a>
            <a href="/guide/#media">Media credits</a>
            <StartLink intent="login">Sign in</StartLink>
          </div>
        </div>
        <p className="footer-note">
          TaskMint supports numeric MLP regression, binary classification and a
          rule-based Agent Lab. Other domains are future adapters.
        </p>
      </footer>
    </MotionPage>
  );
}
