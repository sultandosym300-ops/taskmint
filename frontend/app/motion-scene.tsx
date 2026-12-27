"use client";

import dynamic from "next/dynamic";
import { useEffect, useRef, useState } from "react";
import { useGSAP } from "@gsap/react";
import { gsap } from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { ArrowRight, ChevronRight, Pause, Play } from "lucide-react";
import { StartLink } from "./auth-ui";

gsap.registerPlugin(useGSAP, ScrollTrigger);
const Core = dynamic(() => import("./core-view"), { ssr: false });

export function Sculpture({
  amount = 0,
  selected = -1,
  onModule,
  assembled = false,
}: {
  amount?: number;
  selected?: number;
  onModule?: (index: number) => void;
  assembled?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(false);
  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    let visible = false;
    const update = () =>
      setActive(visible && !preference.matches && !document.hidden);
    const observer = new IntersectionObserver(
      ([entry]) => {
        visible = entry.isIntersecting;
        update();
      },
      { rootMargin: "80px" },
    );
    observer.observe(element);
    preference.addEventListener("change", update);
    document.addEventListener("visibilitychange", update);
    return () => {
      observer.disconnect();
      preference.removeEventListener("change", update);
      document.removeEventListener("visibilitychange", update);
    };
  }, []);
  return (
    <div className="sculpture" ref={ref}>
      <div
        className={"core-poster" + (amount > 0.3 ? " exploded" : "")}
        style={
          amount > 0.3 && selected >= 0
            ? { backgroundImage: "url('/core-module-" + selected + ".webp')" }
            : undefined
        }
        aria-hidden="true"
      />
      {active && (
        <Core
          amount={amount}
          selected={selected}
          onModule={onModule}
          assembled={assembled}
        />
      )}
    </div>
  );
}

export function MotionPage({ children }: { children: React.ReactNode }) {
  const root = useRef<HTMLDivElement>(null);
  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add("(prefers-reduced-motion: no-preference)", () => {
        const words = gsap.utils.toArray<HTMLElement>(".reveal-statement span");
        gsap.fromTo(
          words,
          { color: "#86868b" },
          {
            color: "#1d1d1f",
            stagger: 0.06,
            ease: "none",
            scrollTrigger: {
              trigger: ".reveal-statement",
              start: "top 78%",
              end: "bottom 48%",
              scrub: 0.7,
            },
          },
        );
        const film = gsap.utils.toArray<HTMLElement>(".cinema-section");
        film.forEach((element) =>
          gsap.fromTo(
            element.querySelector(".cinema-frame"),
            { scale: 0.88, borderRadius: 32 },
            {
              scale: 1,
              borderRadius: 0,
              ease: "none",
              scrollTrigger: {
                trigger: element,
                start: "top 90%",
                end: "top 12%",
                scrub: 0.8,
              },
            },
          ),
        );
        const cards = gsap.utils.toArray<HTMLElement>(".process-card");
        cards.slice(0, -1).forEach((card, index) => {
          gsap.to(card, {
            scale: 0.94,
            opacity: 0.35,
            filter: "blur(2px)",
            ease: "none",
            scrollTrigger: {
              trigger: cards[index + 1],
              start: "top 85%",
              end: "top 140px",
              scrub: 0.5,
            },
          });
        });
        gsap.to(".sequence-track", {
          xPercent: -22,
          ease: "none",
          scrollTrigger: {
            trigger: ".moving-sequence",
            start: "top bottom",
            end: "bottom top",
            scrub: 1,
          },
        });
        return () => {};
      });
      return () => media.revert();
    },
    { scope: root },
  );
  return (
    <div className="apple-site" ref={root}>
      {children}
    </div>
  );
}

const modules = [
  [
    "Model Inspector",
    "Understand what your model can do.",
    "Read the network, validate its inputs and identify the supported interventions.",
  ],
  [
    "Failure Detective",
    "See where the errors collect.",
    "Compare validation groups and identify associations worth investigating.",
  ],
  [
    "Experiment Brain",
    "Give every experiment a reason.",
    "Prioritize hypotheses using the diagnosis, available budget and relevant repair history.",
  ],
  [
    "Training Engine",
    "Put the hypothesis to work.",
    "Train isolated candidates, watch measured loss and save the strongest validation checkpoint.",
  ],
  [
    "Proof Engine",
    "Let the evidence decide.",
    "Evaluate the selected candidate on held-out examples and check for group regressions.",
  ],
] as const;

export function CoreChapter() {
  const region = useRef<HTMLElement>(null);
  const [progress, setProgress] = useState(0);
  const [override, setOverride] = useState<number>();
  const last = useRef(0);
  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add("(prefers-reduced-motion: no-preference)", () => {
        ScrollTrigger.create({
          trigger: region.current,
          start: () => "top " + (innerWidth < 701 ? 54 : 64) + "px",
          end: () => "+=" + innerHeight * 2.8,
          pin: ".core-stage",
          scrub: 1,
          anticipatePin: 1,
          onUpdate: (self) => {
            if (Math.abs(self.progress - last.current) < 0.005) return;
            setOverride(undefined);
            last.current = self.progress;
            setProgress(self.progress);
          },
        });
      });
      return () => media.revert();
    },
    { scope: region },
  );
  const selected = override ?? Math.min(4, Math.floor(progress * 5));
  const amount = override === undefined ? Math.sin(progress * Math.PI) : 0.92;
  const [name, title, description] = modules[selected];
  return (
    <section id="technology" className="core-chapter" ref={region}>
      <div className="core-stage core-sticky">
        <div className="core-chapter-title">
          <h2>
            One core.
            <br />
            Five ways forward.
          </h2>
        </div>
        <div className="core-product">
          <Sculpture
            amount={amount}
            selected={selected}
            onModule={setOverride}
          />
        </div>
        <div className="core-detail" key={selected}>
          <h3>{name}</h3>
          <p className="core-summary">{title}</p>
          <p>{description}</p>
        </div>
        <div className="module-tabs" aria-label="Core modules">
          {modules.map(([name], index) => (
            <button
              key={name}
              title={name}
              aria-pressed={selected === index}
              onClick={() => setOverride(index)}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}

export function NeuralFilm() {
  const root = useRef<HTMLElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [paused, setPaused] = useState(false);
  const [visible, setVisible] = useState(false);
  const [reduced, setReduced] = useState(false);
  useEffect(() => {
    const element = root.current;
    if (!element) return;
    const preference = matchMedia("(prefers-reduced-motion: reduce)");
    const change = () => setReduced(preference.matches);
    change();
    preference.addEventListener("change", change);
    const observer = new IntersectionObserver(
      ([entry]) => setVisible(entry.isIntersecting),
      { rootMargin: "120px" },
    );
    observer.observe(element);
    return () => {
      observer.disconnect();
      preference.removeEventListener("change", change);
    };
  }, []);
  useEffect(() => {
    const element = video.current;
    if (!element) return;
    if (visible && !paused && !reduced)
      void element.play().catch(() => setPlaying(false));
    else element.pause();
  }, [visible, paused, reduced]);
  function toggle() {
    const element = video.current;
    if (!element) return;
    if (playing) {
      element.pause();
      setPaused(true);
    } else {
      setPaused(false);
      void element.play().catch(() => setPlaying(false));
    }
  }
  return (
    <section className="cinema-section" ref={root} aria-labelledby="film-title">
      <div className="cinema-frame">
        <video
          ref={video}
          poster="/neural-poster.jpg"
          muted
          loop
          playsInline
          preload="none"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          aria-label="Concept animation of a neural network"
        >
          {visible && (
            <>
              <source src="/neural-film.mp4" type="video/mp4" />
              <source src="/neural-film.webm" type="video/webm" />
            </>
          )}
        </video>
        <div className="cinema-shade" />
        <div className="cinema-copy">
          <h2 id="film-title">
            Find the weak point.
            <br />
            Change what comes next.
          </h2>
          <p>A closer look at what intelligence can become.</p>
        </div>
        <button
          className="media-toggle"
          aria-label={
            playing ? "Pause background video" : "Play background video"
          }
          onClick={toggle}
        >
          {playing ? <Pause size={17} /> : <Play size={17} />}
        </button>
      </div>
    </section>
  );
}

const domains = [
  {
    name: "Vision",
    title: "See beyond the prediction.",
    description:
      "Image analysis is a future adapter. It will need domain-specific data, interventions and verification.",
    status: "Planned",
    position: "5%",
  },
  {
    name: "Math",
    title: "Make reasoning measurable.",
    description:
      "Mathematical tasks are a future direction for verifiable model experiments.",
    status: "Planned",
    position: "48%",
  },
  {
    name: "Code",
    title: "Test the way a model solves.",
    description:
      "A coding adapter will need executable checks and an isolated environment.",
    status: "Planned",
    position: "92%",
  },
  {
    name: "Robotics",
    title: "Connect learning to action.",
    description:
      "Physical simulation and robot policies are future research directions.",
    status: "Planned",
    position: "50%",
  },
  {
    name: "Science",
    title: "Start with real measurements.",
    description:
      "Run supported numeric regression and binary classification experiments today.",
    status: "Tabular adapters available",
    position: "9%",
  },
  {
    name: "Agents",
    title: "Practice the rules. Verify the result.",
    description:
      "Explore two deterministic environments with constraint checks, action logs and a measured rule-transfer comparison.",
    status: "Agent Lab available",
    position: "92%",
  },
];
export function DomainGallery() {
  const [selected, setSelected] = useState(0);
  return (
    <div className="domain-accordion" aria-label="Research domains">
      {domains.map((domain, index) => (
        <article
          className={"domain-slice" + (selected === index ? " active" : "")}
          key={domain.name}
        >
          <div
            className="domain-art"
            aria-hidden="true"
            style={{ backgroundPosition: domain.position + " center" }}
          />
          <button
            aria-expanded={selected === index}
            aria-controls={"domain-" + index}
            onClick={() => setSelected(index)}
          >
            {domain.name}
          </button>
          {selected === index && (
            <div className="domain-content" id={"domain-" + index}>
              <h3>{domain.title}</h3>
              <p>{domain.description}</p>
              <p className="domain-status">{domain.status}</p>
              <a href="/guide/">
                Explore adapters <ChevronRight size={15} />
              </a>
            </div>
          )}
        </article>
      ))}
    </div>
  );
}

export function FinalCore() {
  const root = useRef<HTMLElement>(null);
  const [amount, setAmount] = useState(0);
  useGSAP(
    () => {
      const media = gsap.matchMedia();
      media.add("(prefers-reduced-motion: no-preference)", () => {
        const state = { value: 0.65 };
        gsap.to(state, {
          value: 0,
          ease: "none",
          scrollTrigger: {
            trigger: root.current,
            start: "top bottom",
            end: "top 12%",
            scrub: 1,
          },
          onUpdate: () => setAmount(state.value),
        });
      });
      return () => media.revert();
    },
    { scope: root },
  );
  return (
    <section className="closing-scene" ref={root}>
      <div className="closing-art">
        <Sculpture amount={amount} />
      </div>
      <div className="closing-copy">
        <h2>
          Intelligence is not the finish line.
          <br />
          <span>It’s what we improve.</span>
        </h2>
        <StartLink className="button primary">
          Get Started <ArrowRight size={16} />
        </StartLink>
      </div>
    </section>
  );
}
