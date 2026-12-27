# Reproducible demonstration

Run the local engine through `Start TaskMint.cmd`; register a local account. Existing unowned legacy records remain quarantined rather than being given to the first new account. Use the full CPU dependency installation for the CNN, Transformer and optional language model. The wine/physics demonstrations work with base dependencies.

## A. A task becomes a usable model

1. Open Studio → Workspace → Create AI. The default request asks in Russian for wine classification from chemical features.
2. Press **Build training plan**. Inspect the real task, metric, data source, architecture candidates and budget. This is a validated catalog plan, not a promise to support any task.
3. Press **Create and train AI**. Real worker events record data preparation, three logistic-regression candidates, validation-only selection, the frozen candidate and one held-out check.
4. Read measured baseline/candidate metrics. Download **AI bundle**. Extract it and run its `predict.py` using the included example and instructions; this does not require the TaskMint service.
5. Try the scenario selector for handwritten digits, SMS spam, two spoken digits or NOAA CO2 forecasting. Initial public-data/model downloads are explicit scenario work. The small audio study has one speaker; forecasting evidence is descriptive under temporal dependence. If a gate does not confirm improvement, the selected export retains the baseline, and a separate explicitly unconfirmed trained-candidate export remains available.

The optional local language planner requires an explicit roughly270MB model preparation once and stays off by default. It can suggest only a validated adapter for unmatched requests. It is not needed for the default demonstration and does not contact a remote inference API.

## B. A previously trained controller drives fresh physics

1. Open Agents → Physical Worlds. Press **Load published controller demo**. The interface explicitly labels this as a previously trained fixed-strategy checkpoint, training seed11; importing it performs no new training.
2. Press **Run trained policy**. Each action is computed by that controller from new MuJoCo observations. The displayed body position, reward, collisions and energy come from actual physics; there is no recorded path or action sequence.
3. Pause playback. Change friction, mass, noise, obstacles or terrain family, then **Apply changes and reset**. This generates a new physical world; it does not pretend to hot-edit an existing episode. Run the same controller to observe the changed behavior.
4. Start **Train local policy**, with an explicit step budget. Fixed training is the default; adaptive and randomized programs are optional research comparisons. Watch measured progress, cancel at a checkpoint, or continue a paused run with a larger total step budget.
5. Download policy and inference code. The numeric controller requires NumPy only; MuJoCo is needed to reproduce its physical observations, not to load its weights.

Expect seconds to tens of seconds for these small CPU tasks after caches are warm; actual times depend on hardware and concurrent work. Published timing fields are in the raw reports rather than a scripted countdown. General robot, drone, road and manipulation control are unsupported.

## C. Improve an uploaded model

Open Workspace → Improve Model. Load the clearly labeled generated regression example, or upload a supported numeric model JSON and labeled CSV. Set metric, total budget, risk/group tolerance and permitted interventions; memory and scientist advice are optional. Press **Improve Model**, then inspect actual diagnostics, decisions and proof. The original model remains downloadable. Own final-test examples cannot be reused for another search through reordering or changing the seed.

Repair Memory Explorer shows genuine reserved-control evidence and why it cannot transfer. An empty or inconclusive memory is an expected truthful state, not an invitation to fabricate a successful example.
