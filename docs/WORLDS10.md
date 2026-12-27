# Procedural physical worlds and learned navigation

TaskMint 10 adds **actual headless MuJoCo rigid-body simulation**, independent of
the older symbolic tool worlds. The browser receives simulated body positions,
velocities, contacts, rewards, and actions from each physics step. It does not
replay a prerecorded path. One normalized two-component action applies planar
forces to a sliding spherical rigid body; gravity, mass, damping, contact and
friction determine the resulting motion. Units are meters, kilograms, seconds.
Each control interval integrates five 0.01-second MuJoCo steps.

## Supported scope

The shared ground-navigation controller has four procedural scene families:

* **Warehouse:** shelf-shaped obstacles and a reserved navigable corridor.
* **Maze:** partition walls with corridor openings, rather than a perfect maze
  or an arbitrary building generator.
* **Rough terrain:** physical low blocks under the body, plus obstacles.
* **Mobile robot:** randomly placed obstacle boxes.

These are genuinely distinct generated geometry distributions with the same
two-force dynamics and observation contract. They are not simulations of wheels,
legs, articulated manipulators, commercial logistics operations, autonomous road
vehicles, or drones. Flight, grasping, road driving and safety-critical deployment
are explicitly unsupported. The deterministic text planner selects only these
bounded families. It never executes text, model-generated code, uploaded XML, or
user-selected files. WorldSpec forbids unknown fields and nonfinite numbers.

The 16 sensor inputs are normalized goal displacement, planar velocity, eight
MuJoCo ray distances, friction, mass, terrain height and a constant bias. Sensor
noise is sampled by the seeded simulation. Geometry, goals, obstacles, friction,
mass, noise, terrain height and maximum episode duration are validated controls.
Reward measures real goal-distance progress minus time, force-use and collision
penalties, plus a goal reward. `collisions` counts control intervals with a
non-ground contact, including contact with raised terrain; it is not a count of
unique obstacle objects or damage events.

## Learning and adaptive curriculum

The learner is a deliberately small **linear Gaussian PPO actor and linear
critic** implemented with numeric NumPy arrays. It collects real transitions,
computes generalized advantage estimates, updates a clipped PPO surrogate and
fits the value baseline. Exploration uses a Gaussian latent force with tanh
action squashing. No hand-coded path planner supplies the policy's actions.
This is a limited controller, not a universal embodied foundation model.

The product defaults to the fixed strategy, which uses the requested condition.
Adaptive curriculum is an explicit opt-in because superiority was not established.
Random curriculum randomizes
goal distance. Domain randomization samples nominal, heavy, slippery, noisy, and
rough conditions. Adaptive curriculum evaluates those conditions on validation
worlds, targets the lowest-return condition and adjusts goal distance using
validation success. All four receive the same training interaction budget and
validation episode allocation. Actual validation steps vary when an episode
finishes early and are reported separately. Adaptive validation uses its current
curriculum distance; final testing always uses the requested target distance.

Training scene seeds are below one million; curriculum validation seeds are
between one and 1.5 million; Core model-adoption validation uses a dedicated bank
near 1.5 million; final-test seeds are above two million. Final test results never
select curriculum conditions or train/select a different candidate. Future Core
jobs freeze one candidate and its numeric SHA-256 before validation and final
testing. Validation gain is necessary but insufficient for promotion: a separate
six-seed by five-condition final bank may reject the frozen candidate and retain
the original. There is no post-test candidate search or retraining.

The promotion gate resamples paired **world-seed clusters**, keeping each seed's
five conditions together, using 4,000 bootstrap draws and requiring the 95%
percentile interval's lower return-gain bound to exceed zero. It also requires
at least six seeds and per-condition success not to decrease; condition mean
return may not fall by more than the predeclared maximum of 0.25 reward units or
5% of the baseline's absolute return. These condition guards are descriptive,
not simultaneous confidence guarantees. Six generated seeds support only a
conditional exploratory gate, not general superiority or real-world safety.
`final_test_used_for_selection=false` means no candidate selection/search;
`final_test_used_for_promotion=true` explicitly records the rejection-capable
independent promotion check. Historical benchmark files remain unchanged.

Checkpoints preserve policy/critic arrays, generator state, completed interaction
count, validation history and curriculum state as atomic numeric JSON. Resume
continues optimization from the last saved rollout boundary; it starts a new
episode rather than restoring an in-flight physical scene. Cancellation checks
every control transition and saves already collected transitions before pausing.
An orderly server shutdown requests the same checkpoint. After an abrupt process
termination a job becomes paused and resumes from its last atomic checkpoint.
There is no arbitrary pickle or checkpoint upload endpoint.

## Local resources and isolation

The live world API permits one training worker, at most eight live worlds per
account and 32 per process, at most 24 requested obstacle units, 400 steps per
episode, and 100,000 learning interactions per run. Maze obstacle units compile
into at most two wall segments each. Live worlds expire after 30 idle minutes.
Training has a real cooperative wall deadline: 60 seconds by default, at most
180 seconds; bounded validation/update/checkpoint work may finish immediately
after the deadline. A paused run may resume with a larger total step budget.

The interactive world's worker is a thread in the local server. Its small fixed
arrays and bounded geometry keep its workload narrow, but it does **not** provide
hard per-job RAM or operating-system CPU isolation. Core's world adapter runs in
the existing supervised child process and receives that supervisor's resource
limits. Neither mode needs a GPU, paid API or cloud service. MuJoCo is an explicit
local dependency; no remote server or telemetry is used by these modules.

Every world session, job, model download and policy-controlled step checks the
authenticated account. The existing HTTP boundary supplies authentication, CSRF,
same-origin checks and loopback deployment. File locations are derived from
server-generated UUIDs. No owner identifier, executable command, scene XML,
filesystem path, external URL or serialized Python object is accepted from HTTP.
World bodies and scenes stay in memory; only checkpoints and job state persist.

## API and independent export

All routes are below `/api/v1/worlds10` and require the existing signed-in
session; writes also require its CSRF header.

* `GET /capabilities` returns supported families, schema and resource limits.
* `POST /plan` accepts `{ "prompt": "Simulate warehouse navigation" }`.
  Explicit numeric controls such as `friction 0.12 mass 2 obstacles 8 seed 11`
  are parsed into the same validated schema; unsupported values fail validation.
* `POST /sessions` accepts `{ "spec": { "family": "warehouse", "seed": 42 } }`.
* `POST /sessions/{id}/step` accepts `{ "action": [0.5, 0], "steps": 8 }` or
  `{ "policy_id": "training-job-id", "steps": 8 }` and returns actual states.
* `DELETE /sessions/{id}` closes a world; edits create a new validated session.
* `POST /train` accepts `spec`, `budget_steps`, `seed`, `strategy`, and `seconds`.
* `GET /jobs`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, and
  `POST /jobs/{id}/resume` inspect, pause and resume persistent training.
* `GET /jobs/{id}/export` downloads a ZIP containing numeric `policy.json`,
  independent `inference.py`, world specification and actual training evidence.

Standalone inference needs only NumPy: instantiate `Controller("policy.json")`
from the downloaded `inference.py`, then call `predict(observation)`. The export
defines sensor order and units. It has no TaskMint imports or server dependency.
Core also retains the initial and trained controller as separate downloadable
versions and reports whether validation and the independent promotion gate passed.
A rejected candidate remains a
trained candidate; the original controller is explicitly an untrained reference.

## Reproduction and evidence

Run `python -m pytest tests/test_worlds10.py tests/test_worlds10_api.py
tests/test_worlds10_core.py tests/test_worlds10_sb3.py` from the project with installed requirements. Tests
exercise actual MuJoCo force/mass/contact behavior, seeded replay, distinct
families, learning on unseen worlds, checkpoint continuation, live API state,
cross-account access denial, cancellation, and execution of exported inference
independently from TaskMint imports.

Run `python scripts/run-worlds10-benchmark.py --steps 4096 --include-sb3` for the published
three-training-seed, five-method paired experiment. Optional research dependencies
are `gymnasium` and `stable-baselines3` (with its CPU PyTorch dependency); the live
world API itself needs neither. Every trained policy is
evaluated on the same four fresh final-test seeds and five conditions, producing
300 final episodes plus initial-reference evaluations. Raw final episodes,
per-run summaries, checkpoints and a JSON report live in
`examples/worlds10/benchmark`. Initial-reference policies receive no learning;
all strategies receive exactly 4,096 learning interactions per training seed.
The fifth method trains actual Stable-Baselines3 PPO with a linear actor and
critic, 256-step rollouts, six update epochs, and one CPU thread. It receives
exactly the same 4,096 learning steps and final-test seeds; it receives no
curriculum-validation interactions. Standard SB3 clips Gaussian actions and
learns their variance, while TaskMint squashes its fixed-variance Gaussian with
tanh. This is an external-library reference, not an implementation-identical
ablation or equal-wall-time comparison. Standalone SB3 policy exports also use
numeric JSON and NumPy inference rather than pickle.

The small study documents measured learning, not established adaptive superiority.
Final-test distributions share this scene generator, and simulation results do
not establish reliable performance on physical robots.

Recorded results, averaged over the three training seeds (20 final episodes per
trained policy), are:

| Method | Final success | Mean return |
|---|---:|---:|
| Initial untrained reference | 0% | -1.82 |
| Fixed curriculum | 33.3% | 9.23 |
| Random curriculum | 10.0% | 5.36 |
| Domain randomization | 16.7% | 6.68 |
| Adaptive curriculum | 15.0% | 7.02 |
| Stable-Baselines3 PPO | 26.7% | 10.57 |

Adaptive curriculum underperformed both the fixed curriculum and SB3 PPO in
this experiment. Paired seed differences and exploratory bootstrap intervals
are in `report.json`; three seeds provide weak uncertainty estimates. The
experiment used 61,440 total learning interactions across 15 trained policies
and recorded about 151 seconds of wall time, including evaluations and local
contention. It used CPU computation with no paid API or cloud GPU cost. These
timings are measurements on this machine, not a speed guarantee. A prespecified
fixed-curriculum seed-11 trained reference is also exported as
`examples/worlds10/independent-controller.zip`, alongside every run's numeric
policy and standalone inference files.

`examples/worlds10/core-proof.json` records a fresh 4,096-step fixed-strategy
Core run under the updated gate. The controller was retained as a trained
candidate but **not promoted**, because its selection-validation return regressed,
despite positive aggregate final-test return. This is intentionally separate
from the immutable historical curriculum benchmark.
