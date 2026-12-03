# AutoSaddler V3: Architecture Overview

**A component-based platform for harness optimization research, built beside AutoSaddler V2 and independent of it.**
*Final architecture proposal. Steps 1–3 of the integration plan (section 7) are implemented in `src/autosaddler/v3`;
the rest is not implemented yet.*

An interactive version of this walkthrough is in `autosaddler_v3_architecture_overview.html`. Open it
directly in a browser; it needs no network access.

**Legend** used in the diagrams:

| Colour | Meaning |
|---|---|
| Blue | Copied from V2 into V3 as is |
| Purple | Copied from V2 into V3, then adapted |
| Green | New |
| Orange | Method-specific |

---

## 1. AutoSaddler V2 today

AutoSaddler improves an agent's **harness**: its prompts, tools and code. It repeatedly runs tasks, lets a
coding agent diagnose failures and patch the harness, and keeps only the patches that help.

V2 separates **optimization logic** (what to try next and what to keep) from **benchmark-specific execution**
(how to run and score tasks).

```mermaid
flowchart TB
  CFG["CLI + YAML configuration"]:::reused
  ENG["Optimization engine<br/>one fixed iteration loop + policies<br/>+ agent session and evaluation runtime"]:::ext
  subgraph PLUG["Benchmark plugin (e.g. Meta-ARE / GAIA2)"]
    EV["Evaluator"]:::reused
    EB["Evidence builder"]:::reused
    PP["Prompt pack"]:::reused
    HS["Harness space (git)"]:::reused
  end
  PRV["Agent providers"]:::reused
  STORE["Event store"]:::reused
  CFG --> ENG --> PLUG
  ENG --> PRV
  ENG --> STORE
  classDef reused fill:#dbeafe,stroke:#1d4ed8,color:#111;
  classDef ext fill:#ede9fe,stroke:#6d28d9,color:#111;
```

*Figure 1. V2 on `main`. V3 copies the blue parts as they are and builds its own orchestrator from a copy of
the purple engine's code.*

| Component | Responsibility |
|---|---|
| **Optimization engine** | Runs each iteration: pick training tasks, choose the harness version to improve, run it, ask the coding agent for a patch, re-run, keep the patch if it helps, evaluate kept patches on the development set, and reflect. |
| **Benchmark plugin** | Everything benchmark-specific: task splits, evaluator, evidence builder, prompt pack and harness space. |
| **Harness space** | Stores every harness version as a git snapshot and controls which files a patch may edit. |
| **Agent providers** | Run coding-agent sessions (Claude, Copilot, Codex). |
| **Event store** | Records every step, so a run can be resumed after a crash and its results traced. |

Two research methods are built on V2, each on its own branch:
* **ActiveSaddler** adds **adaptive task selection**: it groups failures into patterns and chooses which
  pattern's tasks to work on next.
* **ParetoSaddler** adds **multi-objective search**: it keeps a frontier of harness versions that trade off
  quality and cost.

**Why V3.**
* The engine's single iteration mixes orchestration (resume, budget, recording) with algorithmic decisions
  (which tasks, which harness, whether to keep a patch).
* New methods were built by editing that iteration on separate branches. They change its order and add
  method-specific checks, so they cannot simply be merged.
* Agent sessions and evaluations can only be run through the engine, so a different workflow cannot reuse
  them.
* Task sets are fixed when a run starts. This blocks generating new scenarios during a run.

## 2. Design principles

V3 starts from the general harness optimization process, not from the differences between today's methods.

```mermaid
flowchart LR
  S[("Optimizer state")]:::new
  W["1 · Choose the<br/>working harness"]:::new
  T["2 · Choose<br/>training tasks"]:::new
  E["3 · Collect<br/>evidence"]:::new
  U["4 · Update<br/>the harness"]:::new
  G["5 · Gate<br/>the change"]:::new
  D["6 · Evaluate on<br/>development tasks"]:::new
  R["7 · Update<br/>optimizer state"]:::new
  S --> W --> T --> E --> U --> G --> D --> R --> S
  classDef new fill:#dcfce7,stroke:#15803d,color:#111;
```

*Figure 2. The general process. A method may reorder, omit or end these stages early, but every iteration
ends by updating the optimizer state.*

1. **Separate orchestration from algorithms.** The orchestrator decides *when and how safely* a step runs.
   Components decide *what* to do.
2. **A method is a recipe:** an ordered list of components for the stages above.
3. **Keep V3 independent of V2.** V3 copies the V2 code it needs instead of importing it, so V3 has no
   dependency on V2 and V2 is never edited. Existing methods make the same decisions as in V2, except for
   the intentional changes in section 5, which are V3's default behaviour.

## 3. V3 architecture

```mermaid
flowchart TB
  M["1 · Method definitions<br/>recipes + method-specific components + prompt overlays"]:::new
  O["2 · Optimization Orchestrator<br/>runs any recipe: order, budget, resume, recording"]:::ext
  C["3 · Optimization components<br/>algorithmic decisions + optimizer state"]:::ext
  P["4 · Benchmark plugins<br/>run and score tasks, evidence, prompts, editable files"]:::reused
  F["5 · Foundation<br/>event store, harness versions, providers (copied)<br/>session + evaluation runners (copied, adapted)"]:::ext
  M -- "recipe" --> O
  M -- "selects" --> C
  O -- "runs" --> C
  C --> P
  C --> F
  O --> F
  P --> F
  classDef reused fill:#dbeafe,stroke:#1d4ed8,color:#111;
  classDef ext fill:#ede9fe,stroke:#6d28d9,color:#111;
  classDef new fill:#dcfce7,stroke:#15803d,color:#111;
```

*Figure 3. AutoSaddler V3. Arrows are dependencies. Plugins never depend on methods, the orchestrator never
names a method, and V3 never imports V2.*

| Layer | Responsibility | Example |
|---|---|---|
| **1. Method definitions** | What a method is: its recipe, its own components and its prompt overlay | ActiveSaddler = a recipe + the curriculum + the curriculum prompts |
| **2. Optimization Orchestrator** | Runs any recipe safely: step order, budget, checkpoint and resume, recording. Contains no method-specific logic | On resume, completed steps are not run again |
| **3. Optimization components** | The algorithmic decisions and the optimizer state | Parent choice, diagnose and patch, acceptance rule; accepted pool, curriculum, Pareto archive |
| **4. Benchmark plugins** | Everything specific to one benchmark and harness | Meta-ARE / GAIA2: run and score scenarios, package evidence, base prompts, editable files |
| **5. Foundation** | Generic infrastructure shared by everything above | Event store, harness versions and providers, copied from V2; session and evaluation runners, copied from V2 and adapted |

All layers share three contracts: one definition of task failure, prompt overlays per method, and
benchmark-defined profiles of editable and protected files.

**V2 compared with V3:**

| | V2 | V3 |
|---|---|---|
| A method | The engine's fixed iteration; research methods on branches that edit it | A recipe of components |
| Order of steps | Coded in the engine | Declared by the recipe and checked before the run |
| Method-specific logic | Inside the engine | Inside components |
| Agent sessions and evaluations | Run only through the engine | Foundation runners that any component can call |
| Tasks | Fixed task sets | A task pool that can grow |
| Plugins, event store, harness versions, providers | — | Copied from V2; V3 does not import V2 |

**Benchmark plugin contract.** A plugin connects to the rest of V3 only through a fixed list of must-haves.
V2 already defines most of them (`ScenarioComponents`); V3 writes them down as one contract:

| A plugin must provide | What it is for |
|---|---|
| **Name and contract version** | The orchestrator rejects a plugin written for another contract version |
| **Training and development tasks** | Two non-empty sets with no task in both |
| **Evaluator** | Runs a harness version on tasks; returns, per task, success or failure, a score, cost and a trace |
| **Evidence builder** | Turns an evaluation into files the coding agent can read |
| **Prompt pack** | The benchmark's prompts for each coding-agent session |
| **Harness space** | The seed harness, the editable and protected files, and a runnable copy of any version |
| **Required capabilities** | What the coding agent needs, e.g. running commands or network access |

A conformance check runs a new plugin through this contract with a fake agent provider and no model calls.
With the contract and the check, an integration agent could add a new benchmark and know when it is done.
Writing the full specification is later work and not a priority now.

## 4. How a method runs

**Roles.** Each stage of the general process is a role that a component can fill:

| Role | Question |
|---|---|
| **Working harness** | Which harness should be improved? |
| **Training tasks** | Which tasks provide learning signal? |
| **Evidence** | How does the harness behave on them? |
| **Harness update** | What change should be tried? |
| **Gate** | Is the change worth keeping? |
| **Development evaluation** | How good is it on development tasks? |
| **State update** | What should the optimizer remember? |
| **Final selection** | What does the run return? |

**Recipes.** A recipe lists the components that fill these roles, in order. It is plain data, selected and
parameterized by the configuration:

```yaml
# Illustrative. ActiveSaddler as a recipe; names are not final.
method: activesaddler
iteration:
  - working_harness:  agent_parent_selection   # every method chooses the harness first
  - training_tasks:   curriculum_batch          # method-specific
  - evidence:         minibatch_run
  - harness_update:   failure_driven_patch
  - gate:             strict_improvement
  - development:      full_development_set
state:   [accepted_pool, reflection, curriculum]
final:   best_on_development
```

Before any LLM call, the orchestrator checks the recipe: every input is produced by an earlier step, every
component has what it needs, and unsupported combinations are rejected.

**The iteration lifecycle.** The orchestrator runs every recipe inside the same lifecycle:

```mermaid
flowchart TB
  L1["1 · Run deferred work<br/>(e.g. reflection)"]:::orch
  L2["2 · Start the iteration<br/>(budget check)"]:::orch
  L3["3 · Run the recipe's steps"]:::comp
  L4["4 · Finalize the outcome<br/>(e.g. accepted, declined)"]:::orch
  L5["5 · Update optimizer state"]:::comp
  L6[("6 · Record and checkpoint")]:::found
  L1 --> L2 --> L3 --> L4 --> L5 --> L6
  L3 -. "early exit:<br/>skip remaining steps" .-> L4
  L6 -. "next iteration" .-> L1
  classDef orch fill:#ede9fe,stroke:#6d28d9,color:#111;
  classDef comp fill:#ffedd5,stroke:#c2410c,color:#111;
  classDef found fill:#dbeafe,stroke:#1d4ed8,color:#111;
```

*Figure 4. The iteration lifecycle. Purple: managed by the orchestrator. Orange: decided by components.
Blue: recorded by the Foundation.*

* **Early exit.** A step can end the iteration early, for example when every training task already
  succeeds. The remaining steps are skipped, but the state update still runs.
* **Deferred work.** Reflection runs at the start of the next iteration, before the budget check, as it does in V2.
* **Resume.** Every step's result is recorded, so a resumed run continues where it stopped.

## 5. How the methods fit

| Role | AutoSaddler | ActiveSaddler | ParetoSaddler | Fixed-set Search (planned) |
|---|---|---|---|---|
| **Working harness** | Agent selects or combines accepted versions | Same as AutoSaddler | **Newest frontier version** | **The latest harness** |
| **Training tasks** | Fixed or shuffled batch | **Curriculum over failure patterns** | Shuffled batch, then **a preparation step** | **The whole training set** |
| **Evidence** | Run the batch; stop if all succeed | Same as AutoSaddler | Repeated runs with cost; **never stops early** | Same as AutoSaddler; **also scores this harness** |
| **Harness update** | Diagnose and patch | Same, with curriculum prompts | Same, with multi-objective prompts | Same as AutoSaddler |
| **Gate** | Keep if strictly better | Same as AutoSaddler | **Statistical screen on quality and cost** | **Simplified: no re-run on the training set** |
| **Development evaluation** | If kept | If kept | If promoted | **None** |
| **State update** | Accepted pool, reflection | **+ curriculum** | **Pareto archive**, reflection | **Latest harness; no reflection** |
| **Final selection** | Best on development | Same as AutoSaddler | **The quality–cost frontier** | **Best training-set score** |

Bold marks method-specific behaviour.

```mermaid
flowchart TB
  subgraph Q["Fixed-set Search (planned)"]
    direction TB
    q1["Working harness<br/>latest"]:::method --> q2["Training tasks<br/>whole training set"]:::method --> q3["Evidence<br/>= harness score"]:::method --> q4["Diagnose + patch"]:::reused --> q5["Gate: simplified<br/>no re-run"]:::method --> q7["State: latest harness<br/>no reflection"]:::method
  end
  subgraph P["ParetoSaddler"]
    direction TB
    p1["Working harness<br/>frontier version"]:::method --> p2["Training tasks<br/>shuffled"]:::reused --> p2b["Preparation<br/>(uses the batch)"]:::method --> p3["Evidence<br/>repeated, with cost"]:::method --> p4["Diagnose + patch"]:::reused --> p5["Gate: quality-cost<br/>screen"]:::method --> p6["Development<br/>if promoted"]:::reused --> p7["State: Pareto archive"]:::method
  end
  subgraph B["ActiveSaddler"]
    direction TB
    b1["Working harness<br/>agent parent choice"]:::reused --> b2["Training tasks<br/>curriculum"]:::method --> b3["Evidence"]:::reused --> b4["Diagnose + patch"]:::reused --> b5["Gate: strict<br/>improvement"]:::reused --> b6["Development<br/>if kept"]:::reused --> b7["State: pool<br/>+ curriculum"]:::method
  end
  subgraph A["AutoSaddler"]
    direction TB
    a1["Working harness<br/>agent parent choice"]:::reused --> a2["Training tasks<br/>fixed/shuffled"]:::reused --> a3["Evidence"]:::reused --> a4["Diagnose + patch"]:::reused --> a5["Gate: strict<br/>improvement"]:::reused --> a6["Development<br/>if kept"]:::reused --> a7["State: accepted pool"]:::reused
  end
  classDef reused fill:#dbeafe,stroke:#1d4ed8,color:#111;
  classDef method fill:#ffedd5,stroke:#c2410c,color:#111;
```

*Figure 5. One iteration per method. Every method chooses the working harness first, then the training tasks.
Blue: shared components. Orange: method-specific.*

* **The three existing methods** become recipes that reuse the same components and differ only where their
  algorithms differ. All of them now follow the same order: the working harness first, then the training
  tasks. ParetoSaddler's preparation step uses the chosen tasks, so it runs after them.
* **Two intentional changes.**
  * AutoSaddler and ParetoSaddler choose the harness before the tasks, as ActiveSaddler does. As in V1, the
    parent-choice prompt does not refer to the training batch.
  * ActiveSaddler's reflection also sees the curriculum. Today the curriculum informs its parent choice and
    diagnosis, but not its reflection.
* **Fixed-set Search** is the same loop with simple settings. The mini-batch is the whole training set, so
  each iteration's run also scores the harness it starts from. A new patch is therefore scored at the start
  of the next iteration: the gate skips the re-run, and there is no development evaluation and no
  reflection. Each iteration starts from the latest harness, even if it scored lower, and the run returns
  the harness with the best training-set score. It will be added once the V3 contracts are ready.

## 6. Future extensions

Neither extension is designed yet. V3 only makes room for them.

* **SaddlerZero: discovering scenarios during harness optimization.** A scenario generator is a component
  that reads the current harness and the run's history (earlier scenarios, trajectories, weaknesses found,
  optimization outcomes). Generated scenarios are validated and added to a growing task pool, from which the
  training-task component selects. Generation and optimization can alternate, either as steps inside a recipe
  or under a separate SaddlerZero controller that reuses the same components. A scenario that the harness
  solves easily is still valid: validity is checked, while difficulty and usefulness are only possible
  selection criteria.
* **Dynamic development-set selection.** The development-evaluation component gains a selector that picks
  which development tasks to evaluate, to reduce the cost of regression evaluation. The default stays the full
  development set. Because scores on different subsets are not directly comparable, each result records the
  tasks it used.

## 7. Integration plan

```mermaid
flowchart LR
  R1["1 · Regression<br/>tests"] --> R2["2 · V3 Foundation +<br/>orchestrator"] --> R3["3 · AutoSaddler<br/>recipe"] --> R4["4 · Benchmark<br/>validation"] --> R5["5 · Review the<br/>boundaries"] --> R6["6 · ActiveSaddler<br/>recipe"] --> R7["7 · ParetoSaddler<br/>recipe"]
```

*Figure 6. Each step is a small, reviewable pull request that adds V3 code. No step edits V2.*

* **V2 stays frozen.** V3 is a new, independent package beside V2. It does not import V2; the code it needs
  is copied into V3. Existing V2 configurations keep running on V2.
* **Same behaviour first.** Regression tests record what V2 and the two research branches decide today. Each
  V3 recipe must reproduce those decisions when the regression tests undo its intentional changes.
* **Benchmark validation right after the AutoSaddler recipe.** The new architecture is shown to work on real
  benchmarks before more recipes are added: GAIA2 with the default Meta-ARE agent first, then ClawMark with
  OpenClaw (ported from the existing pre-V2 adapters), and Terminal-Bench 2.1 afterwards.
