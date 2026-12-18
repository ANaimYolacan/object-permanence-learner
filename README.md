# Object Permanence Learner

**Learning to track objects through occlusion using visual observations and temporal memory.**

Object Permanence Learner is an experimental AI project focused on one fundamental question:

> Can an AI model maintain an understanding of where objects are, even when they are no longer visible?

Inspired by the concept of object permanence, the project aims to develop a model capable of continuously tracking objects through occlusion, movement, and reappearance.

Rather than focusing on a specific object or environment, the long-term goal is to investigate whether a model can learn generalizable object-tracking behavior across different objects, shapes, colors, containers, and scene configurations.

## 1. Motivation

Humans can often infer that an object continues to exist even when it disappears behind another object.

For an AI system, however, this presents several challenges:

- Maintaining object identity when visual information disappears.
- Estimating the position of temporarily occluded objects.
- Updating internal representations as surrounding objects move.
- Recognizing previously observed objects when they reappear.
- Generalizing learned behavior to unfamiliar objects and environments.

This project explores these challenges through a simple, controlled experimental environment.

## 2. Core Experiment

The initial experimental setup consists of objects, movable containers, and a camera observing their interactions.

A typical experiment follows these steps:

1. **Initialization:** Objects and containers are visible. The model observes their initial positions and identities.
2. **Occlusion:** An object becomes hidden beneath a container or behind another object.
3. **Movement:** Containers move, exchange positions, or follow different trajectories.
4. **Tracking:** The model continuously estimates the hidden object's position.
5. **Reappearance:** The object becomes visible again, allowing its predicted position and identity to be evaluated.

The model should maintain its predictions throughout the entire sequence, not simply guess the object's final location.

## 3. Project Objectives

The main objectives are:

- Develop an object permanence learning system with temporal memory.
- Maintain object identities across periods of occlusion.
- Estimate hidden object positions over time.
- Investigate generalization across different visual and spatial configurations.
- Compare different memory architectures and tracking approaches.
- Evaluate the differences between synthetic and real-world observations.

### Generalization Goals

The project will investigate performance under conditions not necessarily encountered during training:

| Variable | Generalization target |
|---|---|
| Object appearance | Unseen colors, shapes, and sizes |
| Container appearance | Unseen geometries and colors |
| Container count | Different numbers of containers |
| Movement | Unseen trajectories and speeds |
| Occlusion | Different durations and patterns |
| Environment | Different backgrounds, lighting, and camera configurations |

These are research objectives, not assumed capabilities. Their feasibility will be evaluated experimentally.

## 4. Experimental Environment

The initial dataset will be generated using Blender.

A procedural simulation environment will allow us to control:

- Object geometry and appearance.
- Container geometry and movement.
- Initial object positions.
- Occlusion events and durations.
- Camera placement and perspective.
- Lighting and background conditions.
- Randomized experiment configurations.

The simulation will also provide ground-truth information, including object identities, positions, visibility states, and occlusion relationships.

This information will be used for dataset annotation and evaluation, not as privileged input during model inference.

A separate real-world dataset will be collected to investigate the transfer of learned behavior beyond the simulated environment.

## 5. Proposed Model Architecture

The initial architectural direction is a hybrid visual and memory-based system.

Conceptually, the pipeline consists of:

1. **Visual Encoder:** Extracts object-related information from video frames.
2. **Object Representation:** Maintains representations of individual objects.
3. **Temporal Memory:** Preserves information about objects across multiple time steps.
4. **State Estimation:** Predicts object positions and visibility states.
5. **Prediction Output:** Produces object identities, estimated positions, and confidence values.

The architecture is intentionally open to experimentation.

Possible approaches include:

- CNN-based visual encoders.
- LSTM and GRU temporal models.
- Transformer-based temporal architectures.
- Explicit object-level memory.
- Hybrid visual and symbolic state representations.

The project will begin with simple baselines before introducing more complex architectures.

## 6. Evaluation

Model performance will be evaluated using several complementary metrics:

| Metric | Purpose |
|---|---|
| Position Error | Measures the accuracy of estimated object positions. |
| Tracking Accuracy | Measures whether object identities are maintained over time. |
| Identity Switches | Counts incorrect identity assignments. |
| Occlusion Robustness | Evaluates tracking performance during occlusion. |
| Re-identification Accuracy | Measures correct identity recovery after reappearance. |
| Generalization Accuracy | Evaluates performance on unseen configurations. |
| Confidence Calibration | Examines whether prediction confidence reflects actual reliability. |

Particular attention will be given to performance as occlusion duration and scene complexity increase.

## 7. Development Roadmap

- [ ] **Phase 1 — Experimental Design:** Define the simulation rules, observable variables, and ground-truth representation.
- [ ] **Phase 2 — Simulation Environment:** Develop a procedural Blender environment.
- [ ] **Phase 3 — Dataset Generation:** Generate and annotate synthetic video sequences.
- [ ] **Phase 4 — Baseline Models:** Implement initial visual tracking and temporal prediction approaches.
- [ ] **Phase 5 — Memory Architectures:** Experiment with explicit and implicit object memory.
- [ ] **Phase 6 — Generalization:** Evaluate unseen objects, containers, and movement patterns.
- [ ] **Phase 7 — Real-World Evaluation:** Test the trained models on independently collected videos.
- [ ] **Phase 8 — Analysis and Documentation:** Publish experimental results, limitations, and findings.

## 8. Research Questions

The project will be guided by the following questions:

1. How long can a model maintain an accurate estimate of an object's position without directly observing it?
2. Does explicit object-level memory improve tracking performance?
3. Can a model generalize to previously unseen object and container configurations?
4. How does the number of objects and containers affect tracking accuracy?
5. How does the model recover object identities after reappearance?
6. How significant is the performance gap between simulated and real-world environments?

## 9. Technology Stack

The initial technology choices are:

- **Python** — Core development and experimentation.
- **Blender** — Procedural 3D simulation and dataset generation.
- **PyTorch** — Deep learning models.
- **OpenCV** — Video processing and visual analysis.
- **NumPy** — Numerical operations.
- **Matplotlib** — Visualization and experimental analysis.

The stack may evolve as the project develops.

## 10. Project Status

<code>Research and development — Initial design phase</code>

The experimental setup, dataset format, model architecture, and evaluation methodology are subject to change as initial experiments provide new insights.

No performance claims are made until they are supported by reproducible experiments.

## License

License to be determined.

---

*Object Permanence Learner — Exploring how AI systems can maintain an understanding of the world beyond what they currently see.*
