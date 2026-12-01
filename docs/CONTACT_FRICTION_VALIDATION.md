# Evaluation contact-friction correction

The evaluation function previously changed only floor sliding friction.
In the repository's MuJoCo model, requesting 0.15 left measured floor-contact
sliding friction at 0.80. This made that low-friction evaluation condition
different from its requested setting.

The correction applies the requested sliding friction to the floor and robot
geoms through MuJoCoQuadrupedEnv.set_friction, called by
evaluate_policy_on_suite. It preserves the other two geom-friction components.

A zero-action diagnostic used one episode of at most 40 control steps per
setting, seed 1000, and inspected data.contact friction values.
Measured contacts matched 0.15, 0.40, 0.80, and 1.40 after the correction.
The pre-fix 0.15 request measured 0.80. Raw diagnostic summaries are in
evaluation/contact_friction.json.

Five regression cases cover the floor-only mismatch and the actual evaluator
at the four requested values. Run them from the repository root using an
environment with the declared dependencies:

    python -m pytest test/test_evaluation_contact_friction.py -v

This verifies contact-friction configuration in the supplied model under
these bounded conditions. It does not establish locomotion learning,
domain-randomization robustness, or physical hardware transfer.
Different contact priorities, explicit contact-pair settings, or models
require separate validation.

Training randomization, action latency, payload handling, tracking metrics,
reward weights, and historical benchmark results are outside this correction.
