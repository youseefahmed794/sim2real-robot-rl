# Evaluation action-queue correction

The evaluation queue previously added one control step beyond the requested
delay. With the supplied model's 0.008 s control interval, a zero-delay request
therefore still applied an initial zero action and delayed every policy action.

The corrected queue has exactly the requested number of initial zero actions.
A zero-delay request passes the current policy action directly to the environment.

A bounded diagnostic exercised the actual evaluate_policy_on_suite function
using six varying commands, one episode, and seed 1000 for each setting:
- 0 ms: no delayed control steps.
- 8 ms: one delayed control step.
- 16 ms: two delayed control steps.

The original implementation reproduced one extra step in all three cases.
The corrected implementation matched the requested sequences. Three permanent
regression cases check all twelve action components and ensure all six steps
were exercised. Raw diagnostic summaries are in evaluation/action_latency.json.

Run the focused regressions using an environment with the declared dependencies:

    python -m pytest test/test_evaluation_action_latency.py -v

These checks concern discrete action ordering at the evaluator/environment
interface. They do not measure wall-clock, network, driver, actuator, or hardware
latency. Non-integral delay rounding, training randomization, rewards, payload
handling, tracking metrics, and locomotion learning are outside this correction.
