# What was proposed and what was tested

[Home](../../README.md) · [Literature](literature.md) · [Methods](../methods.md)

The [mentor-approved statement](../problem_statement.pdf) and its [TeX source](../problem_statement.tex) define the original question. A neural ODE solver calls a network many times. A function call count measures work in calls, while runtime measures elapsed time. How well does one predict the other across different systems, solvers, networks and numerical settings?

## Predictions and limits

The [September protocol, §2](../stage1_experiment_protocol.md#L35) records the expectation that NFE will be useful but that its relationship with runtime will vary. Within a fixed setup, fit a time per additional evaluation. Across setups, check whether similar counts carry similar time costs. The original question includes hardware and implementation effects. The [controlled measurements](../experiments/README.md) cover forward integration on one CPU environment. They cannot establish performance on GPUs, during backpropagation or across machines.

## Decisions and authority

| Basis | What it establishes |
|---|---|
| Original statement | Academic problem and motivation. Supervisor approval of individual later design choices remains unconfirmed. |
| [Foundation phases](../STATUS.md) | Analytical benchmarks, learned surrogates, validation and revision of preliminary claims. |
| [Architecture decision](../architecture_decision_record.md) | The autonomous Softplus implementation replaced a time-conditioned GELU specification in the documented baseline. |
| [Revised protocol](../stage1_experiment_protocol.md#L400) | Seven explicit solver settings, backend comparison deferred, implicit work transferred to stiffness studies. |
| [Width proposal](../experiments/phase1_exp3_model_complexity_protocol.md) | Prospective design. Approval to train the missing models and the schedule for depth scaling remain unconfirmed. |

No additional supervisor approvals are inferred from code, assistant suggestions or commit dates. The original discussion is unavailable. Future extensions need a dated decision and evidence of who approved them.
