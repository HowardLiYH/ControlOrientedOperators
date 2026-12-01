# Question and falsifier

Status: exploratory D0–D2, frozen development specification, no candidate.

Does limited representation of a fully observed periodic advection–diffusion
plant leave a practically meaningful control-cost gap after physical coefficient
identification, full identified dynamics, low-frequency/POD reduction and
classical input/output balancing?

The proposed scientific distinction would be **representation selection for
closed-loop finite-horizon cost under a real constraint**, not Fourier neural
layers, least-squares operator inference, or a control-weighted error itself.
Those ideas already have substantial prior art. The null is that established
methods suffice and the full model is cheap enough that reduction is optional.

Information: known PDE form, actuator and costs; unknown c,nu. Training receives
200 common noiseless full-state/action/successor tuples per plant. Four corners
are fixed cases, not a random population. The evaluator alone uses true
coefficients, reference dynamics and held-out starts. Full state is observed
by every feedback controller. No constraints or process/measurement noise in
this initial contract. No claim about sparse sensing or robust deployment.

Falsifier: physical/full identification achieves the full-reference objective
cheaply; classical reduced models have no useful headroom; or no realistic
resource restriction can be justified. These falsifiers must not be avoided
by reducing rank, adding noise, changing costs or replacing the PDE after
inspecting results. Those would be separately reviewed questions.

The 5% excess-cost preference is a prospective engineering screen, not a
population test. The 1% resolution gate is checked independently of methods.
No deployment memory/latency requirement was supplied, so this report can
measure cost and reject an asserted bottleneck, but cannot certify performance
on an unspecified hardware/application target.
