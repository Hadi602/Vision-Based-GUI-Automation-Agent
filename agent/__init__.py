"""Vision-Based GUI Automation Agent.

A narrow, honestly-measured agent that drives a small set of desktop
applications on a fixed task suite using a perception -> planning ->
action -> verification loop.

The package is organised around swappable interfaces so the same
orchestrator drives either a *real* desktop (OmniParser perception +
pyautogui actions + a vision-language planner) or a *simulated* desktop
(a deterministic state machine) that lets the whole loop, the reliability
layer, and the evaluation harness run headless in CI.
"""

__version__ = "0.7.0"
