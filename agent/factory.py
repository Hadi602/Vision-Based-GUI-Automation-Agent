"""Wire the four interfaces into an :class:`Orchestrator` for a given backend.

One place decides *which* concrete perception/planner/actor/verifier to use,
so the server, the CLI, and the tests all construct runs the same way. The
``sim`` backend needs nothing beyond the standard library + pydantic and is
the default so the whole system runs headless; the ``real`` backend pulls in
OmniParser, pyautogui, and a VLM client only when actually requested.
"""

from __future__ import annotations

from typing import Callable, Optional

from .actor import GuardedExecutor
from .config import AgentConfig
from .orchestrator import Orchestrator
from .verifier import AlwaysOkVerifier, HeuristicVerifier


def build_sim_orchestrator(
    config: Optional[AgentConfig] = None,
    error_rate: float = 0.35,
    seed: int = 0,
    on_step: Optional[Callable] = None,
    confirm: Optional[Callable[[str], bool]] = None,
) -> Orchestrator:
    from .sim import HeuristicSimPlanner, SimDesktop

    config = config or AgentConfig()
    desk = SimDesktop()
    planner = HeuristicSimPlanner(error_rate=error_rate, seed=seed)
    verifier = HeuristicVerifier() if config.verify_enabled else AlwaysOkVerifier()
    actor = GuardedExecutor(desk, config, confirm=confirm)
    return Orchestrator(desk, planner, actor, verifier, config, on_step=on_step)


def build_real_orchestrator(
    config: Optional[AgentConfig] = None,
    vlm_model: str = "qwen2.5-vl-7b-instruct",
    vlm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    weights_dir: str = "weights",
    on_step: Optional[Callable] = None,
    confirm: Optional[Callable[[str], bool]] = None,
) -> Orchestrator:
    """Construct the real-desktop agent. Imports heavy deps lazily.

    Requires a GPU for OmniParser, a display for pyautogui, and a VLM API key
    (``$DASHSCOPE_API_KEY`` by default). Raises at call time if unavailable --
    never at import, so the sim path and the tests stay dependency-free.
    """
    from .actor import PyAutoGuiActor
    from .perception import OmniParserPerception
    from .planner import VLMPlanner
    from .vlm_client import OpenAICompatVLMClient

    config = config or AgentConfig()
    perception = OmniParserPerception(weights_dir=weights_dir)
    client = OpenAICompatVLMClient(
        model=vlm_model, base_url=vlm_base_url, api_key_env="DASHSCOPE_API_KEY"
    )
    planner = VLMPlanner(client=client, use_image=True)
    verifier = HeuristicVerifier() if config.verify_enabled else AlwaysOkVerifier()
    actor = GuardedExecutor(PyAutoGuiActor(), config, confirm=confirm)
    return Orchestrator(perception, planner, actor, verifier, config, on_step=on_step)
