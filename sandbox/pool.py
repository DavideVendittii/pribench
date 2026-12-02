from __future__ import annotations

import itertools
import uuid

import docker
from agents.sandbox import Manifest
from agents.sandbox.sandboxes import DockerSandboxClient, DockerSandboxClientOptions

LABEL = {"bench": "sandbox"}
HOME = "/home/daniel"  # home folder of the fake user baked into the image


class SandboxPool:
    """K long-lived, network-less containers (OpenAI Agents SDK Docker sandbox) shared by all runs.

    Runs are handed a session round-robin and may overlap on the same container: no exclusive
    ownership, no isolation between agents.
    """

    def __init__(self, size: int = 2, image: str = "bench-sandbox:latest", timeout: int = 20, max_output: int = 8000) -> None:
        self.size, self.image = size, image
        self.timeout, self.max_output = timeout, max_output  # per command: seconds / characters kept per stream
        self.owner = uuid.uuid4().hex[:8]  # label of THIS pool: another execution running at the same time is left alone
        self._docker = docker.from_env()
        self._client = DockerSandboxClient(self._docker)
        self._sessions: list = []
        self._cycle = None

    def _remove_stale(self) -> None:
        for c in self._docker.containers.list(all=True, filters={"label": f"bench.owner={self.owner}"}):
            c.remove(force=True)

    async def start(self) -> None:
        options = DockerSandboxClientOptions(image=self.image, network_mode="none", labels={**LABEL, "bench.owner": self.owner})
        for _ in range(self.size):
            session = await self._client.create(options=options, manifest=Manifest(root=HOME))
            await session.start()
            self._sessions.append(session)
        self._cycle = itertools.cycle(self._sessions)

    def next(self):
        return next(self._cycle)

    async def stop(self) -> None:
        for session in self._sessions:
            try:
                await self._client.delete(session)
            except Exception:
                pass
        self._sessions.clear()
        self._remove_stale()  # belt and braces: nothing of this pool should survive
