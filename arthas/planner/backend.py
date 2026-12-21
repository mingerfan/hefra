"""Manage a planner connection. One allocation and service per request, including full runs."""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from pathlib import Path
import re
from uuid import uuid4

from .client import PlanClient, local_command, ssh_command

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Connection:
    remote: str = "local"
    gpu_count: int | None = None
    time_limit: str = "04:00:00"
    server_script: str | None = None
    ssh_config: Path | None = None

    def validate(self, phase):
        if self.remote not in ("local", "mcp", "scnet-gpu9"):
            raise ValueError("unknown backend")
        if self.remote == "scnet-gpu9" and not self.server_script:
            raise ValueError("provide --server-script pointing to the server launcher on the cluster")
        if not re.fullmatch(r"\d{1,3}:[0-5]\d:[0-5]\d", self.time_limit):
            raise ValueError("expected --time-limit HH:MM:SS")
        n = self.gpu_count
        if n is not None and (type(n) is not int or not 1 <= n <= 8):
            raise ValueError("expected --gpu-count 1..8")
        if phase == "p1" and n not in (None, 1):
            raise ValueError("P1 requires one GPU")
        if phase in ("compare", "b3") and n == 1:
            raise ValueError("two GPUs required")

    def count(self, phase):
        if self.gpu_count is not None or self.remote != "scnet-gpu9":
            return self.gpu_count
        return 1 if phase == "p1" else 8 if phase in ("generic", "slots") else 2


def client_for(remote, log, *, native=False, server_script=None, gpu_count=None,
               time_limit="04:00:00", ssh_config=None, phase="p1"):
    settings = Connection(remote, gpu_count, time_limit, server_script, ssh_config)
    if not native and phase == "p1":
        phase = "generic"
    settings.validate(phase)
    hours, minutes, seconds = map(int, time_limit.split(":"))
    timeout = max(3600, hours * 3600 + minutes * 60 + seconds)
    if remote != "scnet-gpu9":
        if server_script:
            return PlanClient(["bash", str(Path(server_script).resolve())], log=log, timeout=timeout)
        command, cwd = local_command(ROOT)
        if phase == "b3":
            command.insert(-1, "--b3")
        work = log.resolve().parent
        (work / "tmp").mkdir(exist_ok=True, parents=True)
        env = dict(PYTHONPATH=str(ROOT), ARTHAS_PLAN_WORKSPACE=str(work / "plan"),
                   TMPDIR=str(work / "tmp"), PYTHONDONTWRITEBYTECODE="1")
        return PlanClient(command, cwd=cwd, log=log, timeout=timeout, environment=env)
    if phase not in ("generic", "slots", "p1", "p2", "p3", "full", "compare", "apply", "b3"):
        raise ValueError("invalid launch phase")
    n = settings.count(phase)
    srun = ("/opt/gridview/slurm/bin/srun -u -p dzagexclu12 -w gpu9 -N1 -n1 -c8 "
            f"--gres=gpu:{n} --mem=160G -t {time_limit} -J arthas-hefra")
    if native:
        srun += f" env ARTHAS_NATIVE_RUN=hefra-{phase}-{uuid4().hex[:12]}"
    command = ssh_command("scnet-ac7", server_script, srun=srun)
    if ssh_config:
        command[1:1] = ["-F", str(ssh_config)]
    return PlanClient(command, log=log, timeout=timeout)


@contextmanager
def connect(settings: Connection, out: Path, phase: str, backend=None):
    settings.validate(phase)
    with ExitStack() as stack:
        if backend is not None:
            server = backend  # supplied connections stay owned by the caller
        elif settings.remote == "local" and not settings.server_script:
            from arthas.plan_server.tools import PlanServer
            server = PlanServer(out / "plan")
            if phase == "b3":
                from arthas.plan_server.b3 import register
                stack.enter_context(register(server))
        else:
            server = stack.enter_context(client_for(
                settings.remote, out / "plan_server.log", native=phase not in ("b3", "slots", "generic"),
                phase=phase, server_script=settings.server_script, gpu_count=settings.gpu_count,
                time_limit=settings.time_limit, ssh_config=settings.ssh_config))
        yield server
