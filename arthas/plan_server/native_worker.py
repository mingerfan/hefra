"""Short-lived compiler/client processes for resnet20_native. Never run inside the evaluator."""
import ctypes as ct
import os
from pathlib import Path
import platform
import runpy
import shutil
import subprocess
import sys
from uuid import UUID

from .decision import HEFRA_ROOT, file_sha256
from .resnet20_native import MACHINE, TARGET, read, save


def device_info(runtime, *, search=False):
    """CUDA ordinals can be remapped by Slurm. Match the visible device by full UUID."""
    api = runpy.run_path(str(HEFRA_ROOT / "tests/test_m2_multigpu_golden.py"))
    driver = ct.CDLL("libcuda.so.1")
    count = ct.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or not 1 <= count.value <= (8 if search else 1):
        raise RuntimeError(f"unexpected visible CUDA GPU count {count.value}")
    uuids = ["GPU-" + str(UUID(bytes=raw)) for raw in api["_gpus"](80, count.value)]
    fields = "uuid,index,name,memory.total,driver_version,clocks.sm,temperature.gpu,power.draw"
    table = subprocess.check_output(["nvidia-smi", "--query-gpu="+fields,
                                     "--format=csv,noheader,nounits"], text=True)
    devices = []
    for ordinal, uuid in enumerate(uuids):
        matches = [[v.strip() for v in line.split(",")] for line in table.splitlines()
                   if line.partition(",")[0].strip() == uuid]
        if len(matches) != 1 or "A800" not in matches[0][2] or "PCIe" not in matches[0][2]:
            raise RuntimeError(f"expected an A800 matching CUDA UUID {uuid}, got {matches}")
        _, index, name, mib, version, clock, temp, power = matches[0]
        devices.append(dict(physical_device=f"gpu{index}", ordinal=ordinal, uuid=uuid, name=name, sm=80,
                            memory_mib=int(mib), driver=version, clock_mhz=clock, temperature_c=temp, power_w=power))
    peers = {}
    if search:
        for a in devices:
            for b in devices:
                if a != b:
                    ok = ct.c_int()
                    if driver.cuDeviceCanAccessPeer(ct.byref(ok), a["ordinal"], b["ordinal"]):
                        raise RuntimeError("CUDA peer access query failed")
                    peers[a["physical_device"]+"->"+b["physical_device"]] = bool(ok.value)
    topology = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True) if search else None
    lib = api["_library"](runtime)
    # The CPU-only DSO exports the same HEFRA ABI, but does not link CUDA::cudart.
    cuda_version = ct.c_int()
    if not hasattr(lib, "cudaRuntimeGetVersion") or lib.cudaRuntimeGetVersion(ct.byref(cuda_version)):
        raise RuntimeError("HEFRA_RUNTIME_LIB needs a CUDA-enabled runtime")
    return dict(host=platform.node(), job=os.getenv("SLURM_JOB_ID"), cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                logical_device="gpu0", **devices[0], devices=devices, peers=peers,
                topology=topology.stdout if topology and not topology.returncode else None,
                runtime_lib=str(runtime), runtime_sha256=file_sha256(runtime), runtime_abi=1,
                cuda_runtime=cuda_version.value)


def main(step, directory, *args):
    if not __debug__:
        raise RuntimeError("B4.7.3 needs Python assertions")
    from hefra._build.build import build_native
    build = build_native(extensions="benchmarks/resnet20_native")
    from benchmarks.resnet20_native import run_full as full
    from benchmarks.resnet20_native import segments
    out = Path(directory)
    if step == "preflight":
        segments.register()
        runtime = os.environ.get("HEFRA_RUNTIME_LIB")
        if not runtime:
            raise RuntimeError("set HEFRA_RUNTIME_LIB to the CUDA runtime DSO")
        info = device_info(Path(runtime).resolve(strict=True), search=bool(args))
        for tool in ("nvcc", "ptxas"):
            exe = os.environ.get("HEFRA_" + tool.upper()) or shutil.which(tool)
            if not exe:
                raise RuntimeError(f"missing {tool}")
            info[tool] = subprocess.check_output([exe, "--version"], text=True).strip()
        save(out / "environment.json", dict(info, python=platform.python_version(), extension=segments.PASS,
                                           build_dir=str(build), target_sha256=file_sha256(MACHINE if args else TARGET)))
    elif step == "compile":
        from .tools import PlanServer
        workspace, source = args
        server = PlanServer(workspace)
        decision, target, _, _ = server.prepared(source)
        if not decision.native_workload:
            raise ValueError("not a bound native decision")
        report = {}
        bundle = server.compile_into(decision, target, out, report, native_child=True)
        vm = full.vm_report(bundle)
        requested = decision.target if isinstance(decision.target, dict) else {"gpus": ["gpu0"]}
        physical = report["cuda_plan"]
        if (report["devices"] != requested["gpus"] or report["replicas"] or
                physical["transport"] != requested.get("transport") or
                vm["slot_bytes"] != physical["slot_bytes"] or vm["slot_bytes"] > decision.options["parameter_budget_bytes"]):
            raise ValueError("unexpected native CUDA ranks, transport or slot budget")
        vm["cuda_plan"] = physical
        if (out / "schedule").exists():
            report["ir"] = {p.name: dict(file=str(p), bytes=p.stat().st_size, sha256=file_sha256(p))
                            for p in (out / "schedule").iterdir() if p.is_file()}
        save(out / "native-plan.json", dict(report, vm=vm, target=decision.raw["target"] if target != TARGET else full.TARGET[80],
                                            options=decision.options,
                                            allow_research=decision.research, numerical_status="Unknown"))
    else:
        root = Path(args[0])
        info = read(root / "prepare.json")
        request = read(out / "request.json")
        info["samples"] = info["samples"][:request["count"]]
        plan = request["plan"]
        if step == "export":
            mounts = {("evk", h): root / "evk" / (h + ".bin") for h in info["ids"].values()}
            compiled = {80: (Path(request["model"]), Path(request["params"]), plan)}
            full.export(root, info, mounts, out / "pack", [80], compiled=compiled)
        elif step == "check":
            result = out / "result"
            full.save(result / "checked.json", full.check_gpu(root, info, result, plan=plan, check_cpu=False))
        else:
            raise ValueError(step)


if __name__ == "__main__":
    main(*sys.argv[1:])
