"""Run detailed NVIDIA trtexec profiling with the project-installed TensorRT libraries."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path


from .paths import RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--binary", type=Path, default=Path("/tmp/swin-trtexec"))
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--source", type=Path, default=Path("/tmp/swin-tensorrt-source"))
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    packages = Path(sysconfig.get_paths()["purelib"])
    if args.sweep:
        experiments = (("encoder_original", False), ("encoder_cached", False),
                       ("full_original", False), ("full_folded_lowered", False),
                       ("full_folded_lowered", True))
        for name, fp16 in experiments:
            command = [sys.executable, "-m", "onnx_perf.runtime_trtexec",
                       "--model", str(RESULTS_DIR / f"{name}.onnx")]
            if fp16:
                command.append("--fp16")
            print(f"Profiling {name}, fp16={fp16}", flush=True)
            subprocess.run(command, check=False)
        return
    if args.build:
        if not args.source.exists():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", "release/10.16",
                            "https://github.com/NVIDIA/TensorRT.git", str(args.source)],
                           check=True)
        common = args.source / "samples/common"
        sources = [args.source / "samples/trtexec/trtexec.cpp"]
        sources.extend(common / name for name in (
            "sampleDevice.cpp", "sampleEngines.cpp", "sampleInference.cpp", "sampleOptions.cpp",
            "sampleReporting.cpp", "sampleUtils.cpp", "bfloat16.cpp", "debugTensorWriter.cpp",
            "logger.cpp"))
        sources.extend(args.source / "shared/utils" / name
                       for name in ("cacheUtils.cpp", "fileLock.cpp"))
        command = ["g++", "-w", "-O2", "-std=c++17", "-pthread",
                   f"-I{args.source / 'include'}", f"-I{args.source / 'shared'}", f"-I{common}",
                   *(str(path) for path in sources), f"-L{packages / 'tensorrt_libs'}",
                   "-lcudart", "-l:libnvinfer.so.10", "-ldl", "-o", str(args.binary)]
        subprocess.run(command, check=True)
        print(f"Built {args.binary}")
        return
    if (args.model is None) == (args.engine is None):
        parser.error("choose exactly one of --model and --engine")
    input_path = (args.model or args.engine).resolve()
    tag = args.tag or input_path.stem
    directory = RESULTS_DIR / f"trtexec_{tag}_{args.fp16}_{args.graph}"
    directory.mkdir(exist_ok=True)
    environment = dict(os.environ)
    library_paths = [packages / "tensorrt_libs", packages / "nvidia/cu13/lib",
                     packages / "nvidia/cudnn/lib"]
    environment["LD_LIBRARY_PATH"] = ":".join(str(path.resolve()) for path in library_paths)
    source = f"--onnx={input_path}" if args.model else f"--loadEngine={input_path}"
    command = [str(args.binary), source, "--profilingVerbosity=detailed",
               "--dumpLayerInfo", "--dumpProfile", "--separateProfileRun",
               "--noDataTransfers", "--duration=0", "--iterations=30", "--warmUp=1000",
               "--memPoolSize=workspace:512",
               f"--exportLayerInfo={directory / 'layers.json'}",
               f"--exportProfile={directory / 'profile.json'}",
               f"--exportTimes={directory / 'times.json'}"]
    timing_cache = ((RESULTS_DIR / "trt_timing_cache")
                    / "TensorrtExecutionProvider_cache_sm75.timing")
    if args.model:
        command.append(f"--saveEngine={directory / 'model.engine'}")
    if timing_cache.exists() and args.model:
        command.append(f"--timingCacheFile={timing_cache.resolve()}")
    if args.fp16 and args.model:
        command.append("--fp16")
    if args.graph:
        command.append("--useCudaGraph")
    report: dict[str, object] = {
        "command": command, "environment": environment["LD_LIBRARY_PATH"]}
    with (directory / "run.log").open("w") as log:
        result = subprocess.run(command, env=environment, cwd=directory,
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    report["returncode"] = result.returncode
    log_text = (directory / "run.log").read_text()
    report["performance"] = [
        line for line in log_text.splitlines()
        if re.search(r"Throughput:|Latency:|Enqueue Time:|GPU Compute Time:", line)]
    report["errors"] = [line for line in log_text.splitlines() if "[E]" in line]
    (directory / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
