"""Attribute CUDA kernel duration to ORT nodes using launch correlation IDs."""

import argparse
import ast
import bisect
import json
from collections import Counter
from pathlib import Path

import onnx


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def model_scope(names: list[str], stack: str = "") -> str | None:
    for name in names:
        parts = name.split(".")
        if len(parts) < 2 or parts[0] != "model":
            continue
        scope = parts[1]
        if scope == "decoder" and parts[2:3] == ["stages"]:
            return f"decoder P{(64, 128, 256)[int(parts[3])]}"
        if scope in ("encoder", "decoder", "detail_stem", "refiner"):
            return scope
        if scope in ("semantic_proj", "context_proj", "export_projection_weight_0",
                     "export_projection_weight_1", "export_projection_weight_2"):
            return "routing and patch I/O"
    if any(f" in {method}\n" in stack for method in (
        "_route_tiles", "_refine", "_gather_unfolded", "gather_selected", "_refiner_inputs",
    )):
        return "routing and patch I/O"
    if " in cropped_refinement\n" in stack:
        return "refiner"
    return None


def scope_by_node(raw: Path, optimized: Path) -> dict[str, str]:
    """Resolve runtime node scopes from source metadata and optimized tensor names.

    :param raw: Export with PyTorch scope metadata.
    :param optimized: ONNX graph after runtime optimization.
    :return: Known stage labels by optimized node name.
    """
    names: dict[str, str] = {}
    outputs: dict[str, str] = {}
    for node in onnx.load(raw).graph.node:
        props = {prop.key: prop.value for prop in node.metadata_props}
        source = ast.literal_eval(props.get("pkg.torch.onnx.name_scopes", "[]"))
        scope = model_scope(
            list(node.input) + list(source), props.get("pkg.torch.onnx.stack_trace", ""),
        )
        if scope:
            names[node.name] = scope
            outputs.update((output, scope) for output in node.output)

    for node in onnx.load(optimized).graph.node:
        candidates = {outputs[output] for output in node.output if output in outputs}
        scope = names.get(node.name) or model_scope(list(node.input))
        if scope:
            names[node.name] = scope
        elif len(candidates) == 1:
            names[node.name] = candidates.pop()
    return names


def shape_scope(node: dict) -> str:
    """Resolve unique static shapes for inlined or method-level operations."""
    shapes = [shape for output in node["args"].get("output_type_shape", [])
              for shape in output.values()]
    for shape in shapes:
        if len(shape) == 4 and shape[0] == 192 and 96 in shape[1:]:
            return "refiner (tile shape)"
        if shape in ([1, 8, 4194304], [1, 32, 1048576], [1, 8, 1]):
            return "detail stem GroupNorm (shape)"
    return "unclassified"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    root = args.capture
    trace = read_json(root / "cuda_trace.json")
    events = trace["traceEvents"]
    offset_us = (read_json(root / "capture.json")["ort_start_ns"]
                 - trace["baseTimeNanoseconds"]) / 1000
    ort = read_json(root / "ort_nodes.json")
    run = [event for event in ort if event["name"] == "model_run"][-1]
    nodes = sorted((event for event in ort if event["cat"] == "Node"
                    and run["ts"] <= event["ts"] < run["ts"] + run["dur"]),
                   key=lambda event: event["ts"])
    starts = [node["ts"] + offset_us for node in nodes]
    launches = {event["args"]["correlation"]: event["ts"] for event in events
                if event.get("cat") in ("cuda_runtime", "cuda_driver")
                and "correlation" in event.get("args", {})}
    scopes = scope_by_node(args.raw, root / "optimized.onnx")
    node_ms: Counter[str] = Counter()
    op_ms: Counter[str] = Counter()
    scope_ms: Counter[str] = Counter()
    copies_ms: Counter[str] = Counter()
    scope_op_ms: Counter[tuple[str, str]] = Counter()
    rows = []
    for event in events:
        category = event.get("cat")
        if category in ("gpu_memcpy", "gpu_memset"):
            copies_ms[event["name"]] += event["dur"] / 1000
        if category != "kernel":
            continue
        ms = event["dur"] / 1000
        launch = launches.get(event["args"]["correlation"])
        index = bisect.bisect_right(starts, launch) - 1 if launch is not None else -1
        if index < 0 or launch > starts[index] + nodes[index]["dur"]:
            node_name, op = "unmatched", "unmatched"
            scope = "unclassified"
        else:
            node = nodes[index]
            node_name = node["name"].removesuffix("_kernel_time")
            op = node["args"]["op_name"]
            scope = scopes.get(node_name) or shape_scope(node)
        node_ms[node_name] += ms
        op_ms[op] += ms
        scope_ms[scope] += ms
        scope_op_ms[scope, op] += ms
        rows.append({"node": node_name, "op": op, "scope": scope,
                     "kernel": event["name"], "ms": ms})
    result = {
        "kernel_ms": sum(op_ms.values()), "launches": len(rows),
        "scope_ms": dict(scope_ms.most_common()), "op_ms": dict(op_ms.most_common()),
        "copy_and_set_ms": dict(copies_ms.most_common()),
        "node_ms": dict(node_ms.most_common()),
        "scope_op_ms": {f"{scope} / {op}": ms for (scope, op), ms in scope_op_ms.most_common()},
        "attribution": rows,
    }
    (root / "attribution.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("node_ms", "attribution")},
                     indent=2))


if __name__ == "__main__":
    main()
