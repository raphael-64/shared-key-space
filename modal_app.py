"""Run the sks CLI on a Modal GPU.

    modal run modal_app.py --cmd "build-facts --shots 3 --out data/facts_fs3.jsonl"
    modal run --detach modal_app.py --e1 configs/three_models.yaml       # E1, one GPU per pair
    modal run --detach modal_app.py --e2 configs/three_models.yaml       # E2, needs E1's results
    modal run --detach modal_app.py --e4 configs/eight_models.yaml       # E4, needs E2's
    modal run --detach modal_app.py --e1 configs/eight_models.yaml       # direct maps, 56 pairs
    modal run --detach modal_app.py --ci configs/eight_models.yaml       # needs E1's and E4's
    modal run --detach modal_app.py --ceiling configs/eight_models.yaml  # diagnostic
    modal volume get shared-key-space results/ci/eight_models.json .     # fetch results

--detach keeps the run alive if this machine disconnects.

Everything the CLI writes (data/, artifacts/, results/, the Hugging Face cache) lives on the
`shared-key-space` volume. Gated models need a Modal secret named `huggingface` holding
HF_TOKEN:

    modal secret create huggingface HF_TOKEN=<your token>
"""

import modal

app = modal.App("shared-key-space")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "transformers>=4.50",
        "accelerate>=1.0",
        "datasets>=3.0",
        "numpy>=1.26",
        "scipy>=1.11",
        "pyyaml>=6.0",
        "tqdm>=4.66",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("shared_key_space")
    .add_local_dir("configs", "/root/configs")
)
volume = modal.Volume.from_name("shared-key-space", create_if_missing=True)
common = {
    "image": image,
    "volumes": {"/vol": volume},
    "secrets": [modal.Secret.from_name("huggingface")],
    "timeout": 12 * 60 * 60,
    "memory": 65536,
    "retries": 2,  # GPU containers can be preempted; every stage is safe to rerun
}


GPU = "H100"  # 80 GB, fits the 7-9B models; a smaller card is enough for the three small ones


def _enter(config: str | None = None) -> dict | None:
    """chdir to the volume (relative data/ and artifacts/ paths land there), see the latest
    files other containers committed, and load a config if one is named."""
    import os

    import yaml

    os.chdir("/")  # a volume cannot reload while the cwd is inside it
    volume.reload()
    os.chdir("/vol")
    if config is None:
        return None
    with open("/root/" + config) as f:
        return yaml.safe_load(f)


@app.function(gpu=GPU, **common)
def run(cmd: str) -> None:
    """Any CLI command on one GPU."""
    import shlex

    from shared_key_space.cli import main

    _enter()
    try:
        main(["/root/" + a if a.startswith("configs/") else a for a in shlex.split(cmd)])
    finally:
        volume.commit()


@app.function(gpu=GPU, **common)
def extract_one(config: str, model: str) -> None:
    from shared_key_space import e1

    cfg = _enter(config)
    e1.ensure_keys(cfg, e1.selected_facts(cfg), only=model)
    volume.commit()


@app.function(gpu=GPU, **common)
def pair_one(config: str, donor: str, recipient: str) -> list[dict]:
    from shared_key_space import e1

    return e1.run_recipient(_enter(config), recipient, [donor])


@app.function(nonpreemptible=True, **common)
def e1_parallel(config: str) -> dict:
    """E1 fanned out: one GPU per model for extraction, then one GPU per ordered pair."""
    from shared_key_space import e1

    cfg = _enter(config)
    models = cfg["models"]
    list(extract_one.starmap([(config, m) for m in models]))
    jobs = [(config, a, b) for b in models for a in models if a != b]
    pairs = [p for result in pair_one.starmap(jobs) for p in result]
    _enter()  # pick up the keys the extraction containers wrote
    out = e1.finalize(cfg, pairs)
    volume.commit()
    return {k: v for k, v in out.items() if k != "pairs"}


@app.function(gpu=GPU, **common)
def e2_hub(config: str, hub: str) -> dict:
    from shared_key_space import e2

    return e2.stage_hub(_enter(config), hub)


@app.function(gpu=GPU, **common)
def e2_recv(config: str, model: str, hub_layers: dict) -> dict:
    from shared_key_space import e2

    return e2.stage_recv(_enter(config), model, hub_layers)


@app.function(gpu=GPU, **common)
def e2_test(config: str, recipient: str, layers: dict, pairs: list) -> list[dict]:
    from shared_key_space import e2

    return e2.stage_test(_enter(config), recipient, layers, pairs)


@app.function(nonpreemptible=True, **common)
def e2_parallel(config: str) -> dict:
    """E2 fanned out: each of its three stages runs one GPU per model."""
    from shared_key_space import e2

    cfg = _enter(config)
    models = cfg["models"]
    hubs = list(e2_hub.starmap([(config, m) for m in models]))
    hub_layers = {h["hub"]: h["hub_layer"] for h in hubs}
    recvs = list(e2_recv.starmap([(config, m, hub_layers) for m in models]))
    layers = e2.choose_layers(hubs, recvs)
    pairs = e2.e1_pairs(cfg)
    rows = [r for rs in e2_test.starmap([(config, m, layers, pairs) for m in models]) for r in rs]
    out = e2.finalize(cfg, hubs, recvs, layers, rows)
    volume.commit()
    return {
        k: out[k]
        for k in ("layers", "summary", "chosen_hub", "chosen_hub_median_ratio", "gate_2_pass")
    }


@app.function(gpu=GPU, **common)
def try_extract(config: str, model: str) -> str | None:
    """Extract one model's keys; returns the error text instead of raising (a gated model
    whose licence is not accepted should not sink the other models)."""
    from shared_key_space import e1

    cfg = _enter(config)
    try:
        e1.ensure_keys(cfg, e1.selected_facts(cfg), only=model)
    except Exception as e:  # noqa: BLE001 - reported back to the orchestrator
        return f"{type(e).__name__}: {str(e)[:300]}"
    finally:
        volume.commit()
    return None


@app.function(gpu=GPU, **common)
def e4_hub(config: str, models: list) -> dict:
    from shared_key_space import e2

    cfg = {**_enter(config), "models": models}
    return e2.stage_hub(cfg, cfg["hub"])


@app.function(gpu=GPU, **common)
def e4_recv(config: str, model: str, models: list, hub_layers: dict) -> dict:
    from shared_key_space import e2

    return e2.stage_recv({**_enter(config), "models": models}, model, hub_layers)


@app.function(gpu=GPU, **common)
def e4_test(config: str, recipient: str, models: list, layers: dict, hub_layer: int) -> list:
    from shared_key_space import e4

    return e4.stage_test({**_enter(config), "models": models}, recipient, layers, hub_layer)


@app.function(nonpreemptible=True, **common)
def e4_parallel(config: str) -> dict:
    """E4 fanned out: extraction, then each stage, one GPU per model."""
    from shared_key_space import e4

    cfg = _enter(config)
    errors = dict(zip(cfg["models"], try_extract.starmap([(config, m) for m in cfg["models"]])))
    missing = [{"model": m, "error": e} for m, e in errors.items() if e]
    models = [m for m in cfg["models"] if not errors[m]]
    hub = cfg["hub"]
    if hub not in models:
        raise RuntimeError(f"hub {hub} has no keys: {errors[hub]}")
    cfg = {**cfg, "models": models}
    hub_info = e4_hub.remote(config, models)
    hub_layers = {hub: hub_info["hub_layer"]}
    recvs = list(e4_recv.starmap([(config, m, models, hub_layers) for m in models if m != hub]))
    layers = e4.choose_layers(cfg, hub_info, recvs)
    jobs = [(config, m, models, layers, hub_info["hub_layer"]) for m in models if m in layers]
    rows = [r for rs in e4_test.starmap(jobs) for r in rs]
    _enter()
    out = e4.finalize(cfg, layers, hub_info, rows, missing)
    volume.commit()
    return {k: v for k, v in out.items() if k not in ("rows", "config")}


@app.function(gpu=GPU, **common)
def ci_test(config: str, recipient: str, setup: dict) -> list:
    from shared_key_space import ci

    return ci.stage_test(_enter(config), recipient, setup)


@app.function(nonpreemptible=True, **common)
def ci_parallel(config: str) -> dict:
    """Per-swap outcomes for every pair (one GPU per receiving model), then the bootstrap."""
    from shared_key_space import ci

    cfg = _enter(config)
    s = ci.setup(cfg)
    rows = [r for rs in ci_test.starmap([(config, m, s) for m in cfg["models"]]) for r in rs]
    out = ci.finalize(cfg, s, rows)
    volume.commit()
    return out["summary"]


@app.function(gpu=GPU, **common)
def ceiling_one(config: str, model: str) -> dict:
    from shared_key_space import ceiling

    return ceiling.stage_model(_enter(config), model)


@app.function(nonpreemptible=True, **common)
def ceiling_parallel(config: str) -> dict:
    """The self-swap ceiling diagnostic, one GPU per model."""
    from shared_key_space import ceiling

    cfg = _enter(config)
    rows = list(ceiling_one.starmap([(config, m) for m in cfg["models"]]))
    out = ceiling.finalize(cfg, rows)
    volume.commit()
    return out["median"]


@app.local_entrypoint()
def main(
    cmd: str = "",
    e1: str = "",
    e2: str = "",
    e4: str = "",
    ci: str = "",
    ceiling: str = "",
) -> None:
    """--cmd "<cli args>" runs one command; --e1 / --e2 / --e4 / --ci / --ceiling <config>
    fan out over GPUs."""
    if ceiling:
        print(ceiling_parallel.remote(ceiling))
    elif ci:
        print(ci_parallel.remote(ci))
    elif e4:
        print(e4_parallel.remote(e4))
    elif e1:
        print(e1_parallel.remote(e1))
    elif e2:
        print(e2_parallel.remote(e2))
    else:
        run.remote(cmd)
