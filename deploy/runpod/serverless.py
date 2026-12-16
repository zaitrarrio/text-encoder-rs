#!/usr/bin/env python3
"""Superseded by the gateway's /admin apply (docs/PLACEMENT.md), which also places the
encoders; kept for a deployment without it.

Create (or find) one scale-to-zero RunPod load-balancing endpoint per
worker in deploy/runpod/catalog.json (each serving several encoder ids,
ENCODER_IDS), and print the gateway's ORIGIN_* line for every id, for
deploy/cloudflare/wrangler.toml.

    RUNPOD_API_KEY=… WEIGHTS_TOKEN=… IMAGE=ghcr.io/zaitrarrio/text-encoder-rs:cuda-<sha> \
        python3 deploy/runpod/serverless.py [worker …]      # default: every worker

Each worker boots the image, fetches its plan from the gateway
(GATEWAY/_weights/plan/<worker>, WEIGHTS_TOKEN as a header) into
/models/<dir per id> with weights-rs, loads every id, and answers /ping.
Workers: 0 minimum, MAX_WORKERS maximum (1: the account's quota is 10
workers across every endpoint), IDLE_S (120) idle seconds before
scale-down. An endpoint that already exists under the same name is kept as
it is (its id is printed). Resources are named after the catalog's workers
(`te-…`); nothing else on the account is touched.
"""
import json, os, re, sys, urllib.request

API = "https://rest.runpod.io/v1" if os.environ.get("RUNPOD_REST_V1") else "https://api.runpod.io/v2"
KEY = os.environ.get("RUNPOD_API_KEY", "")
GATEWAY = os.environ.get("GATEWAY", "https://text-encoding.media.gia.sh")
IMAGE = os.environ["IMAGE"]
TOKEN = os.environ["WEIGHTS_TOKEN"]
CATALOG = json.load(open(os.path.join(os.path.dirname(__file__), "catalog.json")))


def call(method, path, body=None):
    req = urllib.request.Request(
        API + path, method=method, data=None if body is None else json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": f"Bearer {KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{method} {path}: {e.code} {e.read().decode()[:500]}")


def origin_var(eid):
    return "ORIGIN_" + re.sub(r"[/.\-@]", "_", eid.upper())


def main(names):
    templates = {t["name"]: t for t in call("GET", "/templates").get("templates", [])}
    endpoints = {e["name"]: e for e in call("GET", "/serverless").get("endpoints", [])}
    for name in names:
        spec = CATALOG["workers"][name]
        if name in endpoints:
            ep = endpoints[name]
        else:
            tpl = templates.get(name) or call("POST", "/templates", {
                "name": name, "image": IMAGE, "serverless": True, "disk": spec["disk_gb"],
                "ports": ["8790/http"],
                "env": {
                    "ENCODER_IDS": ",".join(spec["ids"]), "BACKEND": "cuda",
                    "MODEL_DIR": "/models", "CACHE": "memory",
                    "PORT": "8790", "PORT_HEALTH": "8790",
                    "WEIGHTS_PLAN_URL": f"{GATEWAY}/_weights/plan/{name}",
                    "WEIGHTS_TOKEN": TOKEN,
                },
            })
            ep = call("POST", "/serverless", {
                "name": name, "type": "LOAD_BALANCER", "templateId": tpl["id"],
                "gpu": {"pools": spec["gpu_pools"], "count": 1, "minCudaVersion": "13.0"},
                "workers": {"min": 0, "max": int(os.environ.get("MAX_WORKERS", "1")),
                            "idleTimeout": int(os.environ.get("IDLE_S", "120")),
                            "initTimeout": 1800},
                "scaling": {"type": "REQUEST_COUNT", "requestCount": 4},
                "flashboot": "FLASHBOOT",
            })
        for eid in spec["ids"]:
            print(f'{origin_var(eid)} = "https://{ep["id"]}.api.runpod.ai"  # {name}', flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CATALOG["workers"]))
