"""Integration tests for the headless Stonefish Safe local REST API (`src/api_server.py`)."""

from __future__ import annotations

import json
import threading
import urllib.request

from src.api_server import StonefishApiService, create_api_server


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def test_api_server_endpoints_end_to_end():
    svc = StonefishApiService()
    server = create_api_server("127.0.0.1", 0, service=svc)
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Health & Safe Core telemetry
        health = _get_json(f"{base}/api/health")
        assert health["ok"] is True
        assert health["mode"] == "safe_core"
        assert health["operator_count"] >= 300
        assert health["codebook_k_3x3"] >= 8
        assert health["codebook_k_4x3"] >= 8

        # 2. Operators search with Korean chosung
        ops = _get_json(f"{base}/api/operators?q=%E3%85%85%E3%85%82%E3%85%87%E3%85%85&limit=10")  # ㅅㅂㅇㅅ
        assert ops["total"] >= 1
        assert any("실버애쉬" in o["name"] for o in ops["items"])

        # 3. Similar loadouts
        sim = _get_json(f"{base}/api/loadout/similar?query=char_172_svrash&skill=3&top_k=5")
        assert sim["source"]["char_id"] == "char_172_svrash"
        assert len(sim["matches"]) == 5

        # 4. Stage list & stage detail with 3x3 + 4x3 patterns
        st_list = _get_json(f"{base}/api/stages?q=1-7&limit=10")
        assert st_list["total"] >= 1
        detail = _get_json(f"{base}/api/stages/1-7")
        assert detail["code"] == "1-7"
        assert detail["patterns"]["total_patches_3x3"] > 0
        assert detail["patterns"]["total_patches_4x3"] > 0
        assert len(detail["patterns"]["dominant_motifs"]) >= 4

        # 5. Next-operator directional/talent synergy endpoint
        next_op = _post_json(
            f"{base}/api/synergy/next-op",
            {"stage_id": "7-18", "seeds": ["글래디아#S1"], "top_k": 5},
        )
        assert next_op["stage_code"] == "7-18"
        assert len(next_op["suggestions"]) == 5
        assert any(s["group_id"] == "abyssal" for s in next_op["suggestions"])

        # 6. Min-spec recommendation
        ms = _post_json(
            f"{base}/api/recommend/min-spec",
            {"stage_id": "1-7", "target_prob": 0.65, "verify_with_sim": False},
        )
        assert ms["stage_code"] == "1-7"
        assert len(ms["members"]) >= 1
        assert len(ms["placements"]) >= 1

        # 7. Records endpoint
        recs = _get_json(f"{base}/api/records?limit=10")
        assert "total" in recs and "items" in recs
    finally:
        server.shutdown()
        server.server_close()
