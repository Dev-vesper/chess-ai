"""End-to-end self-test for play.web_server (no browser needed).

    python -m play.web_selftest

Starts the HTTP server on an ephemeral port, plays moves through the JSON API,
and checks game-over detection, promotion handling, undo, settings, and error
paths. Uses the NumPy backend so it is fast and independent of GPU drivers.
"""
import json
import threading
import time
import urllib.error
import urllib.request

import chess

from engine.search import search_root
from play.web_server import App, ChessHTTPServer, resolve_move, status_of
from policy.inference import load_model

START_FEN = chess.STARTING_FEN


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))

    # ---- pure helper tests ----
    b = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    try:
        resolve_move(b, "a7", "a8")
        check("promotion required without piece", False)
    except ValueError as e:
        check("promotion required without piece", "promotion" in str(e))
    mv = resolve_move(b, "a7", "a8", "q")
    check("promotion to queen", mv.promotion == chess.QUEEN and mv.uci() == "a7a8q")
    mv = resolve_move(b, "a7", "a8", "n")
    check("promotion to knight", mv.promotion == chess.KNIGHT and mv.uci() == "a7a8n")
    try:
        resolve_move(b, "a7", "a5")
        check("illegal move rejected", False)
    except ValueError:
        check("illegal move rejected", True)

    st = status_of(chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"))
    check("checkmate detected", st["over"] and st["reason"] == "checkmate" and st["result"] == "0-1", str(st))
    st = status_of(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"))
    check("stalemate detected", st["over"] and st["reason"] == "stalemate" and st["result"] == "1/2-1/2", str(st))
    st = status_of(chess.Board())
    check("start position ongoing", not st["over"])

    # ---- live server tests ----
    net = load_model("model.npz", device="numpy")

    # a search aborted by the time limit must restore the caller's board exactly
    mid = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQK2R w KQkq - 0 6")
    before = mid.fen()
    mv_t, _, _ = search_root(mid, net, depth=3, top_k=8, tau=1.0, time_limit=0.02)
    check("search timeout restores board",
          mid.fen() == before and mv_t is not None and mv_t in mid.legal_moves,
          f"move={mv_t.uci() if mv_t else None}, stack={len(mid.move_stack)}")
    defaults = {"depth": 1, "top_k": 4, "tau": 1.0, "time_limit": 4.0}
    app = App(net, "numpy", defaults, model_path="model.npz")
    srv = ChessHTTPServer(("127.0.0.1", 0), app, quiet=True)
    port = srv.server_address[1]
    base = f"http://127.0.0.1:{port}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def req(method, path, body=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        r = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(r, timeout=120) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def jreq(method, path, body=None):
        code, _, raw = req(method, path, body)
        try:
            return code, json.loads(raw.decode("utf-8"))
        except Exception:
            return code, {"raw": raw[:200].decode("utf-8", "replace")}

    try:
        code, ctype, raw = req("GET", "/")
        check("GET / serves HTML", code == 200 and "text/html" in ctype and b"chess-ai" in raw)
        for asset in ("/static/style.css", "/static/app.js", "/static/favicon.svg"):
            code, _, raw = req("GET", asset)
            check(f"GET {asset}", code == 200 and len(raw) > 100)
        code, _, _ = req("GET", "/static/../web_server.py")
        check("static path traversal blocked", code == 404)

        code, health = jreq("GET", "/api/health")
        check("GET /api/health", code == 200 and health.get("ok") is True and health.get("device"))

        # ---- play as white ----
        code, res = jreq("POST", "/api/new", {"color": "white", "depth": 1, "top_k": 4, "tau": 1.0})
        st = res.get("state", {})
        sid = st.get("id")
        check("new game as white", code == 200 and st.get("fen") == START_FEN and st.get("human_turn") is True)
        check("legal moves exposed", "e2" in st.get("legal", {}) and "e4" in st["legal"]["e2"])
        check("model prior exposed for human", len(st.get("prior_top", [])) == 5)

        code, res = jreq("POST", "/api/move", {"id": sid, "from": "e2", "to": "e4"})
        st = res["state"]
        check("human move e2e4", code == 200 and st["history"][-1]["san"] == "e4"
              and st["human_turn"] is False and st["last_move"] == {"from": "e2", "to": "e4"})
        code, res = jreq("POST", "/api/move", {"id": sid, "from": "d2", "to": "d4"})
        check("move on engine turn rejected", code == 400 and "not your turn" in res.get("error", ""))

        code, res = jreq("POST", "/api/engine", {"id": sid})
        st = res["state"]
        em = res.get("engine_move")
        check("engine replies", code == 200 and em is not None and len(st["history"]) == 2
              and st["human_turn"] is True and len(em.get("info", [])) >= 1, str(em and em.get("san")))
        check("engine move is legal SAN", em is not None and st["history"][1]["san"] == em["san"])

        code, res = jreq("POST", "/api/engine", {"id": sid})
        check("engine does nothing on human turn", code == 200 and res.get("engine_move") is None)

        code, res = jreq("POST", "/api/undo", {"id": sid})
        st = res["state"]
        check("undo reverts human+engine moves", code == 200 and res.get("undone") is True
              and st["fen"] == START_FEN and st["history"] == [] and st["can_undo"] is False)

        code, res = jreq("POST", "/api/move", {"id": sid, "from": "e2", "to": "e5"})
        check("illegal move rejected", code == 400 and "illegal" in res.get("error", ""))

        # ---- play as black: engine moves first ----
        code, res = jreq("POST", "/api/new", {"color": "black", "depth": 1, "top_k": 4, "tau": 1.0})
        st = res["state"]
        sid_b = st["id"]
        check("new game as black", code == 200 and st["human_color"] == "black" and st["human_turn"] is False)
        code, res = jreq("POST", "/api/engine", {"id": sid_b})
        st = res["state"]
        check("engine opens as white", code == 200 and res.get("engine_move") is not None
              and len(st["history"]) == 1 and st["human_turn"] is True)
        # human replies with the first legal move offered
        frm, tos = next(iter(st["legal"].items()))
        code, res = jreq("POST", "/api/move", {"id": sid_b, "from": frm, "to": tos[0]})
        check("black human move accepted", code == 200 and res["state"]["history"][-1]["color"] == "black")
        code, res = jreq("POST", "/api/engine", {"id": sid_b})
        check("engine replies as white", code == 200 and len(res["state"]["history"]) == 3)
        code, res = jreq("POST", "/api/undo", {"id": sid_b})
        check("undo as black removes human+engine moves", code == 200
              and len(res["state"]["history"]) == 1 and res["state"]["human_turn"] is True)

        # ---- settings ----
        code, res = jreq("POST", "/api/settings", {"id": sid_b, "depth": 99, "top_k": 0,
                                                   "tau": -5, "time_limit": -1})
        s = res["state"]["settings"]
        check("settings clamped", code == 200
              and s == {"depth": 4, "top_k": 1, "tau": 0.0, "time_limit": 0.0}, str(s))

        # ---- promotion through the API ----
        code, res = jreq("POST", "/api/new", {"color": "white", "depth": 1})
        sid_p = res["state"]["id"]
        sess = app.get(sid_p)
        sess.board.set_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        code, res = jreq("POST", "/api/move", {"id": sid_p, "from": "a7", "to": "a8"})
        check("promotion without piece rejected", code == 400 and "promotion" in res.get("error", ""))
        code, res = jreq("POST", "/api/move", {"id": sid_p, "from": "a7", "to": "a8", "promotion": "q"})
        check("promotion via API", code == 200 and res["state"]["history"][-1]["uci"] == "a7a8q")

        # ---- checkmate through the API ----
        code, res = jreq("POST", "/api/new", {"color": "white", "depth": 1})
        sid_m = res["state"]["id"]
        app.get(sid_m).board.set_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
        code, res = jreq("POST", "/api/move", {"id": sid_m, "from": "a1", "to": "a8"})
        st = res["state"]
        check("checkmate ends game", code == 200 and st["status"]["over"] is True
              and st["status"]["reason"] == "checkmate" and st["status"]["result"] == "1-0"
              and st["human_turn"] is False and st["can_undo"] is True)
        code, res = jreq("POST", "/api/move", {"id": sid_m, "from": "g1", "to": "f1"})
        check("moves rejected after game over", code == 400 and "over" in res.get("error", ""))

        # ---- model-only mode (depth 0): raw policy, no search ----
        code, res = jreq("POST", "/api/new", {"color": "white", "depth": 0})
        sid_m0 = res["state"]["id"]
        jreq("POST", "/api/move", {"id": sid_m0, "from": "e2", "to": "e4"})
        code, res = jreq("POST", "/api/engine", {"id": sid_m0})
        em0 = res.get("engine_move") or {}
        check("model-only mode plays raw policy", code == 200 and em0.get("mode") == "model"
              and len(res["state"]["history"]) == 2 and len(em0.get("info", [])) >= 1
              and res["state"]["history"][1]["san"] == em0.get("san"), str(em0.get("san")))

        # ---- time limit aborts a long search quickly ----
        code, res = jreq("POST", "/api/new", {"color": "white", "depth": 3, "time_limit": 0.05})
        sid_t = res["state"]["id"]
        jreq("POST", "/api/move", {"id": sid_t, "from": "e2", "to": "e4"})
        t0 = time.time()
        code, res = jreq("POST", "/api/engine", {"id": sid_t})
        dt = time.time() - t0
        em_t = res.get("engine_move") or {}
        check("time limit caps search", code == 200 and em_t.get("uci") is not None and dt < 3.0,
              f"{dt:.2f}s, move {em_t.get('san')}, note={em_t.get('note')}")
        code, res = jreq("POST", "/api/move", {"id": sid_t, "from": "d2", "to": "d4"})
        check("session playable after timed-out search", code == 200
              and len(res["state"]["history"]) == 3, str(res.get("error", "")))

        # ---- error paths ----
        code, res = jreq("GET", "/api/state?id=nope")
        check("unknown game id -> 404", code == 404)
        code, res = jreq("POST", "/api/move", {"id": "nope", "from": "e2", "to": "e4"})
        check("unknown id on move -> 404", code == 404)
        code, res = jreq("POST", "/api/new", {"color": "green"})
        check("bad color -> 400", code == 400)
        req_raw = urllib.request.Request(base + "/api/new", data=b"{not json", method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req_raw, timeout=10)
            check("bad JSON -> 400", False)
        except urllib.error.HTTPError as e:
            check("bad JSON -> 400", e.code == 400)
        code, _ = jreq("GET", "/api/nope")
        check("unknown route -> 404", code == 404)
    finally:
        srv.shutdown()
        srv.server_close()

    print("\nPASS" if ok else "\nFAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
