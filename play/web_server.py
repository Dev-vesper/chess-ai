"""Web GUI server for playing chess against the model.

Pure standard-library HTTP server (no web framework) serving a single-page
board UI from ``play/web/`` and a small JSON API backed by ``engine.search``
and ``policy.inference``.

    python -m play.web_server                       # http://127.0.0.1:8000/
    python -m play.web_server --host 0.0.0.0        # also reachable from your LAN
    python -m play.web_server --device numpy --depth 3 --open
"""
import argparse
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess

from engine.search import search_root, TEMPERATURE_TAU
from policy.inference import get_policy, load_model
from policy.torchnet import resolve_device, device_label

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_BODY = 64 * 1024
MAX_SESSIONS = 100
DEPTH_CHOICES = (1, 2, 3)
COLOR_NAMES = {chess.WHITE: "white", chess.BLACK: "black"}
PIECE_NAMES = {"q": chess.QUEEN, "r": chess.ROOK, "b": chess.BISHOP, "n": chess.KNIGHT,
               "queen": chess.QUEEN, "rook": chess.ROOK, "bishop": chess.BISHOP,
               "knight": chess.KNIGHT}
STATIC_FILES = {
    "index.html": ("text/html; charset=utf-8", True),
    "style.css": ("text/css; charset=utf-8", True),
    "app.js": ("application/javascript; charset=utf-8", True),
    "favicon.svg": ("image/svg+xml", True),
}


# ---------------------------------------------------------------------------
# Pure helpers (also exercised by play.web_selftest)
# ---------------------------------------------------------------------------

def status_of(board):
    """Game-over status using the same rules as play.play (claimable draws end the game)."""
    def done(reason, result=None):
        return {"over": True, "result": result or board.result(claim_draw=True), "reason": reason}

    if board.is_checkmate():
        return done("checkmate")
    if board.is_stalemate():
        return done("stalemate")
    if board.is_insufficient_material():
        return done("insufficient material")
    if board.is_fivefold_repetition():
        return done("fivefold repetition")
    if board.is_seventyfive_moves():
        return done("75-move rule")
    if board.can_claim_threefold_repetition():
        return done("threefold repetition")
    if board.can_claim_fifty_moves():
        return done("50-move rule")
    return {"over": False, "result": None, "reason": None}


def resolve_move(board, from_sq, to_sq, promotion=None):
    """Turn a UI move (from/to square names + optional promotion piece) into a legal chess.Move."""
    try:
        frm = chess.parse_square(str(from_sq))
        to = chess.parse_square(str(to_sq))
    except ValueError:
        raise ValueError("invalid square")
    promo = None
    if promotion not in (None, ""):
        key = str(promotion).lower()
        if key not in PIECE_NAMES:
            raise ValueError("invalid promotion piece")
        promo = PIECE_NAMES[key]

    candidates = [m for m in board.legal_moves if m.from_square == frm and m.to_square == to]
    if not candidates:
        raise ValueError("illegal move")
    if promo is not None:
        for m in candidates:
            if m.promotion == promo:
                return m
        raise ValueError("illegal promotion")
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("promotion required")


def _clamp_int(value, lo, hi, default):
    try:
        return max(lo, min(hi, int(value)))
    except (TypeError, ValueError):
        return default


def _clamp_float(value, lo, hi, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if v != v:                                   # NaN
        return default
    return max(lo, min(hi, v))


def validate_settings(data, fallback):
    """Clamp UI-supplied engine settings to safe ranges (depth 0 = model only, no search)."""
    return {
        "depth": _clamp_int(data.get("depth", fallback["depth"]), 0, 4, fallback["depth"]),
        "top_k": _clamp_int(data.get("top_k", fallback["top_k"]), 1, 40, fallback["top_k"]),
        "tau": _clamp_float(data.get("tau", fallback["tau"]), 0.0, 10.0, fallback["tau"]),
        "time_limit": _clamp_float(data.get("time_limit", fallback.get("time_limit", 4.0)),
                                   0.0, 60.0, fallback.get("time_limit", 4.0)),
    }


# ---------------------------------------------------------------------------
# Game session
# ---------------------------------------------------------------------------

class Session:
    def __init__(self, sid, human_color, settings):
        self.id = sid
        self.board = chess.Board()
        self.human_color = human_color
        self.history = []            # [{uci, san, color}]
        self.settings = settings
        self.engine_last = None      # last engine move + its root analysis
        self.lock = threading.RLock()
        self.touched = time.time()

    def _over(self):
        return status_of(self.board)["over"]

    def _color_of_index(self, i):
        return "white" if i % 2 == 0 else "black"

    def state(self, net, device_lock=None):
        with self.lock:
            b = self.board
            status = status_of(b)
            legal = {}
            for m in b.legal_moves:
                legal.setdefault(chess.square_name(m.from_square), [])
                to = chess.square_name(m.to_square)
                if to not in legal[chess.square_name(m.from_square)]:
                    legal[chess.square_name(m.from_square)].append(to)
            last_move = None
            if self.history:
                uci = self.history[-1]["uci"]
                last_move = {"from": uci[:2], "to": uci[2:4]}
            human_turn = (not status["over"]) and b.turn == self.human_color
            prior_top = []
            if human_turn:
                if device_lock is not None:
                    with device_lock:            # the network runs on one device
                        policy = get_policy(net, b)
                else:
                    policy = get_policy(net, b)
                for mv, prob in sorted(policy.items(), key=lambda kv: -kv[1])[:5]:
                    prior_top.append({"uci": mv.uci(), "san": b.san(mv), "prior": round(prob, 4)})
            check_sq = None
            king_sq = b.king(b.turn) if b.is_check() else None
            if king_sq is not None:
                check_sq = chess.square_name(king_sq)
            return {
                "id": self.id,
                "fen": b.fen(),
                "turn": COLOR_NAMES[b.turn],
                "human_color": COLOR_NAMES[self.human_color],
                "engine_color": COLOR_NAMES[not self.human_color],
                "legal": legal,
                "history": list(self.history),
                "last_move": last_move,
                "in_check": b.is_check(),
                "check_square": check_sq,
                "status": status,
                "human_turn": human_turn,
                "can_undo": any(self._color_of_index(i) == COLOR_NAMES[self.human_color]
                                for i in range(len(self.history))),
                "settings": dict(self.settings),
                "engine": self.engine_last,
                "prior_top": prior_top,
            }

    def apply_human_move(self, from_sq, to_sq, promotion):
        with self.lock:
            if self._over():
                raise ValueError("game is over")
            if self.board.turn != self.human_color:
                raise ValueError("not your turn")
            move = resolve_move(self.board, from_sq, to_sq, promotion)
            san = self.board.san(move)
            self.board.push(move)
            self.history.append({"uci": move.uci(), "san": san, "color": COLOR_NAMES[self.human_color]})
            self.engine_last = None
            self.touched = time.time()

    def _apply_model_move(self, net):
        """Play the model's own top prediction (no search) — instant."""
        b = self.board
        policy = get_policy(net, b)
        if not policy:
            return None
        # promotions share one policy slot; prefer queen when tied
        ordered = sorted(policy.items(), key=lambda kv: (-kv[1], kv[0].promotion != chess.QUEEN))
        move = ordered[0][0]
        san = b.san(move)
        payload = {
            "uci": move.uci(),
            "san": san,
            "score": 0.0,
            "lam": 0.0,
            "mode": "model",
            "info": [{
                "uci": m.uci(),
                "san": b.san(m),
                "score": 0.0,
                "prior": round(float(p), 4),
                "combined": 0.0,
            } for m, p in ordered[:6]],
        }
        b.push(move)
        self.history.append({"uci": move.uci(), "san": san,
                             "color": COLOR_NAMES[not self.human_color]})
        self.engine_last = payload
        self.touched = time.time()
        return payload

    def apply_engine_move(self, net):
        with self.lock:
            if self._over() or self.board.turn == self.human_color:
                return None
            b = self.board
            s = self.settings
            if s["depth"] == 0:
                return self._apply_model_move(net)
            move, score, info = search_root(
                b, net, depth=s["depth"], top_k=s["top_k"], tau=s["tau"],
                time_limit=s.get("time_limit") or None)
            if move is None:
                return None
            san = b.san(move)
            top = sorted(info, key=lambda x: -x[3])[:6]
            payload = {
                "uci": move.uci(),
                "san": san,
                "score": round(float(score), 1),
                "lam": round(float(top[0][4]), 2) if top else 0.0,
                "mode": "search",
                "info": [{
                    "uci": m.uci(),
                    "san": b.san(m),
                    "score": round(float(sc), 1),
                    "prior": round(float(pr), 4),
                    "combined": round(float(cb), 1),
                } for m, sc, pr, cb, _ in top],
            }
            if not top:
                payload["note"] = "time limit reached before the first root move finished"
            b.push(move)
            self.history.append({"uci": move.uci(), "san": san,
                                 "color": COLOR_NAMES[not self.human_color]})
            self.engine_last = payload
            self.touched = time.time()
            return payload

    def undo(self):
        with self.lock:
            human = COLOR_NAMES[self.human_color]
            last_human = None
            for i in range(len(self.history) - 1, -1, -1):
                if self._color_of_index(i) == human:
                    last_human = i
                    break
            if last_human is None:
                return False
            while len(self.history) > last_human:
                self.board.pop()
                self.history.pop()
            self.engine_last = None
            self.touched = time.time()
            return True


# ---------------------------------------------------------------------------
# Application state + HTTP handler
# ---------------------------------------------------------------------------

class App:
    def __init__(self, net, backend, defaults, model_path="model.npz"):
        self.net = net
        self.backend = backend
        self.model_path = model_path
        self.defaults = dict(defaults)
        self.sessions = {}
        self.lock = threading.Lock()
        self.engine_lock = threading.Lock()      # serialize device use across sessions

    def create(self, data):
        color = str(data.get("color", "white")).lower()
        if color not in ("white", "black"):
            raise ValueError("color must be 'white' or 'black'")
        settings = validate_settings(data, self.defaults)
        sid = secrets.token_urlsafe(12)
        sess = Session(sid, chess.WHITE if color == "white" else chess.BLACK, settings)
        with self.lock:
            self.sessions[sid] = sess
            if len(self.sessions) > MAX_SESSIONS:
                oldest = sorted(self.sessions.values(), key=lambda s: s.touched)[:len(self.sessions) - MAX_SESSIONS]
                for s in oldest:
                    self.sessions.pop(s.id, None)
        return sess

    def get(self, sid):
        with self.lock:
            sess = self.sessions.get(sid or "")
        if sess is None:
            raise KeyError("unknown game id")
        return sess


class Handler(BaseHTTPRequestHandler):
    server_version = "chess-ai-web/1.0"
    protocol_version = "HTTP/1.1"

    # ----- plumbing -----
    @property
    def app(self):
        return self.server.app          # type: ignore[attr-defined]

    def log_message(self, format, *args):
        if not getattr(self.server, "quiet", False):
            sys.stderr.write("[web] %s %s\n" % (self.address_string(), format % args))

    def _send(self, code, body, content_type, cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send(code, body, "application/json; charset=utf-8")

    def _error(self, code, message):
        self._json(code, {"error": message})

    def _read_json(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("invalid Content-Length")
        if length < 0 or length > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("invalid JSON body")
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_static(self, name):
        if name not in STATIC_FILES or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            self._error(404, "not found")
            return
        path = WEB_DIR / name
        if not path.is_file():
            self._error(404, "not found")
            return
        ctype, _ = STATIC_FILES[name]
        self._send(200, path.read_bytes(), ctype)

    # ----- routes -----
    def do_GET(self):
        path, _, query = self.path.partition("?")
        try:
            if path in ("/", "/index.html"):
                self._serve_static("index.html")
            elif path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
            elif path == "/api/health":
                self._json(200, {"ok": True, "device": device_label(self.app.backend),
                                 "model": self.app.model_path})
            elif path == "/api/state":
                params = dict(kv.split("=", 1) for kv in query.split("&") if "=" in kv)
                sid = params.get("id", "")
                try:
                    sess = self.app.get(sid)
                except KeyError:
                    self._error(404, "unknown game id")
                    return
                self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock)})
            else:
                self._error(404, "not found")
        except Exception as exc:                      # keep the server alive, report cleanly
            self._error(500, f"server error: {exc}")

    def do_HEAD(self):
        self.do_GET()

    def do_POST(self):
        path = self.path.partition("?")[0]
        routes = {
            "/api/new": self._post_new,
            "/api/move": self._post_move,
            "/api/engine": self._post_engine,
            "/api/undo": self._post_undo,
            "/api/settings": self._post_settings,
        }
        handler = routes.get(path)
        if handler is None:
            self._error(404, "not found")
            return
        try:
            data = self._read_json()
            handler(data)
        except ValueError as exc:
            self._error(400, str(exc))
        except KeyError as exc:
            self._error(404, str(exc).strip("'"))
        except Exception as exc:
            self._error(500, f"server error: {exc}")

    def _post_new(self, data):
        sess = self.app.create(data)
        self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock)})

    def _post_move(self, data):
        sess = self.app.get(data.get("id"))
        sess.apply_human_move(data.get("from"), data.get("to"), data.get("promotion"))
        self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock)})

    def _post_engine(self, data):
        sess = self.app.get(data.get("id"))
        with self.app.engine_lock:
            payload = sess.apply_engine_move(self.app.net)
        self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock), "engine_move": payload})

    def _post_undo(self, data):
        sess = self.app.get(data.get("id"))
        undone = sess.undo()
        self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock), "undone": undone})

    def _post_settings(self, data):
        sess = self.app.get(data.get("id"))
        with sess.lock:
            sess.settings = validate_settings(data, sess.settings)
        self._json(200, {"state": sess.state(self.app.net, self.app.engine_lock)})


class ChessHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind the same port and
    # silently steal connections; only enable it on POSIX.
    allow_reuse_address = (os.name != "nt")

    def __init__(self, address, app, quiet=False):
        self.app = app
        self.quiet = quiet
        super().__init__(address, Handler)


def _lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        finally:
            s.close()
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description="Web GUI to play chess against the model.")
    ap.add_argument("--host", default="127.0.0.1",
                    help="bind address (use 0.0.0.0 to allow other devices on your network)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="model.npz")
    ap.add_argument("--device", default="auto",
                    help="auto | numpy | cpu | dml | cuda")
    ap.add_argument("--depth", type=int, default=2,
                    help="default search depth: 0 = model only (no search), 1-3 recommended")
    ap.add_argument("--top-k", type=int, default=8, help="default root prior truncation")
    ap.add_argument("--tau", type=float, default=TEMPERATURE_TAU, help="default prior weight")
    ap.add_argument("--time-limit", type=float, default=4.0,
                    help="default search time cap in seconds (0 = no limit)")
    ap.add_argument("--open", action="store_true", help="open the GUI in the default browser")
    a = ap.parse_args()

    backend = resolve_device(a.device)
    net = load_model(a.model, device=backend)
    defaults = validate_settings(
        {"depth": a.depth, "top_k": a.top_k, "tau": a.tau, "time_limit": a.time_limit},
        {"depth": 2, "top_k": 8, "tau": TEMPERATURE_TAU, "time_limit": 4.0})
    app = App(net, backend, defaults, model_path=a.model)
    try:
        server = ChessHTTPServer((a.host, a.port), app)
    except OSError as exc:
        print(f"error: cannot bind {a.host}:{a.port}: {exc}", file=sys.stderr)
        raise SystemExit(1)
    port = server.server_address[1]
    local_url = f"http://127.0.0.1:{port}/"
    print(f"chess-ai web GUI | model: {a.model} | device: {device_label(backend)}")
    print(f"  local: {local_url}")
    if a.host in ("0.0.0.0", "::"):
        ip = _lan_ip()
        if ip:
            print(f"  network: http://{ip}:{port}/")
        print("  (listening on all interfaces; only expose this on networks you trust)")
    elif a.host not in ("127.0.0.1", "localhost"):
        print(f"  url: http://{a.host}:{port}/")
    print(f"  defaults: depth={defaults['depth']} top_k={defaults['top_k']} tau={defaults['tau']} "
          f"time_limit={defaults['time_limit']}s | Ctrl+C to stop")
    if a.open:
        threading.Timer(0.4, lambda: webbrowser.open(local_url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
