"""One bounded snapshot publisher for all UI clients; no per-client queues or engine work."""
import json
import socket
import threading
import time


class UIState:
    def __init__(self, router):
        self.router = router
        self.cv = threading.Condition()
        self.stop = threading.Event()
        self.clients = threading.BoundedSemaphore(8)
        self.version = 0
        self.frame = None
        self.worker = None

    def start(self):
        with self.cv:
            if not self.stop.is_set() and (self.worker is None or not self.worker.is_alive()):
                self.worker = threading.Thread(target=self._run, daemon=True)
                self.worker.start()

    def _key(self):
        router = self.router
        with router.cv:
            key = [id(router.current), tuple((id(t), t.state) for t in router.queue),
                   None if not router.swap else (id(router.swap["svc"]), router.swap["phase"])]
        if router.registry is not None:                  # the start-up checks' progress is part of the picture
            key.append(tuple(slot.state for slot in router.registry.slots) + (router.registry.done,))
        for svc in list(router.services):
            with svc.status_lock:
                states = [svc.status] + [st for st, _ in svc.live_reqs.values()]
                key.append((svc.loading, svc.requests_done, tuple(svc.waiting),
                            tuple((s.get("started"), s.get("busy"), s.get("first_token"),
                                   s.get("phase"), s.get("queued")) for s in states)))
            key.append((svc.loaded(), getattr(svc.engine, "asleep", False)))
        return key

    def _run(self):
        previous, deadline, last_error = None, 0, None
        while not self.stop.is_set():
            try:
                key = self._key()
                if key != previous or time.monotonic() >= deadline:
                    data = self.router.metrics(self.router.shown(), include_slots=True) if self.router.services \
                        else self.router.starting_frame()
                    frame = b"event: state\ndata: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"
                    with self.cv:
                        self.frame = frame
                        self.version += 1
                        self.cv.notify_all()
                    previous, deadline = key, time.monotonic() + 1
                last_error = None
            except Exception as e:
                err = (type(e), str(e))
                if err != last_error:
                    print(f"[server] warning: UI state update failed ({str(e) or type(e).__name__})", flush=True)
                    last_error = err
            self.stop.wait(.1)

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
            worker = self.worker
        if worker is not None:
            worker.join(timeout=5)


def stream_state(handler, state):
    if not state.clients.acquire(blocking=False):
        handler._json(503, {"error": {"message": "Too many UI streams (maximum 8)"}})
        return
    got_timeout = False
    try:
        timeout = handler.connection.gettimeout()
        got_timeout = True
        state.start()
        handler.connection.settimeout(5)
        handler._sse()
        handler.close_connection = True
        version = 0
        while not state.stop.is_set():
            with state.cv:
                state.cv.wait_for(lambda: state.stop.is_set() or state.version != version, timeout=10)
                if state.stop.is_set():
                    break
                frame = state.frame if version != state.version else None
                version = state.version
            handler.wfile.write(frame or b": heartbeat\n\n")
            handler.wfile.flush()
    except OSError:
        pass
    finally:
        try:
            if got_timeout:
                handler.connection.settimeout(timeout)
        except OSError:
            pass
        finally:
            state.clients.release()


MAP_CLIENTS = threading.BoundedSemaphore(8)


def stream_map(handler, router, stop):
    """The expert map's lookups as the engine counts them (console.py's XHOT lines), one event a line: a JSON string
    `<cell>[:<count>],...`. The shown model's console is looked up again every second, so a swap or a restart goes on."""
    if not MAP_CLIENTS.acquire(blocking=False):
        handler._json(503, {"error": {"message": "Too many map streams (maximum 8)"}})
        return
    got_timeout = False
    try:
        timeout = handler.connection.gettimeout()
        got_timeout = True
        handler.connection.settimeout(5)
        handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # small events, each sent at once
        handler._sse()
        handler.close_connection = True
        console, seq, beat = None, 0, time.monotonic()
        while not stop.is_set():
            now = getattr(router.shown().engine, "console", None)
            if now is None or not hasattr(now, "hot_since"):
                time.sleep(1)
                lines = []
            else:
                if now is not console:
                    console, seq = now, now.hot_seq       # a new stream starts at the present
                seq, lines = now.hot_since(seq, 1.0)
            if lines:
                handler.wfile.write(b"".join(b'data: "' + s.encode("ascii", "replace") + b'"\n\n' for s in lines))
                handler.wfile.flush()
                beat = time.monotonic()
            elif time.monotonic() - beat >= 10:
                handler.wfile.write(b": heartbeat\n\n")
                handler.wfile.flush()
                beat = time.monotonic()
    except OSError:
        pass
    finally:
        try:
            if got_timeout:
                handler.connection.settimeout(timeout)
        except OSError:
            pass
        finally:
            MAP_CLIENTS.release()
