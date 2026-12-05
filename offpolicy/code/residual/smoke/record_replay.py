"""Record / replay proxy for the policy-server protocol (eval/policy_server.py).  [OURS, test tool]

record: listen on --port, forward every message to the real server on --upstream_port, log (cmd, sha1(image), reply).
replay: listen on --port and answer from a recording, in order, WITHOUT a model; every incoming "act" image must have
        the same sha1 as the recorded one at that position, otherwise the first mismatch is reported.
Run with the libero env's python (any Python with numpy works). One client at a time, like eval/policy_server.py.

  python record_replay.py record --port P --upstream_port U --log rec.pkl
  python record_replay.py replay --port P --log rec.pkl [--report rep.json]
  python record_replay.py compare --log rec_a.pkl --log2 rec_b.pkl      # are two recordings identical?
"""
import argparse
import hashlib
import json
import os
import pickle
from multiprocessing.connection import Client, Listener

import numpy as np


def sha(img):
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def record(a, key):
    up = Client(("localhost", a.upstream_port), authkey=key)
    log = []
    with Listener(("localhost", a.port), authkey=key) as lst:
        print("[record] READY", flush=True)
        with lst.accept() as c:
            while True:
                try:
                    msg = c.recv()
                except EOFError:
                    break
                up.send(msg)
                rep = up.recv()
                log.append({"cmd": msg["cmd"], "img": sha(msg["image"]) if msg["cmd"] == "act" else None,
                            "rep": rep})
                c.send(rep)
                if msg["cmd"] == "close":
                    break
    pickle.dump(log, open(a.log, "wb"))
    print(f"[record] {len(log)} messages ({sum(m['cmd'] == 'act' for m in log)} act) -> {a.log}", flush=True)


def replay(a, key):
    log = pickle.load(open(a.log, "rb"))
    i, n_act, mismatch = 0, 0, None
    with Listener(("localhost", a.port), authkey=key) as lst:
        print("[replay] READY", flush=True)
        with lst.accept() as c:
            while True:
                try:
                    msg = c.recv()
                except EOFError:
                    break
                if i >= len(log):
                    mismatch = mismatch or {"at_message": i, "reason": "client sent more messages than recorded"}
                    c.send({"error": "recording exhausted"})
                    break
                m = log[i]
                if msg["cmd"] != m["cmd"] or (msg["cmd"] == "act" and sha(msg["image"]) != m["img"]):
                    if mismatch is None:
                        mismatch = {"at_message": i, "act_index": n_act, "got_cmd": msg["cmd"], "want_cmd": m["cmd"]}
                        print(f"[replay] FIRST MISMATCH {mismatch}", flush=True)
                n_act += msg["cmd"] == "act"
                c.send(m["rep"])
                i += 1
                if msg["cmd"] == "close":
                    break
    rep = {"recorded_messages": len(log), "consumed_messages": i, "act_messages": n_act, "first_mismatch": mismatch,
           "pass": mismatch is None and i == len(log)}
    print(f"[replay] {json.dumps(rep)}", flush=True)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)


def compare(a):
    A, B = pickle.load(open(a.log, "rb")), pickle.load(open(a.log2, "rb"))
    first_img, first_rep = None, None
    max_dev = 0.0
    for i, (x, y) in enumerate(zip(A, B)):
        if x["cmd"] != y["cmd"] or x["img"] != y["img"]:
            first_img = first_img if first_img is not None else i
            break
        if x["cmd"] == "act":
            d = float(np.max(np.abs(np.asarray(x["rep"]["raw"]) - np.asarray(y["rep"]["raw"]))))
            max_dev = max(max_dev, d)
            if d > 0 and first_rep is None:
                first_rep = (i, d)
    print(json.dumps({"len_a": len(A), "len_b": len(B), "first_message_with_different_image_or_cmd": first_img,
                      "first_act_with_different_reply(message, max_abs_diff)": first_rep,
                      "max_abs_raw_action_diff_before_divergence": max_dev}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["record", "replay", "compare"])
    p.add_argument("--port", type=int)
    p.add_argument("--upstream_port", type=int)
    p.add_argument("--log", required=True)
    p.add_argument("--log2")
    p.add_argument("--report")
    a = p.parse_args()
    key = os.environ.get("OCTO_LIBERO_AUTHKEY", "octo-libero").encode()
    {"record": lambda: record(a, key), "replay": lambda: replay(a, key), "compare": lambda: compare(a)}[a.mode]()
