#!/usr/bin/env python3
"""A minimal aoe2host_v1 client (issue #188), standard library only.

It joins a seat, keeps the Town Center training villagers, builds a house when housed, and
sends idle villagers to the nearest food or wood its seat knows about. It is an example of the protocol, not a strong player.

    python3 tools/aoe2host_client.py --port 5555 --name alice --kind human
    python3 tools/aoe2host_client.py --port 5555 --rejoin 2 --token TOKEN

--kind marks the client in the match record: "human" for a person at the keyboard (or a
person's relay), "bot" for an automated client.
"""
import argparse
import json
import math
import socket
import sys

PROTOCOL = "aoe2host_v1"


class Client:
    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port))
        self.buf = b""
        self.seq = 1

    def send(self, msg):
        self.sock.sendall((json.dumps(msg, separators=(",", ":")) + "\n").encode())

    def messages(self):
        while True:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                if line:
                    yield json.loads(line)
            chunk = self.sock.recv(65536)
            if not chunk:
                return
            self.buf += chunk

    def command(self, **fields):
        fields["seq"] = self.seq
        self.seq += 1
        self.send({"type": "command", "command": fields})


HOUSE_SPOTS = [(dx, dy) for r in (5, 7, 9) for dx in (-r, 0, r) for dy in (-r, 0, r) if dx or dy]


def act(client, obs, seat, state):
    me = next((p for p in obs["players"] if p["seat"] == seat), None)
    if me is None:
        return
    food, wood = me["stock"][0], me["stock"][1]
    if not me["queue"] and food >= 50 and me["pop"] < me["cap"]:
        client.command(type="train", arg="villager")
    idle = [v for v in obs["villagers"] if v[1] == seat and v[5] == "idle"]
    tc = next((b for b in obs["buildings"] if b[1] == seat and b[2] == "town_center"), None)
    if idle and tc and me["pop"] >= me["cap"] - 1 and wood >= 30 and obs["tick"] >= state["next_house"]:
        # Try the next spot around the Town Center; the host says why when a spot is refused.
        dx, dy = HOUSE_SPOTS[state["spot"] % len(HOUSE_SPOTS)]
        state["spot"] += 1
        state["next_house"] = obs["tick"] + 20
        v = idle.pop()
        client.command(type="build", units=[v[0]], arg="house", x=tc[3] + dx, y=tc[4] + dy)
    known = obs["resources"]
    for vid, owner, x, y, hp, mode in idle:
        want = ("sheep", "berries", "deer") if vid % 2 else ("wood",)
        best = min((r for r in known if r[1] in want), key=lambda r: math.hypot(r[2] - x, r[3] - y), default=None)
        if best is None:
            best = min(known, key=lambda r: math.hypot(r[2] - x, r[3] - y), default=None)
        if best is not None:
            client.command(type="gather", units=[vid], target=best[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--name", default="client")
    ap.add_argument("--kind", choices=["human", "bot"], default="bot")
    ap.add_argument("--spectator", action="store_true")
    ap.add_argument("--rejoin", type=int, default=0, help="seat to rejoin")
    ap.add_argument("--token", default="", help="token from the first welcome")
    args = ap.parse_args()

    c = Client(args.host, args.port)
    hello = {"type": "hello", "protocol": PROTOCOL, "name": args.name, "kind": args.kind,
             "role": "spectator" if args.spectator else "player"}
    if args.rejoin:
        hello.update(seat=args.rejoin, token=args.token)
    c.send(hello)
    seat = 0
    state = {"spot": 0, "next_house": 0}
    for msg in c.messages():
        t = msg["type"]
        if t == "welcome":
            seat = msg["seat"]
            print(f"seat {seat} token {msg['token']} tick {msg['tick']}", flush=True)
            if not args.rejoin and not args.spectator:
                c.send({"type": "ready"})
            elif msg.get("started"):
                c.send({"type": "done", "tick": msg["tick"]})
        elif t == "error":
            print("refused:", msg.get("reason"), file=sys.stderr)
            return 1
        elif t == "obs" and seat:
            act(c, msg, seat, state)
        elif t in ("start", "tick") and seat:
            c.send({"type": "done", "tick": msg["tick"]})
        elif t == "result" and not msg["result"]["accepted"]:
            r = msg["result"]
            print(f"tick {r.get('applied_tick')}: {r['command'].get('type')} refused: {r['reason']}", flush=True)
        elif t == "end":
            print(f"end at tick {msg['tick']}, winner {msg['winner']} ({msg['reason']})", flush=True)
            return 0
    print("host closed the connection", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
