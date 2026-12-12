import os

import torch
import torch.nn.functional as F

WIDTH = 133
OFF = {
    "table": (0, 50), "state": (50, 3), "symbol": (53, 1),
    "left_len": (54, 14), "right_len": (68, 14), "steps": (82, 26),
    "space": (108, 14), "left_op": (122, 2), "right_op": (124, 2),
    "push_value": (126, 1), "status": (127, 3), "output": (130, 3),
}
RUNNING, SEEK_LEFT, EMIT_RIGHT, HALTED, NON_HALT = 0, 1, 2, 3, 4
HALT = 5
NOP, PUSH, POP = 0, 1, 2
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights.pt")


class Model:
    def __init__(self, blob):
        self.b = blob

    def and_(self, a, b):
        c = self.b["cell"]
        pair = torch.stack([a, b], dim=-1)
        h = torch.relu(F.linear(pair, c["w0"], c["b0"]))
        return (F.linear(h, c["w1"], c["b1"]).squeeze(-1) > 0).float()

    def not_(self, a):
        return 1.0 - a

    def and_all(self, bits):
        while bits.shape[1] > 1:
            w = bits.shape[1]
            e = w - w % 2
            p = self.and_(bits[:, 0:e:2], bits[:, 1:e:2])
            bits = torch.cat([p, bits[:, e:]], dim=1) if w % 2 else p
        return bits

    def eq0(self, bits):
        return self.and_all(self.not_(bits))

    def ge_mask(self, bits, mask):
        w = bits.shape[1]
        eq = torch.cat([bits[:, j:j + 1] if mask[j] else self.not_(bits[:, j:j + 1])
                        for j in range(w)], dim=1)
        terms, run = [], torch.ones_like(bits[:, :1])
        for i in range(w - 1, -1, -1):
            if mask[i]:
                terms.append(self.and_(run, self.not_(bits[:, i:i + 1])))
            run = self.and_(run, eq[:, i:i + 1])
        if not terms:
            return torch.ones_like(bits[:, :1])
        return self.not_(torch.cat(terms, dim=1).sum(dim=1, keepdim=True))

    def counter(self, bits, inc, dec):
        a = self.b["wiring"]["scan"][:bits.shape[1], :bits.shape[1]].float()
        cnt = a.sum(dim=1).unsqueeze(0)

        def mask(x):
            return ((cnt - x @ a.t()) < 0.5).float()

        mi = self.and_(mask(bits), inc.expand_as(bits))
        md = self.and_(mask(self.not_(bits)), dec.expand_as(bits))
        out = bits + mi - 2.0 * bits * mi
        return out + md - 2.0 * out * md

    def controller(self, x):
        c = self.b["controller"]
        out = x
        for i, (w, b) in enumerate(zip(c["w"], c["b"])):
            out = F.linear(out, w, b)
            if i < len(c["w"]) - 1:
                out = torch.relu(out)
        return (out > 0).float()

    @staticmethod
    def field(x, name):
        o, w = OFF[name]
        return x[:, o:o + w]

    @staticmethod
    def to_int(bits):
        if bits.shape[1] == 0:
            return torch.zeros(len(bits), dtype=torch.long, device=bits.device)
        v = torch.zeros(len(bits), dtype=torch.long, device=bits.device)
        for i in range(bits.shape[1]):
            v |= bits[:, i].long() << i
        return v

    def step(self, x):
        x = x.float()
        table = self.field(x, "table")
        state = self.field(x, "state")
        symbol = self.field(x, "symbol")
        left = self.field(x, "left_len")
        right = self.field(x, "right_len")
        steps = self.field(x, "steps")
        space = self.field(x, "space")
        status = self.field(x, "status")

        running = (self.to_int(status) == RUNNING).float().unsqueeze(1)

        slot = (2 * self.to_int(state) + self.to_int(symbol)).clamp(max=9)
        idx = 5 * slot.unsqueeze(1) + torch.arange(5, device=x.device).unsqueeze(0)
        rule = torch.gather(table, 1, idx) * running
        ns, write, direction = rule[:, 0:3], rule[:, 3:4], rule[:, 4:5]

        halted = (self.to_int(ns) == HALT).float().unsqueeze(1)
        le, re = self.eq0(left), self.eq0(right)
        expanding = torch.clamp(self.not_(direction) * le + direction * re, max=1.0)

        zero = torch.zeros_like(running)
        steps_next = self.counter(steps, running, zero)
        space_next = self.counter(space, expanding * running, zero)

        too_many = self.ge_mask(steps_next, self.b["wiring"]["cmp_steps"])
        too_much = self.ge_mask(space_next, self.b["wiring"]["cmp_space"])
        non_halt = running * self.not_(halted) * torch.clamp(too_many + too_much, max=1.0)
        space_out = torch.where(non_halt > 0.5, space, space_next)

        ctrl = torch.cat([ns, write, direction, status, symbol, le, re, non_halt], dim=1)
        out = self.controller(ctrl)

        lop, rop = out[:, 0:2], out[:, 2:4]
        push, status_out, output, symbol_out = out[:, 4:5], out[:, 5:8], out[:, 8:11], out[:, 11:12]

        left_next = self.counter(left, (self.to_int(lop) == PUSH).float().unsqueeze(1),
                                 (self.to_int(lop) == POP).float().unsqueeze(1))
        right_next = self.counter(right, (self.to_int(rop) == PUSH).float().unsqueeze(1),
                                  (self.to_int(rop) == POP).float().unsqueeze(1))

        state_next = torch.where(
            running * (self.to_int(status_out) != NON_HALT).float().unsqueeze(1) > 0.5, ns, state)

        return torch.cat([table, state_next, symbol_out, left_next, right_next, steps_next,
                          space_out, lop, rop, push, status_out, output], dim=1)


def _move(blob, device):
    b = {"wiring": {k: v.to(device) for k, v in blob["wiring"].items()},
         "cell": {k: v.to(device) for k, v in blob["cell"].items()},
         "controller": {"w": [t.to(device) for t in blob["controller"]["w"]],
                        "b": [t.to(device) for t in blob["controller"]["b"]]}}
    return b


def load(path=WEIGHTS, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    return Model(_move(blob, device))


def step(x, model=None, device="cpu"):
    m = model if model is not None else load(WEIGHTS, device)
    return m.step(torch.as_tensor(x, device=device))
