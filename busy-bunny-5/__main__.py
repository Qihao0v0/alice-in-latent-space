import torch

from .core import load, OFF


def _bits(x, name, value):
    o, w = OFF[name]
    for i in range(w):
        x[0, o + i] = (value >> i) & 1


def main():
    m = load()
    x = torch.zeros(1, 133)
    _bits(x, "space", 1)
    run = 0
    for i in range(1, 20001):
        x = m.step(x)
        st = int(sum(int(x[0, OFF["status"][0] + k]) << k for k in range(3)))
        steps = int(sum(int(x[0, 82 + k]) << k for k in range(26)))
        space = int(sum(int(x[0, 108 + k]) << k for k in range(14)))
        left = int(sum(int(x[0, 54 + k]) << k for k in range(14)))
        right = int(sum(int(x[0, 68 + k]) << k for k in range(14)))
        assert space == left + right + 1, (i, space, left, right)
        assert steps == i, (i, steps)
        if i in (1, 10, 1000, 12289):
            print("step %6d  space %6d  left %6d  right %2d  status %d" % (i, space, left, right, st))
        if st in (3, 4):
            run = i
            print("final   step %6d  status %d  space %d" % (i, st, space))
            break
    assert run == 12289, run


if __name__ == "__main__":
    main()

