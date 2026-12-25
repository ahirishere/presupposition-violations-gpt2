"""The attention heads the paper calls Stage 1 and Stage 2, as (layer, head)."""

# Orders follow the original plotting scripts, so figures list heads the same way.
STAGE1 = [(14, 12), (9, 16), (16, 13), (16, 1), (11, 10), (15, 3), (16, 12)]
STAGE2 = [(23, 13), (24, 19), (18, 13), (19, 5), (24, 2)]
CIRCUIT = STAGE1 + STAGE2


def label(head) -> str:
    return f"L{head[0]}.H{head[1]}"
