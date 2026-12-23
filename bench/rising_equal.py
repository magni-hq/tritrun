"""PYTHONPATH=. python3 bench/rising_equal.py MODEL"""
import argparse
import json

from tritrun.engine import Engine


def check(engine):
    """Start eight streams, then admit one per step up to 128."""
    prompts, refs, actual = [], [], []
    slots = list(reversed(range(128)))
    for i in range(128):
        # Two extra prompt tokens per arrival keep positions distinct
        # even as the existing streams advance by one.
        length = 2*i + 1
        ids = engine.tok.encode(f"{i}: Describe a lighthouse in winter. ")
        prompt = (ids * (1 + length // len(ids)))[:length]
        steps = 122 - max(0, i-7)
        ref, _ = engine.generate(prompt, steps, 0, [-1])
        if len(ref) != steps:
            raise ValueError("wrong reference length")
        prompts.append(prompt)
        refs.append(ref)
        actual.append([])

    def verify(i, prediction, width):
        j = len(actual[i])
        if prediction != refs[i][j]:
            raise AssertionError(dict(width=width, slot=slots[i], output_index=j,
                                      position=len(prompts[i])+j-1,
                                      expected=refs[i][j], actual=prediction))
        actual[i].append(prediction)

    widths = []
    for width in range(8, 129):
        for i in range(0 if width == 8 else width-1, width):
            for start in range(0, len(prompts[i]), 128):
                token = engine.batch_prefill(prompts[i][start:start+128], slots[i], start)
            verify(i, token, width)

        order = list(range(width))
        shift = width - 8
        order = order[shift:] + order[:shift]
        predictions = engine.batch_step(
            [actual[i][-1] for i in order],
            [slots[i] for i in order],
            [len(prompts[i])+len(actual[i])-1 for i in order])
        if len(predictions) != width:
            raise ValueError(f"expected {width} predictions, got {len(predictions)}")
        widths.append(len(predictions))
        for i, token in zip(order, predictions):
            verify(i, token, width)

    if actual != refs:
        raise AssertionError("incomplete stream")
    return dict(step_widths=widths, slots=slots, prompts=prompts, reference=refs,
                actual=actual, equal=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    engine = Engine(parser.parse_args().model, ctx=512, mtp=False)
    engine.batch_init(128)
    print(json.dumps(check(engine)))
