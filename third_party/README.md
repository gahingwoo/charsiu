# third_party

## stb_image.h

v2.30, public domain (or MIT, at your option), from https://github.com/nothings/stb

**Vendored rather than depended on.** charsiu builds with `-lm -lpthread` and
nothing else, on a board where the distribution is whatever fitted on the card.
A JPEG and PNG decoder is not something to write, and it is not something to
make somebody install either.

Only `stb_image.h` is here. The resize is ours (`src/image.c`): it is forty
lines of bilinear, it has a reference test, and it saves a second seven thousand
line header.

The licence is compatible with this repository's GPL-2.0. It is unmodified, and
it should stay that way: fixes go upstream.

## vision/

What `charsiu vision` needs that is data, not code; both go to
`/opt/charsiu/vision/`.

- `imagenet_1001.labels`: the 1001 class names (0 is "background") of the
  quantized MobileNet classifiers, as TensorFlow Lite's examples publish them
  (`labels_mobilenet_quant_v1_224.txt`, the copy in Mesa's
  `src/gallium/frontends/teflon/tests/`). Apache-2.0, from TensorFlow.
- `grace_hopper.jpg`: the test photograph of TensorFlow's label_image example
  (`tensorflow/examples/label_image/data/grace_hopper.jpg`, sha256
  a8ca6d73...7130), a US Navy photograph in the public domain. The desk test
  and `tools/vision_board.sh` classify it; MobileNet V1 says "military
  uniform" (class 653).

The models and the runtime libraries are not here: `charsiu pull mobilenet-v1`
fetches them, each checked against a sha256 pinned in `scripts/charsiu-get`.
