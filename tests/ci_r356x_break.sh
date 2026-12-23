#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Does int8 break a model, or overflow on one? The models with the worst
# outliers, on a CI runner. break: every arm on the evaluation texts; guard:
# how many bits CHARSIU_NPU356X_I8_GUARD should give up.
exec bash tests/ci_r356x_ppl.sh ${1:-guard}
