#!/bin/bash
# SPDX-License-Identifier: GPL-2.0-or-later
# Does int8 break a model? The models with the worst outliers, on a CI runner.
exec bash tests/ci_r356x_ppl.sh break
