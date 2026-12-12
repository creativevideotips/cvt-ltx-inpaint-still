# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at
# https://mozilla.org/MPL/2.0/.
"""Has Fusion render the node at one frame, so the node can keep the picture and mask as they are drawn (cvt1.32).

  python -I -B still_render.py <host> <node id> <token> <frame> <frame>
  python -I -B still_render.py <host> <node id> --abort

The plugin starts it and waits for its last line: LTXIS RENDERED, or LTXIS PROBLEM and why.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ltxis_worker import fusion_link  # noqa: E402


def main() -> int:
    host, node_id, token = sys.argv[1:4]
    if token == "--abort":
        fusion_link.abort(host, node_id)
        return 0
    lines, problem = fusion_link.render(host, node_id, token, int(sys.argv[4]))
    problem = problem or next((line[8:] for line in lines if line.startswith("PROBLEM ")), "")
    print(f"LTXIS PROBLEM {problem}" if problem else "LTXIS RENDERED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
