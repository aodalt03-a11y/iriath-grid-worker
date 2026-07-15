"""
Release asset naming convention - the one place both master/update/checker.py
(builds/consumes these against GitHub) and worker/update/manager.py (consumes
these against its master's dashboard) agree on filenames. Lives in common/,
not master/, specifically because worker/update/manager.py needs it and a
worker's own install bundle never includes master/ (see
master/dashboard/server.py's _build_worker_bundle_live - only worker/ +
common/ + requirements.txt are shipped) - importing from master.* in worker
code would break every enrolled worker the moment it tried to run this.

scripts/cut_release.py is what actually produces files matching these
templates.
"""
MASTER_ASSET = "iriath-master-v{version}.tar.gz"
WORKER_ASSET = "iriath-worker-v{version}.tar.gz"
CHECKSUMS_ASSET = "iriath-checksums-v{version}.txt"
CHECKSUMS_SIG_ASSET = "iriath-checksums-v{version}.txt.sig"
