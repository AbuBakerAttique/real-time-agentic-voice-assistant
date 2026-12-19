# The sealed box for run_tests: Python and pytest, nothing else. The limits (no network, read-only,
# no rights) are set when it is started, in src/voiceagent/tools/builtin/run_tests.py.
# Pinned by fingerprint, so a later build gives the same base. Python: PSF licence.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN pip install --no-cache-dir pytest==9.2.0 iniconfig==2.3.1 packaging==26.4 pluggy==1.7.0 pygments==2.21.0
USER 65534:65534
WORKDIR /project
