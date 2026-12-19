#!/bin/sh
# Build the sealed box for the run_tests tool. Downloads the Python image and pytest, once.
set -eu
cd "$(dirname "$0")/../docker"
# Through stdin, so no project file is sent to the build.
docker build --tag voiceagent-sandbox:1 - < sandbox.Dockerfile
