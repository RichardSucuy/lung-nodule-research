#!/bin/bash

git add .
git commit -m "Backup $(date '+%Y-%m-%d %H:%M:%S')" || true
git push origin main
