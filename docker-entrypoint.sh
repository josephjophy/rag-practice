#!/bin/sh
set -e

if [ ! -f data/index.faiss ] || [ ! -f data/chunks.pkl ]; then
  echo "Index not found. Running embed.py..."
  python embed.py
fi

exec python app.py
