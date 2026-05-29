#!/usr/bin/env bash
# Normalise all text files to Unix (LF) line endings. Run once after unzip on
# the cluster if you see errors like:  /usr/bin/env: 'bash\r': No such file...
# Usage:  bash fix_line_endings.sh
set -e
echo "Stripping CR (\\r) from .sh / .py / .md / .txt files..."
find . -type f \( -name '*.sh' -o -name '*.py' -o -name '*.md' -o -name '*.txt' \) \
    -not -path './logs/*' -print0 | while IFS= read -r -d '' f; do
    if grep -lq $'\r' "$f" 2>/dev/null; then
        sed -i 's/\r$//' "$f"
        echo "  fixed: $f"
    fi
done
echo "Done. You can now run: chmod +x run_all.sh && ./run_all.sh"
