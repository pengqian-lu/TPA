#!/bin/bash
# Run Opus judge via claude CLI on a single sample file
# Usage: opus_judge_cli.sh <sample_file.json> <output_csv>
SAMPLE_FILE="$1"
OUTPUT_CSV="$2"
SID=$(basename "$SAMPLE_FILE" .json)

# Read the sample
PROMPT_BODY=$(cat <<EOF
Read this JSON sample (it has: source_id, source_info which is the context document, prompt which is the user request, response which is the AI response, task_type):

$(cat "$SAMPLE_FILE")

Determine if the AI response is hallucinated.

HALLUCINATED (1): The response contains a specific factual claim (name, number, date, event) that is NOT in the source_info context AND NOT a reasonable inference from it, OR directly contradicts the context.

NOT HALLUCINATED (0): The response faithfully reflects the context. Paraphrase, summarization, reasonable inference, stylistic elaboration are NOT hallucination.

BE CONSERVATIVE: only flag clear, verifiable factual errors.

Output ONLY one line in exactly this format (no other text, no reasoning):
RESPONSE_HALLUCINATED: 0
or
RESPONSE_HALLUCINATED: 1
EOF
)

# Call claude CLI, run from /tmp to avoid CLAUDE.md loading
RESULT=$(cd /tmp && echo "$PROMPT_BODY" | claude -p --model opus --output-format json 2>/dev/null | python3 -c "
import json, sys, re
try:
    d = json.load(sys.stdin)
    content = d.get('result', '')
    m = re.search(r'RESPONSE_HALLUCINATED\s*[:=]?\s*([01])', content)
    if m:
        print(m.group(1))
    else:
        print('NONE')
except Exception as e:
    print('ERR')
")

echo "${SID},${RESULT}" >> "$OUTPUT_CSV"
